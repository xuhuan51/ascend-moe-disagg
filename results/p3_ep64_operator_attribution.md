# Ascend 910C GLM-5.3 EP64 Operator-Level Decode Attribution & EPLB Amdahl Ceiling

> **Scope**: All-64-Die (`4 nodes × 16 Dies`, `TP64 / DP4 / EP64`, DPA enabled, ACLGraph enabled, `DeepEP low_latency`, GLM-5.3 W8A8 750B 78-layer / 75-MoE-layer) steady-state Decode hardware profiling via CANN `msprof` (`--activities GPU`, offline 16-way `msprof --export=on`).
>
> **Datasets** *(normalized strictly by 75 MoE layers / 78 total layers — fixing an earlier `-3.85%` `75/78` divisor bias from `SparseFlashAttention`)*:
> 1. `EP64_bs16_EPLB_OFF` (`#14877`): `c=64` (`bs=16/DP`), `EPLB=OFF`, `4` physical experts/Die (`256 / 64`), `64/64` Dies, median `6.0` full steps.
> 2. `EP64_bs64_EPLB_OFF` (`#15098`): `c=256` (`bs=64/DP`), `EPLB=OFF`, `4` physical experts/Die (`256 / 64`), `64/64` Dies, median `4.0` full steps (`Expert Balancedness`: `0.249` steady-state / `0.258` 1000-step avg).
> 3. `EP64_bs64_EPLB_ON` (`#15044`): `c=256` (`bs=64/DP`), `Online EPLB=ON`, `REDUNDANT=64` → `5` physical experts/Die (`320 / 64`), `64/64` Dies, median `4.0` full steps (`Expert Balancedness`: `0.556` 1000-step avg, **`2.16x`** higher than baseline).
>
> **Methodological Notes**:
> - `kernel-sum` sums kernel durations across all NPU streams (`SGLANG_NPU_USE_MULTI_STREAM=1`), so it can exceed wall-clock TPOT when streams overlap and does not capture host launch/sync bubbles.
> - Cross-rank `Max/Mean` computed on `op_statistic.csv` aggregates across all 75 layers first (`max_r sum_l T_{l,r}`), which by Jensen's inequality is a lower bound on true per-layer barrier straggler overhead (`sum_l max_r T_{l,r}`); per-layer tail wait partially manifests inside `DeepEP All2All Combine`.

---

## 1. Executive Hardware Findings

### Finding A — Exact 3-Way Silicon Breakdown (per 75-MoE-Layer / 78-Total-Layer Decode Step, All 64 Dies)

| Operator Category | `bs=16/DP` EPLB OFF (`#14877`) | `bs=64/DP` EPLB OFF (`#15098`) | `bs=64/DP` EPLB-64 ON (`#15044`) | `bs=64` EPLB-64 Delta (`OFF → ON`) |
| :--- | :---: | :---: | :---: | :---: |
| **Physical Experts / Die** | 4 (`256 / 64`) | 4 (`256 / 64`) | **5** (`320 / 64`) | **`+25%` MoE weights/Die** |
| **Expert Balancedness (1000-step avg)** | — | `0.258` (`0.249` steady) | **`0.556`** (peak `0.564`) | **`2.16x` more balanced** |
| **Dense / MLA / Shared Q-MatMul** | `15.21 ms` (`22.2%`) | `14.20 ms` (`20.1%`) | `13.47 ms` (`19.3%`) | `-0.73 ms` (`-5.1%`) |
| **Attention (`SparseFlashAttention` + Idx)** | `6.37 ms` (`9.3%`) | `13.11 ms` (`18.6%`) | `13.04 ms` (`18.6%`) | `-0.07 ms` (`-0.6%`) |
| **MoE Routed GEMM (`GroupedMatmul`)** | `6.23 ms` (`9.1%`, `1.07x`) | **`9.67 ms`** (`13.7%`, `1.05x`) | **`11.46 ms`** (`16.4%`, **`1.012x`**) | **`+1.79 ms` (`+18.5%` GEMM overhead)** |
| **TP/DP Collective (`HCCL`)** | `15.14 ms` (`22.1%`) | `7.71 ms` (`10.9%`) | `7.12 ms` (`10.2%`) | **`-0.59 ms` (`-7.6%`)** |
| **DeepEP All2All Dispatch** | `5.12 ms` (`7.5%`) | `5.32 ms` (`7.5%`) | `4.61 ms` (`6.6%`) | **`-0.71 ms` (`-13.5%`)** |
| **DeepEP All2All Combine** | `4.82 ms` (`7.0%`, `1.14x`) | `3.88 ms` (`5.5%`, `1.13x`) | `3.07 ms` (`4.4%`, `1.11x`) | **`-0.81 ms` (`-20.9%`)** |
| **MoE SwiGLU Activation** | `3.88 ms` (`5.7%`) | `4.42 ms` (`6.3%`) | `4.41 ms` (`6.3%`) | `-0.01 ms` (`-0.2%`) |
| **Quant / Norm / Routing** | `2.99 ms` (`4.4%`) | `4.11 ms` (`5.8%`) | `4.17 ms` (`6.0%`) | `+0.06 ms` (`+1.5%`) |
| **Memory / Layout / Other** | `8.86 ms` (`12.9%`) | `8.15 ms` (`11.6%`) | `8.58 ms` (`12.3%`) | `+0.43 ms` (`+5.4%`) |
| **Total Kernel-Sum / Step** | `68.63 ms` | **`70.56 ms`** | **`69.93 ms`** | **`-0.63 ms` (`-0.89%` net)** |

### Finding B — Profiling-Supported Attribution of the **Redundant-Expert GroupedMatmul Overhead** on EP64

This 64-Die hardware profiling provides strong operator-level evidence for why Online EPLB with `+64` redundant experts yields only marginal net Kernel-Sum reduction (`-0.63 ms / -0.89%`) on Ascend 910C EP64:

1. **Online EPLB-64 succeeds as designed on routing balance and communication tail**:
   - Logical `Expert Balancedness` more than doubles from `0.258` → **`0.556` (`2.16x`)**.
   - Cross-64-Die `GroupedMatmul` straggler skew drops by **`76%`** (`Max/Mean: 1.049x → 1.012x`, all 64 Dies tightly clustered within `11.29–11.60 ms`).
   - Eliminating hot-expert network/straggler hotspots cuts **`DeepEP Dispatch + Combine` by `-1.52 ms/step` (`-16.6%`, `9.20 → 7.68 ms`)** and **`TP/DP HCCL` by `-0.59 ms/step` (`-7.6%`, `7.71 → 7.12 ms`)** — a real **`-2.11 ms/step`** communication win in Kernel-Sum.
2. **Yet `GroupedMatmul` increases by `+1.79 ms/step` (`+18.5%`), offsetting 85% of the communication reduction**:
   - SGLang enforces `num_physical_experts % ep_size == 0`, so the minimum non-zero redundancy on `EP64` is **`+64` experts (`256 → 320`)**, increasing per-Die physical experts from **`4 → 5` (`+25%` physical expert weight footprint/Die)**.
   - At `bs=64/DP` (`256` Decode tokens across 64 Dies × `top-k=10` ≈ `8` average tokens per physical expert), `GroupedMatmul` rises from `9.67 → 11.46 ms/step` (`+1.79 ms`, `+18.5%`), offsetting **85%** of the `-2.11 ms` DeepEP/HCCL savings.
   - **Leading Bottleneck Hypothesis & Causal Validation Boundary**: Increasing per-Die expert count from `4 → 5` in the low-arithmetic-intensity Decode regime strongly points to additional HBM weight-read traffic and/or extra per-group kernel scheduling overhead as the dominant cause. However, `+25%` weight memory occupancy does **not** mechanically guarantee `+25%` actual HBM bytes read per step (actual reads depend on how many physical experts are activated per step and cache behavior), and `Total Kernel-Sum` does **not** equal true wall-clock Decode step critical-path latency (due to multi-stream overlap). Rigorous hardware causal proof therefore remains open and requires: (a) NPU HBM PMU read/write counters, (b) per-step active physical expert counts per Die, and (c) a **zero-redundancy (`REDUNDANT=0`) permutation-only EPLB control run**.
3. **Why EPLB's Amdahl ceiling is small at low/mid batch (`bs=16/DP`)**:
   - At `bs=16/DP` (`#14877`), routed `GroupedMatmul` is only **`9.1%`** of step kernel time (`6.23 / 68.63 ms`) with `Max/Mean = 1.069x`, capping aggregate-GEMM Amdahl ceiling at **`+0.59% ~ +1.77%`**.
   - At `bs=64/DP` with EPLB-64 active (`#15044`), remaining unharvested load-balance headroom is down to **`+0.19% ~ +1.01%`**.

### Finding C — Next-Generation EP64 Decode Optimization Roadmap (>30% Addressable Share)

1. **Zero-Redundancy (`REDUNDANT=0`) Permutation-Only Online EPLB** (or sub-EP-granularity redundancy lifting `num_physical_experts % ep_size == 0`): directly tests whether straggler/DeepEP reduction can be captured without paying the `+1.79 ms` `GroupedMatmul` regression.
2. **Compute-Communication Overlap (`TBO` / `SBO`)**: **`DeepEP (7.7–9.2 ms, 11–13%) + HCCL (7.1–15.1 ms, 10–22%)`** represent **`21–37%`** of Decode step time — the #1 architectural opportunity on Ascend 910C EP64.
3. **MLA & Sparse Attention Kernel Optimization**: `QuantBatchMatmulV3` (`9.9–12.3 ms`, `14–18%`) and `SparseFlashAttention` (`10.0–10.2 ms`, `14.4%` at `bs=64`) together account for **`~30%`** of Decode time at production batch sizes.

---

## 2. Detailed Per-Window Breakdown (Exact 75-MoE-Layer Normalized from 64-Die `op_statistic_*.csv`)

### 2.1 `EP64_bs16_EPLB_OFF` (`64` Dies, median `6.0` full steps, kernel-sum `68.63 ms`/step)

| Operator Category | Mean (ms/step) | Share (%) | Min / P90 / Max (ms) | Cross-Rank Max/Mean |
| :--- | :---: | :---: | :---: | :---: |
| Dense / MLA / Shared Q-MatMul | **15.21** | **22.2%** | 14.55 / 15.48 / 15.78 | `1.04x` |
| TP/DP Collective (HCCL) | **15.14** | **22.1%** | 8.99 / 16.13 / 16.53 | `1.09x` |
| Memory / Layout / Other | **8.86** | **12.9%** | 5.46 / 11.07 / 11.13 | `1.26x` |
| Attention (MLA / FIA / Indexer) | **6.37** | **9.3%** | 6.12 / 6.51 / 6.58 | `1.03x` |
| MoE Routed GEMM (GroupedMatmul) | **6.23** | **9.1%** | 5.69 / 6.46 / 6.66 | `1.07x` |
| DeepEP All2All Dispatch | **5.12** | **7.5%** | 4.90 / 5.27 / 5.38 | `1.05x` |
| DeepEP All2All Combine | **4.82** | **7.0%** | 4.24 / 5.12 / 5.49 | `1.14x` |
| MoE SwiGLU Activation | **3.88** | **5.7%** | 3.67 / 4.03 / 4.10 | `1.06x` |
| Quant / Norm / Routing | **2.99** | **4.4%** | 2.87 / 3.10 / 3.20 | `1.07x` |

- **EPLB Amdahl Ceiling**: Routed `GroupedMatmul` share = **`9.07%`** (`Max/Mean = 1.069x`), DeepEP Dispatch+Combine = **`14.49%`**, MoE SwiGLU = **`5.65%`** → Conservative EPLB ceiling = **`+0.59%`**, Upper-bound = **`+1.77%`**.

<details><summary>Top 15 Hardware Kernels — EP64_bs16_EPLB_OFF (per decode step)</summary>

| Kernel (`OP Type`) | Mean (ms/step) | Share (%) | Min / Max (ms) | Max/Mean |
| :--- | :---: | :---: | :---: | :---: |
| `QuantBatchMatmulV3` | 12.25 | 17.8% | 11.58 / 12.75 | `1.04x` |
| `hcom_allGather_` | 9.10 | 13.2% | 5.14 / 10.73 | `1.18x` |
| `GroupedMatmul` | 6.23 | 9.1% | 5.69 / 6.66 | `1.07x` |
| `MoeLowLatencyDispatchV2` | 5.12 | 7.5% | 4.90 / 5.38 | `1.05x` |
| `SparseFlashAttention` | 4.94 | 7.2% | 4.75 / 5.10 | `1.03x` |
| `MoeLowLatencyCombineV2` | 4.82 | 7.0% | 4.24 / 5.49 | `1.14x` |
| `hcom_allReduce_` | 4.02 | 5.9% | 1.16 / 8.72 | `2.17x` |
| `Sub` | 3.33 | 4.9% | 0.01 / 5.64 | `1.69x` |
| `SwiGlu` | 3.24 | 4.7% | 3.04 / 3.48 | `1.07x` |
| `DynamicQuant` | 1.83 | 2.7% | 1.71 / 2.05 | `1.12x` |
| `ScatterNdUpdate` | 1.71 | 2.5% | 1.59 / 1.81 | `1.06x` |
| `hcom_reduceScatter_` | 1.51 | 2.2% | 1.20 / 1.75 | `1.15x` |
| `Transpose` | 1.30 | 1.9% | 1.23 / 1.41 | `1.08x` |
| `MatMulV2` | 1.15 | 1.7% | 1.10 / 1.18 | `1.03x` |
| `Cast` | 0.99 | 1.4% | 0.89 / 1.10 | `1.11x` |

</details>

### 2.2 `EP64_bs64_EPLB_OFF` (`64` Dies, median `4.0` full steps, kernel-sum `70.56 ms`/step)

| Operator Category | Mean (ms/step) | Share (%) | Min / P90 / Max (ms) | Cross-Rank Max/Mean |
| :--- | :---: | :---: | :---: | :---: |
| Dense / MLA / Shared Q-MatMul | **14.20** | **20.1%** | 12.98 / 15.12 / 15.72 | `1.11x` |
| Attention (MLA / FIA / Indexer) | **13.11** | **18.6%** | 12.91 / 13.22 / 13.33 | `1.02x` |
| MoE Routed GEMM (GroupedMatmul) | **9.67** | **13.7%** | 9.29 / 9.85 / 10.14 | `1.05x` |
| Memory / Layout / Other | **8.15** | **11.6%** | 7.74 / 8.38 / 8.55 | `1.05x` |
| TP/DP Collective (HCCL) | **7.71** | **10.9%** | 6.95 / 8.13 / 8.32 | `1.08x` |
| DeepEP All2All Dispatch | **5.32** | **7.5%** | 5.02 / 5.46 / 5.50 | `1.03x` |
| MoE SwiGLU Activation | **4.42** | **6.3%** | 4.19 / 4.57 / 4.72 | `1.07x` |
| Quant / Norm / Routing | **4.11** | **5.8%** | 3.95 / 4.26 / 4.37 | `1.06x` |
| DeepEP All2All Combine | **3.88** | **5.5%** | 3.36 / 4.21 / 4.39 | `1.13x` |

- **EPLB Amdahl Ceiling**: Routed `GroupedMatmul` share = **`13.71%`** (`Max/Mean = 1.049x`), DeepEP Dispatch+Combine = **`13.03%`**, MoE SwiGLU = **`6.27%`** → Conservative EPLB ceiling = **`+0.64%`**, Upper-bound = **`+1.70%`**.

<details><summary>Top 15 Hardware Kernels — EP64_bs64_EPLB_OFF (per decode step)</summary>

| Kernel (`OP Type`) | Mean (ms/step) | Share (%) | Min / Max (ms) | Max/Mean |
| :--- | :---: | :---: | :---: | :---: |
| `QuantBatchMatmulV3` | 10.66 | 15.1% | 9.44 / 12.19 | `1.14x` |
| `SparseFlashAttention` | 10.16 | 14.4% | 10.02 / 10.29 | `1.01x` |
| `GroupedMatmul` | 9.67 | 13.7% | 9.29 / 10.14 | `1.05x` |
| `MoeLowLatencyDispatchV2` | 5.32 | 7.5% | 5.02 / 5.50 | `1.03x` |
| `MoeLowLatencyCombineV2` | 3.88 | 5.5% | 3.36 / 4.39 | `1.13x` |
| `SwiGlu` | 3.53 | 5.0% | 3.28 / 3.71 | `1.05x` |
| `hcom_allGather_` | 3.49 | 4.9% | 3.11 / 3.86 | `1.11x` |
| `ScatterNdUpdate` | 3.34 | 4.7% | 3.05 / 3.62 | `1.08x` |
| `DynamicQuant` | 2.65 | 3.8% | 2.51 / 2.89 | `1.09x` |
| `hcom_reduceScatter_` | 2.02 | 2.9% | 1.70 / 2.38 | `1.18x` |
| `MatMulV2` | 1.46 | 2.1% | 1.43 / 1.50 | `1.02x` |
| `allgatherAicpuKernel` | 1.28 | 1.8% | 1.21 / 1.39 | `1.09x` |
| `Cast` | 1.26 | 1.8% | 1.18 / 1.35 | `1.08x` |
| `fused_split_qk_norm_kernel_0` | 1.01 | 1.4% | 0.92 / 1.14 | `1.14x` |
| `Transpose` | 1.00 | 1.4% | 0.93 / 1.08 | `1.08x` |

</details>

### 2.3 `EP64_bs64_EPLB_ON` (`64` Dies, median `4.0` full steps, kernel-sum `69.93 ms`/step)

| Operator Category | Mean (ms/step) | Share (%) | Min / P90 / Max (ms) | Cross-Rank Max/Mean |
| :--- | :---: | :---: | :---: | :---: |
| Dense / MLA / Shared Q-MatMul | **13.47** | **19.3%** | 12.75 / 14.10 / 14.71 | `1.09x` |
| Attention (MLA / FIA / Indexer) | **13.04** | **18.6%** | 12.85 / 13.13 / 13.24 | `1.01x` |
| MoE Routed GEMM (GroupedMatmul) | **11.46** | **16.4%** | 11.29 / 11.57 / 11.60 | `1.01x` |
| Memory / Layout / Other | **8.58** | **12.3%** | 8.21 / 8.79 / 8.91 | `1.04x` |
| TP/DP Collective (HCCL) | **7.12** | **10.2%** | 6.35 / 7.51 / 7.61 | `1.07x` |
| DeepEP All2All Dispatch | **4.61** | **6.6%** | 4.33 / 4.76 / 4.86 | `1.06x` |
| MoE SwiGLU Activation | **4.41** | **6.3%** | 4.20 / 4.56 / 4.68 | `1.06x` |
| Quant / Norm / Routing | **4.17** | **6.0%** | 4.01 / 4.31 / 4.41 | `1.06x` |
| DeepEP All2All Combine | **3.07** | **4.4%** | 2.79 / 3.20 / 3.41 | `1.11x` |

- **EPLB Amdahl Ceiling**: Routed `GroupedMatmul` share = **`16.39%`** (`Max/Mean = 1.012x`), DeepEP Dispatch+Combine = **`10.98%`**, MoE SwiGLU = **`6.30%`** → Conservative EPLB ceiling = **`+0.19%`**, Upper-bound = **`+1.01%`**.

<details><summary>Top 15 Hardware Kernels — EP64_bs64_EPLB_ON (per decode step)</summary>

| Kernel (`OP Type`) | Mean (ms/step) | Share (%) | Min / Max (ms) | Max/Mean |
| :--- | :---: | :---: | :---: | :---: |
| `GroupedMatmul` | 11.46 | 16.4% | 11.29 / 11.60 | `1.01x` |
| `SparseFlashAttention` | 10.03 | 14.3% | 9.91 / 10.16 | `1.01x` |
| `QuantBatchMatmulV3` | 9.94 | 14.2% | 9.21 / 11.20 | `1.13x` |
| `MoeLowLatencyDispatchV2` | 4.61 | 6.6% | 4.33 / 4.86 | `1.06x` |
| `SwiGlu` | 3.52 | 5.0% | 3.33 / 3.79 | `1.07x` |
| `MoeLowLatencyCombineV2` | 3.07 | 4.4% | 2.79 / 3.41 | `1.11x` |
| `ScatterNdUpdate` | 3.04 | 4.3% | 2.76 / 3.26 | `1.07x` |
| `hcom_allGather_` | 2.84 | 4.1% | 2.46 / 3.24 | `1.14x` |
| `DynamicQuant` | 2.70 | 3.9% | 2.53 / 2.93 | `1.08x` |
| `hcom_reduceScatter_` | 1.99 | 2.9% | 1.62 / 2.44 | `1.22x` |
| `MatMulV2` | 1.46 | 2.1% | 1.41 / 1.49 | `1.02x` |
| `Cast` | 1.31 | 1.9% | 1.25 / 1.36 | `1.04x` |
| `allgatherAicpuKernel` | 1.28 | 1.8% | 1.21 / 1.36 | `1.07x` |
| `Transpose` | 1.01 | 1.4% | 0.94 / 1.09 | `1.08x` |
| `fused_split_qk_norm_kernel_0` | 1.01 | 1.4% | 0.90 / 1.12 | `1.11x` |

</details>
