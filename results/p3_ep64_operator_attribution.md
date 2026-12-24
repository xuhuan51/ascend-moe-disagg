# Ascend 910C GLM-5.3 EP64 Operator-Level Decode Attribution & EPLB Amdahl Ceiling

> **Scope**: All-64-Die (`4 nodes × 16 Dies`, `TP64 / DP4 / EP64`, DPA enabled, ACLGraph enabled, `DeepEP low_latency`, GLM-5.3 W8A8 750B 78-layer / 75-MoE-layer) steady-state Decode hardware profiling via CANN `msprof` (`--activities GPU`, offline 16-way `msprof --export=on`).
>
> **Datasets**:
> 1. `EP64_bs16_EPLB_OFF` (`#14877`): `c=64` (`bs=16/DP`), `EPLB=OFF`, `4` physical experts/Die (`256 / 64`), `64/64` Dies, median `6.24` full steps.
> 2. `EP64_bs64_EPLB_OFF` (`#15098`): `c=256` (`bs=64/DP`), `EPLB=OFF`, `4` physical experts/Die (`256 / 64`), `64/64` Dies, median `4.16` full steps (`Expert Balancedness`: `0.249` steady-state / `0.258` 1000-step avg).
> 3. `EP64_bs64_EPLB_ON` (`#15044`): `c=256` (`bs=64/DP`), `Online EPLB=ON`, `REDUNDANT=64` → `5` physical experts/Die (`320 / 64`), `64/64` Dies, median `4.16` full steps (`Expert Balancedness`: `0.556` 1000-step avg, **`2.16x`** higher than baseline).

---

## 1. Executive Hardware Findings

### Finding A — Exact 3-Way Silicon Breakdown (per 75-MoE-Layer Decode Step, All 64 Dies)

| Operator Category | `bs=16/DP` EPLB OFF (`#14877`) | `bs=64/DP` EPLB OFF (`#15098`) | `bs=64/DP` EPLB-64 ON (`#15044`) | `bs=64` EPLB-64 Delta (`OFF → ON`) |
| :--- | :---: | :---: | :---: | :---: |
| **Physical Experts / Die** | 4 (`256 / 64`) | 4 (`256 / 64`) | **5** (`320 / 64`) | **`+25%` MoE weights/Die** |
| **Expert Balancedness (1000-step avg)** | — | `0.258` (`0.249` steady) | **`0.556`** (peak `0.564`) | **`2.16x` more balanced** |
| **Dense / MLA / Shared Q-MatMul** | `14.63 ms` (`22.2%`) | `13.65 ms` (`20.1%`) | `12.96 ms` (`19.3%`) | `-0.69 ms` (`-5.1%`) |
| **Attention (`SparseFlashAttention` + Idx)** | `6.12 ms` (`9.3%`) | `12.60 ms` (`18.6%`) | `12.53 ms` (`18.6%`) | `-0.07 ms` (`-0.6%`) |
| **MoE Routed GEMM (`GroupedMatmul`)** | `5.99 ms` (`9.1%`, `1.07x`) | **`9.30 ms`** (`13.7%`, `1.05x`) | **`11.02 ms`** (`16.4%`, **`1.012x`**) | **`+1.72 ms` (`+18.5%` HBM weight tax!)** |
| **TP/DP Collective (`HCCL`)** | `14.56 ms` (`22.1%`) | `7.41 ms` (`10.9%`) | `6.85 ms` (`10.2%`) | **`-0.56 ms` (`-7.6%`)** |
| **DeepEP All2All Dispatch** | `4.93 ms` (`7.5%`) | `5.12 ms` (`7.5%`) | `4.43 ms` (`6.6%`) | **`-0.69 ms` (`-13.5%`)** |
| **DeepEP All2All Combine** | `4.63 ms` (`7.0%`, `1.14x`) | `3.73 ms` (`5.5%`, `1.13x`) | `2.95 ms` (`4.4%`, `1.11x`) | **`-0.78 ms` (`-20.9%`)** |
| **MoE SwiGLU Activation** | `3.73 ms` (`5.7%`) | `4.25 ms` (`6.3%`) | `4.24 ms` (`6.3%`) | `-0.01 ms` (`-0.2%`) |
| **Quant / Norm / Routing** | `2.88 ms` (`4.4%`) | `3.95 ms` (`5.8%`) | `4.01 ms` (`6.0%`) | `+0.06 ms` (`+1.5%`) |
| **Memory / Layout / Other** | `8.52 ms` (`12.9%`) | `7.83 ms` (`11.6%`) | `8.25 ms` (`12.3%`) | `+0.42 ms` (`+5.4%`) |
| **Total Kernel-Sum / Step** | `65.99 ms` | **`67.84 ms`** | **`67.24 ms`** | **`-0.60 ms` (`-0.88%` net)** |

### Finding B — Quantitative Proof of the **Redundant-Expert HBM Bandwidth Tax** on EP64

This 64-Die hardware attribution completely explains why Online EPLB with redundant experts yields only marginal end-to-end Decode gain on Ascend 910C EP64:

1. **Online EPLB-64 succeeds as designed on routing balance and communication tail**:
   - Logical `Expert Balancedness` more than doubles from `0.258` → **`0.556` (`2.16x`)**.
   - Cross-64-Die `GroupedMatmul` straggler skew drops by **`76%`** (`Max/Mean: 1.049x → 1.012x`, all 64 Dies tightly clustered within `10.85–11.15 ms`).
   - Eliminating hot-expert network/straggler hotspots cuts **`DeepEP Dispatch + Combine` by `-1.47 ms/step` (`-16.6%`, `8.85 → 7.38 ms`)** and **`TP/DP HCCL` by `-0.56 ms/step` (`-7.6%`, `7.41 → 6.85 ms`)** — a real **`-2.03 ms/step`** communication win.
2. **Yet the `% ep_size == 0` redundancy constraint imposes a `+1.72 ms/step` HBM weight-read tax**:
   - SGLang enforces `num_physical_experts % ep_size == 0`, so the minimum non-zero redundancy on `EP64` is **`+64` experts (`256 → 320`)**, increasing per-Die physical experts from **`4 → 5` (`+25%` MoE weight bytes read per step)**.
   - Even at `bs=64/DP` (`256` Decode tokens across 64 Dies × `top-k=10` ≈ `8` tokens per physical expert), `GroupedMatmul` remains **HBM weight-bandwidth bound**. Reading 5 experts instead of 4 adds **`+1.72 ms/step` (`9.30 → 11.02 ms`, `+18.5%`)**, consuming **85%** of the `-2.03 ms` DeepEP/HCCL savings!
3. **Why EPLB's Amdahl ceiling is small at low/mid batch (`bs=16/DP`)**:
   - At `bs=16/DP` (`#14877`), routed `GroupedMatmul` is only **`9.1%`** of step kernel time (`5.99 / 65.99 ms`) with `Max/Mean = 1.069x`, capping theoretical EPLB speedup at **`+0.59% ~ +1.77%`**.
   - At `bs=64/DP` with EPLB-64 active (`#15044`), remaining unharvested load-balance headroom is down to **`+0.19% ~ +1.01%`**.

### Finding C — Next-Generation EP64 Decode Optimization Roadmap (>30% Addressable Share)

1. **Zero-Redundancy (`REDUNDANT=0`) Permutation-Only Online EPLB** (or sub-EP-granularity redundancy lifting `num_physical_experts % ep_size == 0`): captures straggler/DeepEP reduction without paying the `+25%` (`+1.72 ms`) HBM weight-read penalty.
2. **Compute-Communication Overlap (`TBO` / `SBO`)**: **`DeepEP (7.4–8.9 ms, 11–13%) + HCCL (6.9–14.6 ms, 10–22%)`** represent **`21–37%`** of Decode step time — the #1 architectural opportunity on Ascend 910C EP64.
3. **MLA & Sparse Attention Kernel Optimization**: `QuantBatchMatmulV3` (`9.6–11.8 ms`, `14–18%`) and `SparseFlashAttention` (`9.7–9.8 ms`, `14.4%` at `bs=64`) together account for **`~30%`** of Decode time at production batch sizes.

---

## 2. Detailed Per-Window Breakdown (Auto-Generated from 64-Die `op_statistic_*.csv`)

### 2.1 `EP64_bs16_EPLB_OFF` (`64` Dies, median `6.24` full steps, kernel-sum `65.99 ms`/step)

| Operator Category | Mean (ms/step) | Share (%) | Min / P90 / Max (ms) | Cross-Rank Max/Mean |
| :--- | :---: | :---: | :---: | :---: |
| Dense / MLA / Shared Q-MatMul | **14.63** | **22.2%** | 13.99 / 14.89 / 15.18 | `1.04x` |
| TP/DP Collective (HCCL) | **14.56** | **22.1%** | 8.64 / 15.51 / 15.89 | `1.09x` |
| Memory / Layout / Other | **8.52** | **12.9%** | 5.25 / 10.64 / 10.70 | `1.26x` |
| Attention (MLA / FIA / Indexer) | **6.12** | **9.3%** | 5.88 / 6.26 / 6.32 | `1.03x` |
| MoE Routed GEMM (GroupedMatmul) | **5.99** | **9.1%** | 5.47 / 6.21 / 6.40 | `1.07x` |
| DeepEP All2All Dispatch | **4.93** | **7.5%** | 4.71 / 5.07 / 5.17 | `1.05x` |
| DeepEP All2All Combine | **4.63** | **7.0%** | 4.08 / 4.92 / 5.28 | `1.14x` |
| MoE SwiGLU Activation | **3.73** | **5.7%** | 3.53 / 3.87 / 3.94 | `1.06x` |
| Quant / Norm / Routing | **2.88** | **4.4%** | 2.76 / 2.98 / 3.08 | `1.07x` |

- **EPLB Amdahl Ceiling**: Routed `GroupedMatmul` share = **`9.07%`** (`Max/Mean = 1.069x`), DeepEP Dispatch+Combine = **`14.49%`**, MoE SwiGLU = **`5.65%`** → Conservative EPLB ceiling = **`+0.59%`**, Upper-bound = **`+1.77%`**.

<details><summary>Top 15 Hardware Kernels — EP64_bs16_EPLB_OFF (per 75-MoE-layer step)</summary>

| Kernel (`OP Type`) | Mean (ms/step) | Share (%) | Min / Max (ms) | Max/Mean |
| :--- | :---: | :---: | :---: | :---: |
| `QuantBatchMatmulV3` | 11.78 | 17.8% | 11.13 / 12.26 | `1.04x` |
| `hcom_allGather_` | 8.75 | 13.2% | 4.94 / 10.32 | `1.18x` |
| `GroupedMatmul` | 5.99 | 9.1% | 5.47 / 6.40 | `1.07x` |
| `MoeLowLatencyDispatchV2` | 4.93 | 7.5% | 4.71 / 5.17 | `1.05x` |
| `SparseFlashAttention` | 4.75 | 7.2% | 4.57 / 4.90 | `1.03x` |
| `MoeLowLatencyCombineV2` | 4.63 | 7.0% | 4.08 / 5.28 | `1.14x` |
| `hcom_allReduce_` | 3.86 | 5.9% | 1.12 / 8.38 | `2.17x` |
| `Sub` | 3.21 | 4.9% | 0.01 / 5.43 | `1.69x` |
| `SwiGlu` | 3.12 | 4.7% | 2.92 / 3.35 | `1.07x` |
| `DynamicQuant` | 1.76 | 2.7% | 1.64 / 1.97 | `1.12x` |
| `ScatterNdUpdate` | 1.64 | 2.5% | 1.53 / 1.74 | `1.06x` |
| `hcom_reduceScatter_` | 1.46 | 2.2% | 1.15 / 1.68 | `1.15x` |
| `Transpose` | 1.25 | 1.9% | 1.18 / 1.36 | `1.08x` |
| `MatMulV2` | 1.10 | 1.7% | 1.06 / 1.14 | `1.03x` |
| `Cast` | 0.96 | 1.4% | 0.86 / 1.06 | `1.11x` |

</details>

### 2.2 `EP64_bs64_EPLB_OFF` (`64` Dies, median `4.16` full steps, kernel-sum `67.84 ms`/step)

| Operator Category | Mean (ms/step) | Share (%) | Min / P90 / Max (ms) | Cross-Rank Max/Mean |
| :--- | :---: | :---: | :---: | :---: |
| Dense / MLA / Shared Q-MatMul | **13.65** | **20.1%** | 12.48 / 14.54 / 15.11 | `1.11x` |
| Attention (MLA / FIA / Indexer) | **12.60** | **18.6%** | 12.42 / 12.72 / 12.82 | `1.02x` |
| MoE Routed GEMM (GroupedMatmul) | **9.30** | **13.7%** | 8.93 / 9.47 / 9.75 | `1.05x` |
| Memory / Layout / Other | **7.83** | **11.6%** | 7.44 / 8.06 / 8.22 | `1.05x` |
| TP/DP Collective (HCCL) | **7.41** | **10.9%** | 6.68 / 7.81 / 8.00 | `1.08x` |
| DeepEP All2All Dispatch | **5.12** | **7.5%** | 4.83 / 5.25 / 5.29 | `1.03x` |
| MoE SwiGLU Activation | **4.25** | **6.3%** | 4.03 / 4.39 / 4.54 | `1.07x` |
| Quant / Norm / Routing | **3.95** | **5.8%** | 3.80 / 4.10 / 4.20 | `1.06x` |
| DeepEP All2All Combine | **3.73** | **5.5%** | 3.23 / 4.04 / 4.22 | `1.13x` |

- **EPLB Amdahl Ceiling**: Routed `GroupedMatmul` share = **`13.71%`** (`Max/Mean = 1.049x`), DeepEP Dispatch+Combine = **`13.03%`**, MoE SwiGLU = **`6.27%`** → Conservative EPLB ceiling = **`+0.64%`**, Upper-bound = **`+1.70%`**.

<details><summary>Top 15 Hardware Kernels — EP64_bs64_EPLB_OFF (per 75-MoE-layer step)</summary>

| Kernel (`OP Type`) | Mean (ms/step) | Share (%) | Min / Max (ms) | Max/Mean |
| :--- | :---: | :---: | :---: | :---: |
| `QuantBatchMatmulV3` | 10.25 | 15.1% | 9.08 / 11.72 | `1.14x` |
| `SparseFlashAttention` | 9.77 | 14.4% | 9.63 / 9.90 | `1.01x` |
| `GroupedMatmul` | 9.30 | 13.7% | 8.93 / 9.75 | `1.05x` |
| `MoeLowLatencyDispatchV2` | 5.12 | 7.5% | 4.83 / 5.29 | `1.03x` |
| `MoeLowLatencyCombineV2` | 3.73 | 5.5% | 3.23 / 4.22 | `1.13x` |
| `SwiGlu` | 3.40 | 5.0% | 3.15 / 3.56 | `1.05x` |
| `hcom_allGather_` | 3.35 | 4.9% | 2.99 / 3.71 | `1.11x` |
| `ScatterNdUpdate` | 3.21 | 4.7% | 2.93 / 3.48 | `1.08x` |
| `DynamicQuant` | 2.55 | 3.8% | 2.42 / 2.78 | `1.09x` |
| `hcom_reduceScatter_` | 1.94 | 2.9% | 1.63 / 2.29 | `1.18x` |
| `MatMulV2` | 1.41 | 2.1% | 1.38 / 1.44 | `1.02x` |
| `allgatherAicpuKernel` | 1.23 | 1.8% | 1.16 / 1.33 | `1.09x` |
| `Cast` | 1.21 | 1.8% | 1.14 / 1.30 | `1.08x` |
| `fused_split_qk_norm_kernel_0` | 0.97 | 1.4% | 0.88 / 1.10 | `1.14x` |
| `Transpose` | 0.97 | 1.4% | 0.89 / 1.04 | `1.08x` |

</details>

### 2.3 `EP64_bs64_EPLB_ON` (`64` Dies, median `4.16` full steps, kernel-sum `67.24 ms`/step)

| Operator Category | Mean (ms/step) | Share (%) | Min / P90 / Max (ms) | Cross-Rank Max/Mean |
| :--- | :---: | :---: | :---: | :---: |
| Dense / MLA / Shared Q-MatMul | **12.96** | **19.3%** | 12.26 / 13.56 / 14.14 | `1.09x` |
| Attention (MLA / FIA / Indexer) | **12.53** | **18.6%** | 12.36 / 12.63 / 12.73 | `1.01x` |
| MoE Routed GEMM (GroupedMatmul) | **11.02** | **16.4%** | 10.85 / 11.12 / 11.15 | `1.01x` |
| Memory / Layout / Other | **8.25** | **12.3%** | 7.89 / 8.46 / 8.57 | `1.04x` |
| TP/DP Collective (HCCL) | **6.85** | **10.2%** | 6.10 / 7.22 / 7.32 | `1.07x` |
| DeepEP All2All Dispatch | **4.43** | **6.6%** | 4.16 / 4.58 / 4.68 | `1.06x` |
| MoE SwiGLU Activation | **4.24** | **6.3%** | 4.04 / 4.39 / 4.50 | `1.06x` |
| Quant / Norm / Routing | **4.01** | **6.0%** | 3.85 / 4.14 / 4.24 | `1.06x` |
| DeepEP All2All Combine | **2.95** | **4.4%** | 2.69 / 3.07 / 3.28 | `1.11x` |

- **EPLB Amdahl Ceiling**: Routed `GroupedMatmul` share = **`16.39%`** (`Max/Mean = 1.012x`), DeepEP Dispatch+Combine = **`10.98%`**, MoE SwiGLU = **`6.30%`** → Conservative EPLB ceiling = **`+0.19%`**, Upper-bound = **`+1.01%`**.

<details><summary>Top 15 Hardware Kernels — EP64_bs64_EPLB_ON (per 75-MoE-layer step)</summary>

| Kernel (`OP Type`) | Mean (ms/step) | Share (%) | Min / Max (ms) | Max/Mean |
| :--- | :---: | :---: | :---: | :---: |
| `GroupedMatmul` | 11.02 | 16.4% | 10.85 / 11.15 | `1.01x` |
| `SparseFlashAttention` | 9.65 | 14.3% | 9.53 / 9.77 | `1.01x` |
| `QuantBatchMatmulV3` | 9.55 | 14.2% | 8.86 / 10.77 | `1.13x` |
| `MoeLowLatencyDispatchV2` | 4.43 | 6.6% | 4.16 / 4.68 | `1.06x` |
| `SwiGlu` | 3.39 | 5.0% | 3.20 / 3.64 | `1.07x` |
| `MoeLowLatencyCombineV2` | 2.95 | 4.4% | 2.69 / 3.28 | `1.11x` |
| `ScatterNdUpdate` | 2.92 | 4.3% | 2.65 / 3.14 | `1.07x` |
| `hcom_allGather_` | 2.73 | 4.1% | 2.37 / 3.12 | `1.14x` |
| `DynamicQuant` | 2.60 | 3.9% | 2.44 / 2.81 | `1.08x` |
| `hcom_reduceScatter_` | 1.92 | 2.9% | 1.56 / 2.34 | `1.22x` |
| `MatMulV2` | 1.40 | 2.1% | 1.35 / 1.44 | `1.02x` |
| `Cast` | 1.26 | 1.9% | 1.21 / 1.30 | `1.04x` |
| `allgatherAicpuKernel` | 1.23 | 1.8% | 1.17 / 1.31 | `1.07x` |
| `Transpose` | 0.97 | 1.4% | 0.90 / 1.05 | `1.08x` |
| `fused_split_qk_norm_kernel_0` | 0.97 | 1.4% | 0.87 / 1.07 | `1.11x` |

</details>
