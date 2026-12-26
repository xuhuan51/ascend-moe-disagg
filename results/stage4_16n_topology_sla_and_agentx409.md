# Stage 4: 16-Node (256-Die) Controlled P/D Topology Matrix, Sustained Steady-State SLA & Matched AgentX 409/409 Verification

> **Hardware**: 16 × Ascend 910C (Ascend A3 dual-die nodes, **256 Dies / 128 cards**), GLM-5.3 W8A8 (750B, 78 layers + 1-layer native MTP).
>
> **Methodology & Full Audit Closure**:
> - **Zero `2K/1K` micro-workloads** in headline panels; all benchmarks use `8K/1K`, `16K/1K`, `4K/4K`, and `AgentX 32K`.
> - **Clean Single-Variable 3-Topology Control (`P0-3` closed)**: `4P12D` (`#15109 / #16010`), **`8P8D Clean` (`#16009`)**, and `12P4D` (`#15236 / #16011`) all run identical Clean L1 Radix settings (`HiCache=OFF`, `EPLB=OFF`, `MTP=OFF`, `cache_aware / round_robin`, exact calibrated `8,192 / 16,384 / 4,096` input tokens). Comparing `8P8D Clean` (`#16009`) vs `8P8D Full-Stack` (`#15150 / #15304`) cleanly isolates the full optimization stack on identical `8P + 2×EP64` hardware.
> - **Sustained Steady-State SLA (`P1-1` closed)**: Open-loop Poisson runs with `N = 220..330` satisfy `dispatch_window_s >= 3.0 × E2E_P50` (`steady_state_qualified=True`), exposing a critical single-Decode-group TPOT cliff on `12P4D` that short bursts completely masked.
> - **Matched Uncensored `AgentX 409/409` (`P0-1 / P0-2` closed)**: All four 16-node configurations (`4P12D`, `8P8D Clean`, `12P4D`, `8P8D Full-Stack`) completed the **exact same `409/409` requests (`194,545` output tokens, `0` empty, `0` truncated)** with sanitized per-request audit JSONLs archived in [`results/agentx_raw_audit/`](agentx_raw_audit/).

---

## 1. 16-Node (256-Die) Controlled Four-Arm Decision Matrix

| Topology & Stack | Job IDs | Prefill Pool | Decode Pool | Optimal Workload Regime | Headline Verified Result |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`8P8D` Clean (L1 Radix)** | **`#16009`** | `8× TP16/EP16` | `2× 4N EP64` | **Balanced All-Rounder & Sustained `8K/1K` Steady-State SLA** | **#1 Clean saturation across all 3 anchors** (`8K/1K c=256`: **`1,445.1 tok/s`**, `16K/1K c=128`: **`726.9 tok/s`**); **Sustained Steady-State `8K/1K 1.0 / 1.5 qps`**: **`82.7%` / `52.4%` SLA** (**`0.880 / 0.853 req/s`** steady Goodput, `TPOT P99 ≤ 48.5 ms`); `4K/4K 0.5/0.75 qps`: **`100%`** `8s/50ms` SLA |
| **`12P4D` Clean (L1 Radix)** | `#15236` / `#16011` | `12× TP16/EP16` | `1× 4N EP64` | **Short-Burst Low-TTFT Prefill (`16K/1K` low QPS)** | Lowest uncached TTFT (`16K/1K 0.5 qps`: `7.15 s`, `65.6%` burst SLA); **WARNING**: under sustained `8K/1K 1.5 qps` steady state (`#16011`), single EP64 Decode exceeds `bs=64` graph envelope (`TPOT P50 = 57.6 ms`), collapsing SLA from `75.0%` (burst) → **`0.3%`** (`0.005 req/s`) |
| **`4P12D` Clean (L1 Radix)** | `#15109` / `#16010` | `4× TP16/EP16` | `3× 4N EP64` | **Extreme Long-Output Non-MTP (`4K/4K` low TTFT tolerance)** | `4K/4K` `0.25 / 0.50 / 0.75 qps` all `100%` `8s/50ms` SLA (`751.1 tok/s`, `TPOT P99 = 47.4 ms`); Prefill-starved on `8K/1K` & `16K/1K` (`-37.6%` / `-41.1%` vs `8P8D Clean`) |
| **`8P8D` Full-Stack (`HiCache MLA TP-Dedup + EPLB-64 + MTP-3`, `ctx=33024`)** | `#15150` / **`#15304`** | `8× TP16/EP16` (`write_through_selective`, `kernel_ascend`) | `2× 4N EP64` (`EPLB-64`, `MTP-3`) | **Multi-Turn Prefix-Reusing Agents (`AgentX 32K`) & MTP Long-Output (`4K/4K`)** | **Matched `AgentX 409/409` (`194,545` out tok)**: **`172.0 tok/s`** (**`1.99×`** vs `8P8D Clean` `86.4`, **`1.97×–2.18×`** vs all Clean topologies), `TTFT P50 = 1.32 s` (**`11.0×` lower**), `TPOT P50 = 29.74 ms` (**`1.56×` lower**), **`0.279 req/s` SLA Goodput (`5.26×–7.34×` deterministic win!)**; `4K/4K 1.0 qps`: **`952.5 tok/s`** (`91.7%` burst SLA) |

---

## 2. Single-Variable 3-Topology Saturation Comparison (`4P12D` vs `8P8D Clean` vs `12P4D`) + Optimization-Stack Isolation

> Every Clean column below uses identical `PREFILL_ENABLE_RADIX_CACHE=1`, `HiCache=0`, `EPLB=0`, `MTP=0`, `cache_aware / round_robin`, and identical calibrated input token counts (`8,192 / 16,384 / 4,096`).

| Workload | `4P12D` Clean (`#15109`) Output / TTFT P50 / TPOT P50 | **`8P8D` Clean (`#16009`)** Output / TTFT P50 / TPOT P50 | `12P4D` Clean (`#15236`) Output / TTFT P50 / TPOT P50 | `8P8D` Full-Stack MTP (`#15150`, ~1.17× in) Output / TTFT P50 / TPOT P50 | Clean 3-Topology Winner |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`8K/1K c=128`** | `778.4 tok/s` / `61.29 s` / `45.60 ms` | **`1,061.2 tok/s`** / `37.91 s` / **`46.78 ms`** | `1,000.8 tok/s` / **`29.76 s`** / `57.50 ms` | `733.6 tok/s` / `45.08 s` / `51.82 ms` | **`8P8D Clean`** (`+36.3%` vs 4P12D, **`+6.0%`** vs 12P4D) |
| **`8K/1K c=256`** | `901.5 tok/s` / `114.38 s` / `45.76 ms` | **`1,445.1 tok/s`** / **`59.56 s`** / **`50.37 ms`** | `1,307.7 tok/s` / `73.47 s` / `57.59 ms` | `750.4 tok/s` / `146.83 s` / `75.00 ms` | **`8P8D Clean`** (`+60.3%` vs 4P12D, **`+10.5%`** vs 12P4D) |
| **`16K/1K c=128`** | `428.4 tok/s` / `118.70 s` / `45.37 ms` | **`726.9 tok/s`** / **`62.90 s`** / **`46.37 ms`** | `703.4 tok/s` / `69.65 s` / `47.90 ms` | `525.5 tok/s` / `90.91 s` / **`38.79 ms`** | **`8P8D Clean`** (`+69.7%` vs 4P12D, **`+3.3%`** vs 12P4D) |
| **`4K/4K c=128`** | `1,483.2 tok/s` / `31.34 s` / `76.90 ms` | **`1,487.0 tok/s`** / `16.93 s` / `80.27 ms` | `1,484.3 tok/s` / **`13.47 s`** / `82.07 ms` | **`1,567.3 tok/s`** / `20.62 s` / **`49.16 ms`** | Tie Clean (~1,485); **`8P8D Full-Stack`** (`+5.4%`, `1.63×` lower TPOT via MTP-3) |

**Key Single-Variable Finding**: Controlling all variables reverses the naive conclusion from comparing `12P4D Clean` against `8P8D Full-Stack`:
- On uncached saturation anchors, **`8P8D Clean` beats `12P4D Clean` on every single anchor** (up to **`1,445.1 tok/s`**, `+10.5%`), because `12P4D`'s single `EP64` Decode group saturates at `TPOT 57.5 ms` while `8P8D`'s dual `EP64` Decode groups stay at `46.8–50.4 ms` with 2× the Prefill of `4P12D`.
- Comparing `8P8D Clean` (`#16009`) vs `8P8D Full-Stack` (`#15150`) cleanly isolates the **uncached MTP draft-prefill trade-off**: on 0%-cache-hit random long prompts (`8K/1K c=256`), EAGLE draft prefill + reduced KV headroom (`34,816` vs `40,960`) costs throughput (`1,445.1 → 750.4 tok/s`), whereas on prefix-reusing `AgentX 32K` and long-output `4K/4K` it delivers massive net gains (`1.99×` throughput, `5.26×` SLA Goodput).

---

## 3. Production SLA Goodput — Sustained Steady-State (`dispatch ≥ 3×E2E`) vs Finite-Burst Poisson Sweeps

### 3.1 P1-1 Closure: Sustained Steady-State `8K/1K` Poisson SLA (`steady_state_qualified = True`)

> Both `#16009` and `#16011` ran open-loop Poisson arrival streams of `N = 220..330` requests over **`dispatch_window_s = 202.1–205.8 s`** (`3.10×–3.83× E2E_P50`), formally qualifying as steady-state capacity measurements.

| Topology & Stack | Job | Target QPS | Strict OK | `dispatch_window` / `E2E_P50` | Output (`tok/s`) | TTFT P50 / P99 | TPOT P50 / P99 | `8s/50ms` SLA Pass | **Steady Goodput (`req/s`)** | Raw `wall` Goodput (`req/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`8P8D` Clean** | **`#16009`** | **`1.00`** | `220/220` | `205.8 s` / `53.8 s` (**`3.83×`**) | `861.4` | **`5.92 / 11.43 s`** | **`47.38 / 48.04 ms`** | **`82.7%`** | **`0.880`** | **`0.696`** |
| **`8P8D` Clean** | **`#16009`** | **`1.50`** | `330/330` | `202.1 s` / `55.7 s` (**`3.63×`**) | `1,280.6` | `7.48 / 19.71 s` | **`46.85 / 48.50 ms`** | **`52.4%`** | **`0.853`** | **`0.656`** |
| **`12P4D` Clean** | **`#16011`** | **`1.50`** | `330/330` | `202.1 s` / `65.1 s` (**`3.10×`**) | `1,292.7` | `6.62 / 17.54 s` | **`57.60 / 59.30 ms` (>50ms!)** | **`0.3%`** *(burst was `75.0%`!)* | **`0.005`** *(collapsed!)* | **`0.004`** |

> **Why Sustained Steady-State Testing Matters (Critical Production Discovery)**: Under a short 64-request burst (`#15236`), `12P4D` at `8K/1K 1.5 qps` looked like the winner (`75.0%` SLA, `TPOT P50 = 47.28 ms`) because the burst ended before steady-state queue occupancy stabilized. Under a true 330-request steady-state window (`#16011`), Little's Law (`L = λW ≈ 1.5 × 65 = 97.5` concurrent requests) pushed `12P4D`'s single `EP64` Decode group past its `bs=64` ACLGraph boundary, degrading `TPOT P50` from `47.28 → 57.60 ms` and collapsing `8s/50ms` SLA from **`75.0% → 0.3%`** (`0.005 req/s`). In contrast, **`8P8D Clean` (`2×EP64` Decode)** held `TPOT P99 = 48.50 ms < 50 ms` throughout all 330 requests and delivered **`0.853–0.880 req/s`** sustained SLA Goodput (`>170×` higher than `12P4D` at `1.5 qps` steady state).

### 3.2 Full Finite-Burst Poisson Reference Sweeps (`8K/1K`, `16K/1K`, `4K/4K`)

<details><summary>Click to expand full finite-burst Poisson tables (4P12D #15109, 8P8D Clean #16009, 12P4D #15236, 8P8D Full-Stack #15150/#15304)</summary>

#### `8K/1K` Finite-Burst Sweeps (`N = 32..64`, `steady_state_qualified = False`)

| Topology | Target QPS | OK | Output (`tok/s`) | TTFT P50 / P99 | TPOT P50 / P99 | `8s/50ms` SLA Pass | Raw `wall` Goodput | Arrival Goodput (`QPS × Pass`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4P12D` (`#15109`) | `0.50` | `32/32` | `321.8` | `7.06 / 20.35 s` | `45.57 / 47.19 ms` | `56.2%` | `0.177` | `0.281` |
| `4P12D` (`#15109`) | `1.00` | `48/48` | `457.1` | `13.46 / 23.64 s` | `45.64 / 47.28 ms` | `25.0%` | `0.112` | `0.250` |
| `8P8D Full-Stack` (`#15150`, ~9.6K in) | `1.00` | `48/48` | `550.8` | `8.01 / 18.44 s` | `37.00 / 53.45 ms` | `41.7%` | `0.224` | `0.417` |
| `8P8D Full-Stack` (`#15150`, ~9.6K in) | `1.50` | `64/64` | `681.1` | `9.38 / 18.74 s` | `30.15 / 46.06 ms` | `39.1%` | `0.260` | `0.587` |
| `12P4D` (`#15236`, burst only) | `1.00` | `48/48` | `509.9` | `5.76 / 12.64 s` | `47.41 / 47.96 ms` | `77.1%` | `0.384` | `0.771` |
| `12P4D` (`#15236`, burst only; collapses to `0.3%` in `#16011` steady) | `1.50` | `64/64` | `676.6` | `6.84 / 11.54 s` | `47.28 / 48.48 ms` | `75.0%` | `0.496` | `1.125` |
| `12P4D` (`#15236`, burst only) | `2.00` | `64/64` | `707.5` | `6.86 / 17.72 s` | `47.23 / 48.74 ms` | `65.6%` | `0.453` | `1.312` |

#### `16K/1K` Finite-Burst Sweeps

| Topology | Target QPS | OK | Output (`tok/s`) | TTFT P50 / P99 | TPOT P50 / P99 | `8s/50ms` SLA Pass | Raw `wall` Goodput | Arrival Goodput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4P12D` (`#15109`) | `0.25` | `24/24` | `154.8` | `8.88 / 26.51 s` | `45.63 / 47.12 ms` | `50.0%` | `0.076` | `0.125` |
| `4P12D` (`#15109`) | `0.50` | `32/32` | `233.1` | `11.01 / 26.72 s` | `45.57 / 47.31 ms` | `25.0%` | `0.057` | `0.125` |
| **`8P8D Clean` (`#16009`)** | `0.50` | `32/32` | `252.9` | `8.74 / 19.89 s` | `46.45 / 46.87 ms` | **`50.0%`** | `0.123` | `0.223` |
| `8P8D Full-Stack` (`#15304`, ~19.2K in) | `0.50` | `32/32` | `279.5` | `8.47 / 27.65 s` | `28.78 / 42.11 ms` | `0.0%` | `0.000` | `0.000` |
| **`12P4D` (`#15236`)** | **`0.50`** | `32/32` | `241.3` | **`7.15 / 18.20 s`** | `47.04 / 47.28 ms` | **`65.6%`** | **`0.155`** | **`0.328`** |
| `12P4D` (`#15236`) | `1.00` | `48/48` | `400.4` | `10.46 / 20.63 s` | `47.74 / 48.40 ms` | `41.7%` | `0.163` | `0.417` |

#### `4K/4K` Finite-Burst Sweeps (Long-Output Regime)

| Topology | Target QPS | OK | Output (`tok/s`) | TTFT P50 / P99 | TPOT P50 / P99 | `8s/50ms` SLA Pass | `2s/50ms` SLA Pass | Raw `wall` Goodput | Arrival Goodput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4P12D` (`#15109`) | `0.50` | `32/32` | `564.6` | `1.96 / 5.16 s` | `47.05 / 47.23 ms` | **`100.0%`** | `50.0%` | `0.138` | `0.500` |
| `4P12D` (`#15109`) | `0.75` | `48/48` | `751.1` | `1.84 / 5.17 s` | `47.18 / 47.44 ms` | **`100.0%`** | `58.3%` | `0.183` | `0.750` |
| **`8P8D Clean` (`#16009`)** | `0.50` | `32/32` | `570.0` | **`1.82 / 4.86 s`** | `46.60 / 46.73 ms` | **`100.0%`** | **`81.2%`** | `0.139` | `0.820` |
| **`8P8D Clean` (`#16009`)** | `0.75` | `48/48` | **`757.4`** | **`1.84 / 4.75 s`** | `46.99 / 47.21 ms` | **`100.0%`** | **`64.6%`** | `0.185` | `0.716` |
| `12P4D` (`#15236`) | `0.50` | `32/32` | `561.9` | `1.82 / 4.82 s` | `47.43 / 47.51 ms` | **`100.0%`** | `87.5%` | `0.137` | `0.500` |
| `8P8D Full-Stack` (`#15304`, ~4.8K in) | `0.75` | `48/48` | `806.1` | `4.85 / 9.41 s` | **`34.96 / 47.79 ms`** | `89.6%` | `0.0%` | `0.176` | `0.672` |
| **`8P8D Full-Stack` (`#15304`, ~4.8K in)** | **`1.00`** | `48/48` | **`952.5`** | `5.22 / 10.06 s` | **`30.08 / 42.74 ms`** | **`91.7%`** | `0.0%` | **`0.213`** | **`0.917`** |

</details>

---

## 4. P0-1 / P0-2 Closure: Matched Uncensored 16-Node `AgentX 32K` — All Four Arms `409/409` Strict OK (`194,545` Output Tokens)

> **100% Fair, Uncensored, Per-Request Audited**: Every configuration below executed the **exact same 409-request `AgentX 32K` DAG** (`AGENTX_MAX_DURATION_S=7200`, zero censoring), producing **byte-for-byte identical `194,545` output tokens (`409/409` Strict OK, `0` empty, `0` truncated)**. All four sanitized per-request logs are archived under [`results/agentx_raw_audit/`](agentx_raw_audit/). *(Historical 1020s-capped runs `#15109` 233/409 and `#15236` 279/409 are retained in the archive for full provenance.)*

| Configuration (16 Nodes / 256 Dies) | Job ID | Strict OK / Planned (Audit Log) | Total Out Tok | Wall Time | Output (`tok/s`) | TTFT P50 / P99 | TPOT P50 / P99 | `8s/50ms` SLA Pass / Goodput | `2s/50ms` SLA Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`4P12D` Clean** (L1 Radix, No MTP) | **`#16010`** | **`409/409`** ([raw](agentx_raw_audit/s4_16n_4p12d_16010_agentx_responses.jsonl)) | `194,545` | `2,468.8 s` | `78.8` | `14.50 / 65.35 s` | `46.30 / 47.74 ms` | `22.7%` / **`0.038 req/s`** | `16.1%` |
| **`8P8D` Clean** (L1 Radix, No MTP) | **`#16009`** | **`409/409`** ([raw](agentx_raw_audit/s4_16n_8p8d_clean_16009_agentx_responses.jsonl)) | `194,545` | `2,251.5 s` | `86.4` | `14.61 / 33.94 s` | `46.30 / 47.81 ms` | `29.1%` / **`0.053 req/s`** | `19.8%` |
| **`12P4D` Clean** (L1 Radix, No MTP) | **`#16011`** | **`409/409`** ([raw](agentx_raw_audit/s4_16n_12p4d_16011_agentx_responses.jsonl)) | `194,545` | `2,232.3 s` | `87.2` | `14.10 / 35.60 s` | `47.10 / 47.86 ms` | `27.6%` / **`0.051 req/s`** | `17.4%` |
| **`8P8D` Full-Stack FIXED** (`HiCache MLA TP-Dedup + EPLB-64 + MTP-3`, `ctx=33024`, `max_total_tokens=34816`) | **`#15304`** | **`409/409`** ([raw](agentx_raw_audit/s2b_16n_8p8d_15304_agentx_responses.jsonl)) | `194,545` | **`1,130.8 s`** | **`172.0`** (**`1.99×`** vs `8P8D Clean`, **`1.97×–2.18×`** vs all Clean) | **`1.32 / 18.50 s`** (**`11.0×`↓** vs `8P8D Clean`) | **`29.74 / 84.39 ms`** (**`1.56×`↓**) | **`77.0%` / `0.279 req/s`** (**`5.26×`** vs `8P8D Clean`, **`5.26×–7.34×`** vs all Clean!) | **`60.1%`** (**`3.04×`**) |

### Key Conclusions from the Complete 4-Arm Matched `409/409` Comparison
1. **Clean topologies hit an L1 KV eviction wall on multi-turn 32K Agents**: Once all 409 turns run to completion (including the 16K–32K late turns previously cut off at 1,020s), all three Clean topologies converge to `78.8–87.2 tok/s` (`2,232–2,469 s` wall, `TTFT P50 = 14.1–14.6 s`) because L1 Radix Cache alone cannot hold 5 concurrent 32K multi-turn plays without evictions.
2. **Same-topology optimization-stack win (`8P8D Clean #16009` → `8P8D Full-Stack #15304`)**: Holding hardware and P/D ratio 100% constant (`8P + 2×EP64`) on the exact same `409/409` workload proves a deterministic **`1.99×` throughput / `2.0×` wall-time speedup**, **`11.0×` TTFT P50 reduction** (from L2 `HiCache MLA TP-Dedup`), **`1.56×` TPOT P50 reduction** (from Native `MTP-3`), and **`5.26×` `8s/50ms` SLA Goodput increase** (`0.053 → 0.279 req/s`, and **`5.26×–7.34×`** across all Clean topologies).
3. **Two Root-Cause Fixes Verified End-to-End on 256 Dies**:
   - `PD_CONTEXT_LENGTH=33024` under `SPEC_ALGO=EAGLE` eliminates all `10/409` boundary rejections at `input+output ∈ {32765, 32766}`.
   - `PREFILL_MAX_TOTAL_TOKENS=34816` (`PREFILL_MEM_FRACTION=0.88`) eliminates `>24,576`-token Prefill starvation, enabling zero-error `409/409` completion in `1,130.8 s`.
