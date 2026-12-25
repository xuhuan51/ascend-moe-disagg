# Stage 4: 16-Node (256-Die) P/D Topology Matrix, Poisson QPS SLA Goodput & AgentX 32K 409/409 Verification

> **Hardware**: 16 × Ascend 910C (Ascend A3 dual-die nodes, **256 Dies / 128 cards**), GLM-5.3 W8A8 (750B, 78 layers + 1-layer native MTP).
>
> **Methodology**: All `2K/1K` (`A3_2k1k`) micro-workloads dropped from headline benchmarks. Every run evaluates industry-standard workloads (**`8K/1K`**, **`16K/1K`**, **`4K/4K`**, **`AgentX 32K`**) under both fixed concurrency (saturation ceiling) and **Poisson arrival-rate QPS sweeps** (`--rate-spec`, measuring honest **Maximum SLA-Satisfying Effective Throughput** under `TTFT ≤ 8s & TPOT ≤ 50ms` and strict `TTFT ≤ 2s & TPOT ≤ 50ms`). All MTP-3 runs use **`--corpus-mode realistic`** and **`PD_CONTEXT_LENGTH=33024` + `PREFILL_MAX_TOTAL_TOKENS=34816`**.

---

## 1. 16-Node (256-Die) Three-Topology Decision Matrix

| Topology & Stack | Job ID | Prefill Pool | Decode Pool | Optimal Workload Regime | Headline Strength |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`12P4D` (Clean L1 Radix)** | `#15236` | `12× TP16/EP16` | `1× 4N EP64` | **Long-Input / Uncached Prefill-Heavy (`16K/1K`, `8K/1K`)** | `16K/1K c=128`: **`703.4 tok/s`** (`+64.2%` vs 4P12D); `8K/1K 1.5 qps`: **`0.496 req/s`** SLA Goodput (`75.0%` pass) |
| **`4P12D` (Clean L1 Radix)** | `#15109` | `4× TP16/EP16` | `3× 4N EP64` | **Long-Output / Non-MTP Decode-Heavy (`4K/4K`)** | `4K/4K` Poisson `0.25 / 0.50 / 0.75 qps`: **all 3 points `100.0%` `8s/50ms` SLA** (up to **`751.1 tok/s`**, `TPOT P99 = 47.44 ms`) |
| **`8P8D` Full-Stack (`HiCache MLA TP-Dedup + EPLB-64 + MTP-3`, Fixed `34816 / ctx=33024`)** | `#15150` / `#15304` | `8× TP16/EP16` (`write_through_selective`, `kernel_ascend`) | `2× 4N EP64` (`EPLB-64`, `MTP-3`) | **Multi-Turn Agent (`AgentX 32K`) & Long-Output with Speculative Decoding (`4K/4K`)** | **`AgentX 32K`: `409/409` completed (`0` errors, `194,545` out tok)**, **`172.0 tok/s`**, `TTFT P50 = 1.32 s`, `TPOT P50 = 29.74 ms`, **`0.279 req/s` SLA Goodput** *(vs `0.076` / `0.052` on 1020s-capped 12P4D/4P12D; full matched-409 uncensored baseline replay pending)*; `4K/4K 1.0 qps`: **`952.5 tok/s`** (`91.7%` burst SLA, `TPOT P50 = 30.08 ms`) |

---

## 2. Fixed-Concurrency Saturation Comparison (16 Nodes / 256 Dies)

| Workload | `4P12D` (`#15109`) Output / TTFT P50 / TPOT P50 | `8P8D Full-Stack MTP` (`#15150`) Output / TTFT P50 / TPOT P50 | `12P4D` (`#15236`) Output / TTFT P50 / TPOT P50 | Winner |
| :--- | :---: | :---: | :---: | :--- |
| **`8K/1K c=128`** | `778.4 tok/s` / `61.29 s` / `45.60 ms` | `733.6 tok/s` / `45.08 s` / `51.82 ms` | **`1,000.8 tok/s`** / **`29.76 s`** / `57.50 ms` | **`12P4D`** (`+28.6%` vs 4P12D) |
| **`8K/1K c=256`** | `901.5 tok/s` / `114.38 s` / `45.76 ms` | `750.4 tok/s` / `146.83 s` / `75.00 ms` | **`1,307.7 tok/s`** / **`73.47 s`** / `57.59 ms` | **`12P4D`** (`+45.1%` vs 4P12D) |
| **`16K/1K c=128`** | `428.4 tok/s` / `118.70 s` / `45.37 ms` | `525.5 tok/s` / `90.91 s` / **`38.79 ms`** | **`703.4 tok/s`** / **`69.65 s`** / `47.90 ms` | **`12P4D`** (`+64.2%` vs 4P12D) |
| **`4K/4K c=128`** | `1,483.2 tok/s` / `31.34 s` / `76.90 ms` | **`1,567.3 tok/s`** / `20.62 s` / **`49.16 ms`** | `1,484.3 tok/s` / **`13.47 s`** / `82.07 ms` | **`8P8D Full-Stack`** (`1.67x` lower TPOT vs 12P4D) |

> **Honesty Note**: Under fixed batch saturation (`c=128/256`), `8s/50ms` SLA Goodput is `~0%` across all three topologies due to simultaneous request queuing — confirming why online serving capacity MUST be evaluated via **Poisson arrival-rate QPS sweeps** below.

> **Methodological Audit & Transparency Notes**:
> 1. **Full-Stack vs Clean Comparison (Confounded Variables)**: `8P8D Full-Stack` (`#15150 / #15304`) enables `HiCache + MLA TP-Dedup + Online EPLB-64 + Native MTP-3`, whereas `4P12D` (`#15109`) and `12P4D` (`#15236`) run clean L1 Radix without HiCache/MTP. Thus `4P12D` vs `12P4D` isolates P/D ratio cleanly, while `8P8D Full-Stack` compares full serving stacks across deployment regimes; isolating P/D ratio across all three topologies requires an additional **`8P8D Clean Baseline`** under identical optimization flags and input lengths.
> 2. **Input-Length Parity Disclosure**: In `#15150 / #15304`, `--corpus-mode realistic` originally estimated `1.3 tok/word` (vs GLM-5.3 BPE's actual `~1.53 tok/word`), causing `8P8D` prompts to average **`+17.4%` longer** (`~9,614 / 19,232 / 4,818` tokens) than `calibrated` (`8,192 / 16,384 / 4,096`) in `4P12D` and `12P4D`. This partially amplified `8P8D`'s uncached Prefill TTFT penalty below; `scripts/bench/run_2p2d_suite.py` has since been recalibrated to `1.53 tok/word` + optional `--tokenizer-path` exact trimming.
> 3. **Finite-Burst Poisson Sweeps vs Sustained Steady-State Capacity**: Each Poisson sweep below dispatches a finite burst of `N = 24..64` requests (`drain_dominated=True` on long-output runs). While Tables 3.1–3.3 report **both** raw `wall` Goodput (`sla_ok / wall_s`) and **Arrival Goodput (`Target QPS × SLA Pass`)**, finite bursts cannot by themselves prove sustained steady-state capacity; formal steady-state certification requires open-loop runs satisfying `dispatch_window_s >= 3 × E2E_P50` (`steady_state_qualified=True`).
> 4. **AgentX Right-Censoring & Per-Request Auditability**: In Section 4, `4P12D` (`#15109`, `233/409`) and `12P4D` (`#15236`, `279/409`) hit a `1,020 s` stop-dispatch/drain cap (`hard_timed_out=True`), whereas `8P8D Full-Stack` (`#15304`) completed all `409/409` in `1,130.8 s`. Accordingly, the observed `3.67× / 5.37×` Goodput gap reflects this capped run rather than a matched-409 deterministic ratio. Sanitized per-request logs for all three runs are now archived under [`results/agentx_raw_audit/`](agentx_raw_audit/), independently confirming `#15304` **`409/409` Strict OK (`empty=0`, `trunc=0`)**, `#15109` `233/409` Strict OK (censored), and `#15236` `279/409` Strict OK (censored).

---

## 3. Production SLA Goodput — Poisson QPS Arrival-Rate Sweeps (`8s/50ms` & `2s/50ms`)

### 3.1 `8K/1K` Poisson QPS Sweep

| Topology | Target QPS | OK | Output (`tok/s`) | TTFT P50 / P99 | TPOT P50 / P99 | `8s/50ms` SLA Pass | Raw `wall` Goodput (`req/s`) | Arrival Goodput (`QPS × Pass`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4P12D` (`#15109`) | `0.50` | `32/32` | `321.8` | `7.06 / 20.35 s` | `45.57 / 47.19 ms` | `56.2%` | `0.177` | `0.281` |
| `4P12D` (`#15109`) | `1.00` | `48/48` | `457.1` | `13.46 / 23.64 s` | `45.64 / 47.28 ms` | `25.0%` | `0.112` | `0.250` |
| `8P8D Full-Stack` (`#15150`, ~9.6K in) | `1.00` | `48/48` | `550.8` | `8.01 / 18.44 s` | **`37.00 / 53.45 ms`** | `41.7%` | `0.224` | `0.417` |
| `8P8D Full-Stack` (`#15150`, ~9.6K in) | `1.50` | `64/64` | `681.1` | `9.38 / 18.74 s` | **`30.15 / 46.06 ms`** | `39.1%` | `0.260` | `0.587` |
| `8P8D Full-Stack` (`#15304`, ~9.6K in) | `1.00` | `48/48` | `553.6` | `11.40 / 22.40 s` | **`33.11 / 44.90 ms`** | `18.8%` | `0.101` | `0.188` |
| `8P8D Full-Stack` (`#15304`, ~9.6K in) | `1.50` | `64/64` | `663.1` | `10.04 / 23.15 s` | **`31.10 / 47.81 ms`** | `32.8%` | `0.212` | `0.492` |
| **`12P4D` (`#15236`)** | **`1.00`** | `48/48` | `509.9` | **`5.76 / 12.64 s`** | `47.41 / 47.96 ms` | **`77.1%`** | `0.384` | `0.771` |
| **`12P4D` (`#15236`)** | **`1.50`** | `64/64` | `676.6` | **`6.84 / 11.54 s`** | `47.28 / 48.48 ms` | **`75.0%`** | **`0.496`** | **`1.125`** |
| **`12P4D` (`#15236`)** | `2.00` | `64/64` | `707.5` | `6.86 / 17.72 s` | `47.23 / 48.74 ms` | `65.6%` | `0.453` | **`1.312`** |

### 3.2 `16K/1K` Poisson QPS Sweep

| Topology | Target QPS | OK | Output (`tok/s`) | TTFT P50 / P99 | TPOT P50 / P99 | `8s/50ms` SLA Pass | Raw `wall` Goodput (`req/s`) | Arrival Goodput (`QPS × Pass`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4P12D` (`#15109`) | `0.25` | `24/24` | `154.8` | `8.88 / 26.51 s` | `45.63 / 47.12 ms` | `50.0%` | `0.076` | `0.125` |
| `4P12D` (`#15109`) | `0.50` | `32/32` | `233.1` | `11.01 / 26.72 s` | `45.57 / 47.31 ms` | `25.0%` | `0.057` | `0.125` |
| `8P8D Full-Stack` (`#15304`, ~19.2K in) | `0.50` | `32/32` | `279.5` | `8.47 / 27.65 s` | **`28.78 / 42.11 ms`** | `0.0%` | `0.000` | `0.000` |
| **`12P4D` (`#15236`)** | **`0.50`** | `32/32` | `241.3` | **`7.15 / 18.20 s`** | `47.04 / 47.28 ms` | **`65.6%`** | **`0.155`** | `0.328` |
| `12P4D` (`#15236`) | `0.75` | `48/48` | `400.3` | `10.50 / 32.45 s` | `46.84 / 48.57 ms` | `33.3%` | `0.130` | `0.250` |
| `12P4D` (`#15236`) | `1.00` | `48/48` | `400.4` | `10.46 / 20.63 s` | `47.74 / 48.40 ms` | `41.7%` | `0.163` | **`0.417`** |

### 3.3 `4K/4K` Poisson QPS Sweep (Long-Output Regime)

| Topology | Target QPS | OK | Output (`tok/s`) | TTFT P50 / P99 | TPOT P50 / P99 | `8s/50ms` SLA Pass | `2s/50ms` SLA Pass | Raw `wall` Goodput (`req/s`) | Arrival Goodput (`QPS × Pass`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`4P12D` (`#15109`)** | `0.25` | `24/24` | `311.6` | `1.84 / 3.59 s` | `46.79 / 47.10 ms` | **`100.0%`** | `70.8%` | `0.076` | `0.250` |
| **`4P12D` (`#15109`)** | `0.50` | `32/32` | `564.6` | `1.96 / 5.16 s` | `47.05 / 47.23 ms` | **`100.0%`** | `50.0%` | `0.138` | `0.500` |
| **`4P12D` (`#15109`)** | **`0.75`** | `48/48` | **`751.1`** | **`1.84 / 5.17 s`** | `47.18 / 47.44 ms` | **`100.0%`** | `58.3%` | `0.183` | **`0.750`** |
| `12P4D` (`#15236`) | `0.25` | `24/24` | `306.9` | **`1.82 / 3.13 s`** | `47.15 / 47.19 ms` | **`100.0%`** | **`95.8%`** | `0.075` | `0.250` |
| `12P4D` (`#15236`) | `0.50` | `32/32` | `561.9` | **`1.82 / 4.82 s`** | `47.43 / 47.51 ms` | **`100.0%`** | **`87.5%`** | `0.137` | `0.500` |
| `8P8D Full-Stack` (`#15304`, ~4.8K in) | `0.75` | `48/48` | `806.1` | `4.85 / 9.41 s` | **`34.96 / 47.79 ms`** | `89.6%` | `0.0%` | `0.176` | `0.672` |
| **`8P8D Full-Stack` (`#15304`, ~4.8K in)** | **`1.00`** | `48/48` | **`952.5`** | `5.22 / 10.06 s` | **`30.08 / 42.74 ms`** | **`91.7%`** | `0.0%` | **`0.213`** | **`0.917`** |

> **Honest Architectural Trade-Off Discovered**: Enabling `SPEC_ALGO=EAGLE` on Prefill runs an extra draft prefill pass and reduces Prefill KV headroom (`34,816` vs `40,960`), adding `~3 s` TTFT on **0%-hit uncached** random prompts (`8K/1K`, `16K/1K`, `4K/4K`). Conversely, on **prefix-reusing multi-turn Agents (`AgentX 32K`)**, HiCache `write_through_selective` + `kernel_ascend` + MLA TP-Dedup eliminates `>85%` of prefill work (`TTFT P50 = 1.32 s`) while MTP-3 cuts `TPOT P50` by `1.59x`!

---

## 4. P0-1 Closure: 16-Node `AgentX 32K` — `409/409` Completion (vs 1020s-Capped Baselines)

> **Fairness & Verification Scope**: `4P12D` (`#15109`) and `12P4D` (`#15236`) stopped dispatching under a `1,020 s` cap (`233/409` and `279/409` completed, **right-censored**), whereas `8P8D Full-Stack` (`#15304`) ran uncensored to **`409/409`** (`1,130.8 s`). Comparisons below therefore show observed advantage in this run, not a matched-409 deterministic multiplier. Sanitized per-request logs in [`results/agentx_raw_audit/`](agentx_raw_audit/) independently verify `#15304` **`409/409` Strict OK (`0` empty, `0` truncated)**; uncensored `409/409` baseline replays are pending cluster availability.

| Configuration (16 Nodes / 256 Dies) | Job ID | Completed / Planned (Audit Status) | Empty / Errors | Output (`tok/s`) | TTFT P50 / P99 | TPOT P50 / P99 | `8s/50ms` SLA Pass (of Dispatched) / Goodput | `2s/50ms` SLA Pass (of Dispatched) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4P12D` (L1 Radix, No MTP) | `#15109` | `233/409` (**Censored at 1020s**, 234 dispatched) | `0` empty / `1` timeout | `100.4` | `14.80 / 75.42 s` | `46.41 / 47.56 ms` | `22.6%` / `0.052 req/s` | `11.5%` |
| `12P4D` (L1 Radix, No MTP) | `#15236` | `279/409` (**Censored at 1020s**, 282 dispatched) | `0` empty / `3` timeout | `116.4` | `14.58 / 35.37 s` | `47.22 / 48.21 ms` | `27.7%` / `0.076 req/s` | `11.3%` |
| Historical `8P8D H6` (`ctx=32768`) | `#14670` | `399/409` | **`10`** (ctx bug) | `152.4` | `1.24 / 16.81 s` | `34.50 / — ms` | — / `0.195 req/s` | — |
| **`8P8D Full-Stack FIXED` (`ctx=33024`, `max_total_tokens=34816`, `write_through_selective` + `kernel_ascend` + MLA TP-Dedup + EPLB-64 + MTP-3)** | **`#15304`** | **`409/409` Strict OK** ([raw log](agentx_raw_audit/s2b_16n_8p8d_15304_agentx_responses.jsonl)) | **`0` empty / `0` trunc** | **`172.0`** *(observed vs 1020s-capped 100.4 / 116.4)* | **`1.32 / 18.50 s`** | **`29.74 / 84.39 ms`** | **`77.0%` / `0.279 req/s`** *(observed `3.67x`/`5.37x` vs capped baselines; matched-409 pending)* | **`60.1%`** |

### Two Root-Cause Fixes Verified End-to-End on 256 Dies
1. **`PD_CONTEXT_LENGTH=33024` under `SPEC_ALGO=EAGLE`**: Accounts for SGLang `tokenizer_manager.py` reserving `num_reserved_tokens=4` for MTP `draft=4`, completely eliminating all `10/409` boundary rejections at `input+output ∈ {32765, 32766}`.
2. **`PREFILL_MAX_TOTAL_TOKENS=34816` (`PREFILL_MEM_FRACTION=0.88`) under `SPEC_ALGO=EAGLE`**: Replaced the legacy `24576` default (which starved `>24,576`-token `AgentX` prompts in Prefill waiting queue in `#15150`), enabling all `409/409` requests up to `32,766` tokens to finish with **zero timeouts and zero OOMs** in `1,130.8 s` (`18.85 min`).
