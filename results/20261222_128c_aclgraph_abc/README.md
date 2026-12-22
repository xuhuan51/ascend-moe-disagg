# GLM-5.3 W8A8 910C 2P2D A/B/C Benchmark Results (2026-12-22, 128 CPUs/node + FIA + MultiStream + ACLGraph)

## Key Breakthroughs in This Run
1. **Slurm CPU Bottleneck Fixed (`5b377ae`)**: Added `--cpus-per-task=128` (was default 1 CPU / 2 threads on 640-core nodes, causing 22x CPU oversubscription and 100ms+ Host bubbles).
   - Cold startup + ACLGraph capture: `40 min -> 10-13 min` (4x faster).
   - 8K TTFT: `120-149s -> 6.9s` (20x faster).
   - Decode single-req speed: `6.4 tok/s -> 21-24 tok/s` (`TPOT 41-48 ms`).
2. **Ascend FIA + MultiStream + Chunked Prefill 4096 (`4cbc097`)**: Enabled `ASCEND_USE_FIA=1`, `SGLANG_NPU_USE_MULTI_STREAM=1`, `--chunked-prefill-size 4096`.
3. **L4 Ascend Profiler (`14274` device_0)**: Confirmed 62-layer Decode ACLGraph NPU busy time is only `~12.6 ms/step` (`37.71 ms` across 3 steps).

## Fixed-Length Anchors Comparison (A vs B vs C)

| Anchor | Group A (`14279`, 2xEP16) | Group B (`14280`, EP32 DPA off) | Group C (`14281`, EP32 DPA on) |
| :--- | :--- | :--- | :--- |
| `anchor_A1_8k1k_c1` | 18.7 tok/s (ok=3/3, TTFT=6.98s, TPOT=47.6ms) | 18.3 tok/s (ok=3/3, TTFT=7.08s, TPOT=48.7ms) | 18.7 tok/s (ok=3/3, TTFT=9.21s, TPOT=46.0ms) |
| `anchor_A1_8k1k_c4` | 70.8 tok/s (ok=8/8, TTFT=6.91s, TPOT=47.9ms) | 66.6 tok/s (ok=8/8, TTFT=7.01s, TPOT=53.2ms) | 76.4 tok/s (ok=8/8, TTFT=6.99s, TPOT=45.6ms) |
| `anchor_A1_8k1k_c8` | 133.3 tok/s (ok=16/16, TTFT=6.97s, TPOT=47.8ms) | 122.0 tok/s (ok=16/16, TTFT=7.03s, TPOT=53.0ms) | 133.1 tok/s (ok=16/16, TTFT=7.61s, TPOT=47.1ms) |
| `anchor_A2_2560_4k_c1` | 20.2 tok/s (ok=3/3, TTFT=4.30s, TPOT=48.6ms) | 19.9 tok/s (ok=3/3, TTFT=1.29s, TPOT=49.8ms) | 21.1 tok/s (ok=3/3, TTFT=3.12s, TPOT=46.8ms) |
| `anchor_A2_2560_4k_c4` | 80.5 tok/s (ok=8/8, TTFT=2.39s, TPOT=49.1ms) | 71.9 tok/s (ok=8/8, TTFT=2.49s, TPOT=54.8ms) | 62.4 tok/s (ok=6/8, TTFT=2.61s, TPOT=47.7ms) |
| `anchor_A2_2560_4k_c8` | 156.7 tok/s (ok=16/16, TTFT=7.03s, TPOT=49.0ms) | 142.1 tok/s (ok=16/16, TTFT=7.39s, TPOT=54.5ms) | 123.9 tok/s (ok=12/16, TTFT=7.71s, TPOT=46.9ms) |

## Hardware Telemetry & AgentX 32K Partial Progress

| Group | Job ID | Decode HBM % | AICore % (mean) | HBM BW % (mean/max) | AgentX 32K Partial |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `A_2x_ep16` | `14279` | 96.0% | 45.8% | 13.8% / 23% | done=409/409, ok=47, t=1573.0s, TPOT=49.4ms |
| `B_ep32_dpa_off` | `14280` | 76.0% | 58.7% | 14.0% / 17% | done=409/409, ok=109, t=1337.5s, TPOT=55.82ms |
| `C_ep32_dpa_on` | `14281` | 82.0% | 60.7% | 15.7% / 21% | done=409/409, ok=197, t=1451.6s, TPOT=41.61ms |

## Observations & Next Phase
- **Group C (`EP32 + DPA on`)** beat Group B (`EP32 DPA off`) by **+9% to +15%** on `A1_8k1k c=4/c=8` with the lowest TPOT (`45.6-47.1 ms`), while keeping `~11.5 GB/die` free HBM (`82%` used vs Group A `96%` saturated).
- **Group C SDMA KVTransferError**: Intermittent `KVTransferError` observed under concurrent transfers on `npu[15-18]` (`A2 c=4/8` and `AgentX`); next phase should validate `ASCEND_MF_TRANSFER_PROTOCOL` (`sdma` vs `rdma`).
- **Under-saturated Concurrency**: `c=8` only used `15-20%` HBM bandwidth; next phase is high-concurrency sweep (`c=16/32/64/128`, unlocking `PD_MAX_TOTAL_TOKENS` to fill ~90% HBM) and **2P4D Large-EP64 (`TP64/DP4/EP64 + DPA on`)**.
