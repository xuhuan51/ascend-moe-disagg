# GLM-5.3 W8A8 Ascend 910C — 2P2D & Decode Large-EP Optimization

本仓库用于管理清华昇腾 910C（Ascend A3）集群上 **GLM-5.3 W8A8** 的 **2P2D 分离部署与 Decode 大 EP（EP16 vs EP32 / DPA off vs DPA on）** 实验代码、声明式配置、4 层监控脚本与轻量汇总结果。

## 1. 实验对比矩阵（每组固定 4 物理节点 = 32 NPUs / 64 Dies）

| 组别 | 配置文件 | Prefill 拓扑 | Decode 拓扑 | 显存特征（实测） | 核心目标 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Group A** (`A_2x_ep16`) | `configs/group_A_2x_ep16.env` | 2× 单机 `TP16/EP16` | 2× 独立单机 `TP16/EP16` (DPA off) | 权重 47.97 GB/die，KV 剩 **12.85 GB/die** | 小 EP 多副本基线 |
| **Group B** (`B_ep32_dpa_off`) | `configs/group_B_ep32_dpa_off.env` | 2× 单机 `TP16/EP16` | 1× 跨机 `TP32/DP1/EP32` (DPA off) | 权重 26.27 GB/die，KV 剩 **34.79 GB/die** | 大 EP 跨机基线 |
| **Group C** (`C_ep32_dpa_on`) | `configs/group_C_ep32_dpa_on.env` | 2× 单机 `TP16/EP16` | 1× 跨机 `TP32/DP2/EP32` (DPA on) | 权重 26.79 GB/die，KV 剩 **34.26 GB/die** | 大 EP + DPA 收益对比 |
| **Group D** (按需) | 证据驱动 | 同 C | 同 C + 单变量补丁（如 EPLB/通信） | 同 C | 基于 L3/L4 瓶颈证据优化 |

## 2. 四层监控与分析闭环

- **L1 端到端业务 (`scripts/bench/run_2p2d_suite.py`)**：流式 TTFT / TPOT / E2E (P50/P95/P99)、ITL、Output tok/s、Goodput (`TTFT ≤ 2s & TPOT ≤ 100ms`)。
- **L2 引擎与 PD 传输 (`metrics_timeseries.jsonl`)**：每 5s 轮询全部 P/D `/metrics`（`prefill_forward`、`prefill_transfer_kv_cache`、`decode_transferred`、`decode_waiting`、`decode_forward`、`token_usage`、`num_running_reqs`、Retraction 计数与 `npu graph` 命中率）。
- **L3 MoE / EP 均衡度 (`scripts/telemetry/ep_balance_probe.py`)**：主吞吐测完后的独立短窗口，调用 SGLang 原生 `/start_expert_distribution_record` + `/dump_expert_distribution_record`（或 `--expert-distribution-recorder-mode stat`）输出逐层专家分布与 rank 级 `max/mean` 偏斜度。
- **L4 硬件遥测与算子 Trace (`scripts/telemetry/npu_telemetry_collector.py`, `trace_probe.py`)**：5s `npu-smi` 硬件时序（`Aicore%` / `Aivector%` / `HBM%` / `HBM_BW%`）+ 5~10 Decode step 独立 Profile 窗口。

## 3. 目录结构

```text
├── configs/                 # 声明式环境变量配置（common + group A/B/C）
├── scripts/
│   ├── slurm/               # Slurm 4 节点编排脚本（已集成 ACLGraph 与硬件遥测）
│   ├── gate/                # 容器启动与 SGLang P/D 角色脚本（持久化缓存 + ACLGraph）
│   ├── bench/               # 压测驱动（Smoke / A1 8K-1K / A2 2.5K-4K / AgentX 32K）
│   ├── telemetry/           # L3 EP 均衡度、L4 硬件遥测与算子 Trace 独立探针
│   └── analysis/            # 离线汇总脚本（生成 Markdown 对比表）
├── workloads/manifest.json  # AgentX 32K 5-play 数据集 SHA256 与 NFS 路径指针
└── results/                 # 轻量实验汇总结果（大日志与权重保留在 NFS）
```

## 4. 关键工程排障记录（昇腾 910C）

1. **Decode 必须开启 NPU Graph（ACLGraph）**：Prefill 保持 `--disable-cuda-graph`，Decode 侧设置 `DECODE_ENABLE_GRAPH=1`（`--disable-prefill-cuda-graph --cuda-graph-max-bs-decode 16`）；Eager 模式下会因逐层下发和动态 shape 退化至 `0.05–0.08 tok/s`（DPA off）或最高 `2.94 tok/s`（DPA on）。
2. **持久化编译缓存与并发编译**：使用节点本地 `/tmp/glm53-ep32-cache-ustc`（带 `exist_ok=True`），设置 `TE_PARALLEL_COMPILER=8`、`MAX_COMPILE_CORE_NUMBER=8`、`--watchdog-timeout 2400`，避免每作业从零单核冷编译触发 watchdog 强杀。
3. **跨机 KV 传输**：MemFabric SDMA 实测平均仅 `0.8–0.9s`，非系统瓶颈。
