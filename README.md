# Ascend 910C · GLM-5.3 W8A8 百卡级 MoE PD 分离推理实战与基准测试

> 基于清华昇腾 **Ascend 910C (A3, 8 卡 × 2 Dies = 16 Dies/机)** 集群，最高扩展至 **16 物理节点 = 256 Dies**，围绕 **GLM-5.3 W8A8**（`GlmMoeDsaForCausalLM`，78 层 / 256 路由专家 / 原生 1 层 MTP）与 **AgentX 32K 真实多轮工作流**，完成从 4 机到 16 机的 PD 分离架构、同卡 EP 切分、MTP 边界、Prefix Cache 智能路由与 Non-PD 闭环的全栈真机压测（**11 组完整归档、77 个压测阶段、零外推、全部 Strict OK 验真**）。

---

## 核心战果一览（2026-12-23 实测）

| 核心维度 | 实测最优成绩 | 关键对比 / 工程结论 |
| :--- | :--- | :--- |
| **百卡峰值吞吐（256 Dies）** | **`3,387.1 tok/s`** (`A3_2k1k c=384`)<br>**`3,132.8 tok/s`** (`A3_2k1k c=256`, 100% Strict OK) | 16 机 `8P+2×EP64` 相比 8 机 `4P+1×EP64` 提升 **1.54×**，TPOT P50 由 `70.8ms` 压至 **`55.3ms`**；`A1_8k1k c=128` 相对 `2P4D(96D)` 线性扩展度达 **97.5%** |
| **AgentX 32K 生产路由** | **`4.75×` SLA Goodput**<br>(`0.012 → 0.057 req/s`, `8s/50ms`) | 开启 **Prefill Radix Cache + `cache_aware / power_of_two`** 实测命中 **`27.26%`** 输入 tokens，`TPOT P99` 降至 **`47.7ms`**，Prefill KV 传输均值 `1.18s → 0.08s` |
| **8 机同卡数架构选型** | **`4P + 1×EP64` 完胜**<br>(`2,037.5 tok/s`, `retracted=0`) | 同 128 Dies 下，`A3 c=256` 领先 `4P+2×EP32` (`1,663.2`, `retracted=4`) **+22.5%**，领先 `6P+1×EP32` (`1,044.2`, `retracted=8`) **+95.1%** |
| **910C MTP (NextN) 边界** | **`-41.8%` 单流 TPOT** (`45.5 → 26.5ms`)<br>**`1,133.2 tok/s`** (`MTP1 @ A3 c=64`) | BPE 1:1 非重复语料下 `MTP3` 真实 `avg_accept_len=3.76`（AgentX 短请求 `3.11`）；低/中并发正收益，但 **`c >= 128` 反转**（无 MTP 反超 **+83%**） |
| **PD 分离 vs Non-PD 混部** | **`4.65×` 吞吐 & `30.5×` 更低 P99 TPOT** | `AgentX 32K` 上 4 机 Non-PD 混部（`#14302`）被 Chunked Prefill 抢占致 `TPOT P99 = 1,466.0ms` (`23.0 tok/s`)，PD 分离（`#14303`）稳在 **`48.0ms`** (`107.0 tok/s`) |

> 完整 4 张汇总表与故障排查台账见 **[results/overnight_summary_20261223.md](results/overnight_summary_20261223.md)**，77 行逐阶段原始指标见 **[overnight_summary_20261223.csv](results/overnight_summary_20261223.csv)** / **[.json](results/overnight_summary_20261223.json)**。

---

## 1. 百卡级扩展性与帕累托前沿（4 机 → 8 机 → 16 机）

![百卡级扩展性与吞吐-延迟帕累托前沿](results/figures/fig1_scaling_pareto.png)

- **长输入 `A1_8k1k` (8K→1K)**：`2P4D (96D)` `486.3` → `4P4D (128D)` `839.5 (+72.6%)` → `8P8D (256D)` **`1,264.6 tok/s`**（`96D→256D` 线性度 **97.5%**），在 `c=256` 稳定跑出 **`1,654.5 tok/s`**（`256/256`, `TPOT P50 = 47.3ms`）。
- **短输入 `A3_2k1k` (2K→1K)**：`8P+2×EP64` 在 `c=128` 将 TPOT P50 从 `54.3ms` 拉回 50ms SLA 以内（`46.5ms`, `1,989.0 tok/s`），`c=256` 达 **`3,132.8 tok/s`**（**76.9%** 扩展效率），`c=384` 触及全网峰值 **`3,387.1 tok/s`**（`335/384` 暴露 KV 传输饱和拐点）。

---

## 2. 8 机同卡数（128 Dies）架构对决：`1×EP64` vs `2×EP32` vs `6P2D`

![8 机同卡数三架构对决](results/figures/fig2_8n_arch_comparison.png)

| 8 机同卡拓扑（128 Dies） | Job | `A1 c=16` TTFT P50 | `A1 c=128` 吞吐 / TTFT P50 | `A3 c=256` 吞吐 / TPOT P99 | Peak KV % | Max Retracted |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`4P + 1×EP64`** | `#14292` | `7.40s` | **`839.5 tok/s`** / **`60.60s`** | **`2,037.5 tok/s`** / **`74.0ms`** | `94.0%` | **`0`** |
| `4P + 2×EP32` | `#14296` | `6.89s` | `740.7 tok/s` / `65.60s` | `1,663.2 tok/s` / `91.9ms` | `100.0%` | `4` |
| `6P + 1×EP32` (`6P2D`) | `#14304` | **`6.93s`** (`c=8: 3.59s`) | `442.6 tok/s` / `125.14s` | `1,044.2 tok/s` / `106.1ms` | `100.0%` | `8` |

- **`1×EP64` 胜出原因**：每 Die 仅持 `4` 个路由专家，释放出统一的 4 机 `262,144` tokens/DP 共享大 KV 池，彻底消除了 `2×EP32` 跨组负载微小不均导致的局部 KV 满池驱逐（`retracted=4`）。
- **`6P2D` 实测证伪高并发适用性**：虽在低并发 `A1 c=8/16` 下压低 TTFT，但 Decode 缩水至 32 Dies 后在中高并发被 KV 容量严重反压，吞吐直接腰斩（`-47% ~ -49%`）。因此 **8 机黄金配比为 `4P+1×EP64`，16 机黄金配比为 `8P+2×EP64`**。

---

## 3. 国产 910C 上 MTP (EAGLE / NextN) 真实收益与拐点

![MTP 真实收益边界与高并发反转拐点](results/figures/fig3_mtp_boundary.png)

- **语料去伪存真**：替换原 `" hello" * N` 重复模板为基于 GLM-5.3 tokenizer 校准的 **1.000 tok/word 无重复词表语料**，测得真实接受长度：`MTP3`（`steps=3, draft=4`）为 **`3.55–3.91`**（日志 `3.76`，AgentX 短请求 `3.11`），`MTP1`（`steps=1, draft=2`）为 **`1.97–1.99`**。
- **分段选型策略**：
  - **低并发（`c=1..8`）**：优先 `MTP3`，单流 TPOT 降 **`41.8%`**（`45.5 → 26.5ms`），吞吐 `+60.6%`；
  - **中等并发（`A3 c=64`）**：`MTP1` 取得甜点 **`1,133.2 tok/s`**（`+23.6%` vs 无 MTP，`TPOT 42.8ms`）；
  - **高并发（`c >= 128`）或 32K 长对话**：**关闭 MTP**。一方面验证算力反超收益（无 MTP 吞吐反超 `+83%`），另一方面 Prefill 加载 NextN 权重（`+1.11 GB`）会压缩 KV 池至 `24576` tokens 而拒收 `32K` 输入。

---

## 4. AgentX 32K 真实多轮工作流：Radix + Cache-Aware 与 Non-PD 闭环

![AgentX 32K 生产路由与 Non-PD 对照闭环](results/figures/fig4_agentx_radix_and_nonpd.png)

- **生产路由（`H1 #14300` vs `H2 #14301`，同 16 机 `8P+2×EP64`）**：
  - 开启 Prefill Radix Cache + `--prefill-policy cache_aware --decode-policy power_of_two` 后，实测命中 **`27.26%`** 输入 tokens（`2,711,808 / 9,947,264`）；
  - 严格 `8s/50ms` SLA Goodput 提升 **`4.75×`**（`0.012 → 0.057 req/s`），`TPOT P99` 由 `55.0ms` 压至 **`47.7ms`**，Prefill KV 传输均值从 `1.18s` 骤降至 **`0.08s`**；
  - 同时透明暴露纯 `cache_aware` 无队列上限导致的 `TTFT P99` 倾斜（`14.97s → 46.78s`），指引下一步接入有界溢出策略（`cache_aware_ll`）。
- **Non-PD 混部闭环（`I #14302` vs `F #14303`）**：4 机 `Non-PD EP64` 在 `AgentX 32K` 上受 Chunked Prefill 抢占影响，NPU Graph 命中跌至 `95%`，`TPOT P99` 飙升至 **`1,466.0ms`**（`23.0 tok/s`），实证真实多轮 Agent 负载下 PD 分离的不可替代性。

---

## 5. L4 硬件画像与四层观测体系

![L4 Decode NPU 硬件画像](results/figures/fig5_l4_hardware_profile.png)

- **L1 端到端业务 (`scripts/bench/run_2p2d_suite.py`)**：Strict OK 截断审计（要求 `actual >= expected - 1`）、Mean/P50/P90/P99 TTFT & TPOT、分级 SLA Goodput（`A3 2s/50ms`、`A1/AgentX 8s/50ms`）。
- **L2 引擎与传输 (`metrics_timeseries.jsonl`)**：5s 轮询全量 `p*/decode*/nonpd*` `/metrics`，覆盖队列、KV 占比、Retraction、KV 传输均值 / 5s 窗口 P95 / 直方图 P95、NPU Graph 命中率与 MTP `accept_length`。
- **L3 MoE / EP 热点与均衡 (`scripts/telemetry/ep_balance_probe.py`)**：独立短窗口抓 78 层 × 256 专家分布与 rank 级 `max/mean` 偏斜度（夜间主吞吐窗口默认关闭以保零扰动，独立短窗口补采进行中）。
- **L4 硬件遥测 (`scripts/telemetry/npu_telemetry_collector.py`)**：5s `npu-smi` 采集 `HBM% / AICore% / AIVector% / HBM_BW%`（实测 `1×EP64` 高并发下 `AICore` 均值 `58–61.5%`、`HBM BW` 峰值 `25–27%`，保留了 EPLB / TBO 继续优化的清晰空间）。

---

## 6. 昇腾 910C 生产级工程排障手册（实战血泪总结）

1. **Decode 必开 ACLGraph**：Prefill 保持 `--disable-cuda-graph`，Decode 启用 `DECODE_ENABLE_GRAPH=1`（`--cuda-graph-bs-decode 16 32 64`）；Eager 模式下会退化至 `0.05–2.94 tok/s`。
2. **根治 DPA 下 SDMA `KVTransferError` (`ErrCode=207001`)**：Prefill 设 `--mem-fraction-static 0.95` + `65536` tokens 会把 `device_id=0` 压至 `6.06 GB`，多 Decode 节点懒建 SDMA 会话时触发 `halMemAlloc` OOM 导致会话永久失效。降至 **`0.90 / 40960`**（释放 `+2.52 GB`）后全夜 0 次 SDMA OOM。
3. **MTP Prefill 显存红线**：开启 MTP 后 Prefill 额外加载 `GlmMoeDsaForCausalLMNextN`（`+1.11 GB`），必须收紧至 **`0.86 / 24576`**（实测 `avail_mem=9.11 GB` 稳如磐石），并避开异常减容节点（`--exclude=npu02`）。
4. **多作业端口与 HCCL 20-Job 隔离**：全系 `.sbatch` 采用 `PORT_OFF=$((SLURM_JOB_ID % 1000))` 动态服务/路由/Prometheus 端口，`HCCL_IF_BASE_PORT` 采用 `42000 + (job % 20) * 1000 + offset`，彻底消除连续作业 `TIME_WAIT` 与 `EI0019` 端口碰撞。
5. **压测语料 BPE 1:1 校准**：严禁使用 `" hello" * N` 测 MTP（会造出 100% 假接受率），必须使用按模型 tokenizer 校准的 1:1 无重复语料并按 `play_id` 保留多轮父子前缀树。

---

## 7. 目录结构与快速复现

```text
├── OVERNIGHT_PLAN_20261223.md       # 夜间 4-Wave 无人值守实验方案与验真护栏
├── configs/                         # 声明式环境变量配置（Group A/B/C）
├── scripts/
│   ├── slurm/                       # 全系列 Slurm 编排（2P2D / 2P4D / 4P4D / 4P+2xEP32 / 6P2D / 16N / Non-PD）
│   ├── gate/                        # Enroot 容器启动与多 P / 多 D / Non-PD 角色封装
│   ├── bench/                       # BPE 1:1 校准压测套件（A1 / A3 / AgentX 32K）
│   ├── telemetry/                   # L3 EP 热点探针、L4 NPU 硬件遥测与算子 Trace
│   └── analysis/                    # summarize_runs.py（三层汇总）& plot_overnight_charts.py（论文级绘图）
├── workloads/manifest.json          # AgentX 32K 冻结 5-play 数据集 SHA256 指针
└── results/
    ├── overnight_summary_20261223.{md,csv,json}   # 终版报告与全量 77 行原始汇总
    ├── figures/                                   # 5 张自动化生成的高清核心图表
    └── 20261222_128c_aclgraph_abc/                # 早期 4 机 2P2D A/B/C 基线归档
```

### 一键重绘图表 & 离线汇总
```bash
# 重新生成三层 Markdown / CSV / JSON 汇总
python3 scripts/analysis/summarize_runs.py --runs-dir <NFS_RUNS_DIR> --out-md results/overnight_summary_20261223.md

# 一键重绘 README 全部 5 张高清图表
python3 scripts/analysis/plot_overnight_charts.py --json results/overnight_summary_20261223.json --out-dir results/figures
```

### 典型集群提交示例（`--exclude=npu02`）
```bash
# 16 机 256-Die 百卡满载 (8P + 2xEP64, Prefill Radix Cache + Cache-Aware)
GROUP_NAME="H2_16n_radix_cache_aware" PREFILL_ENABLE_RADIX_CACHE=1 \
P2_ROUTER_PREFILL_POLICY="cache_aware" P2_ROUTER_DECODE_POLICY="power_of_two" \
SKIP_ANCHORS_FLAG="--skip-anchors" SKIP_AGENTX_FLAG="" AGENTX_MAX_DURATION_S=1200 AGENTX_MAX_WORKERS=64 \
sbatch --exclude=npu02 --export=ALL scripts/slurm/launch_16n_pd.sbatch
```
