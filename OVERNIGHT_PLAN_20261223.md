# 910C GLM-5.3 百卡级推理项目 — 夜间自动化实验执行方案（v2 修订版）

> **适用日期**：2026-12-23（01:30 – 09:00 无人值守执行，共 7.5 小时）
> **工作区**：`d:\antigravity\910c-moe` / 集群目录 `/nfs2/ustc/experiments/glm53-2p2d-ep32-dpa-agentx-20261221`
> **模型与镜像**：`/nfs/models/GLM-5.3-w8a8`（`GlmMoeDsaForCausalLM`，78 层 / 256 路由专家 / `num_nextn_predict_layers=1`），容器 `q397-6181`
> **修订记录（v2）**：基于 2026-12-23 01:25 真机实测修正了集群硬约束（`AssocGrpNodeLimit=16` 与毒节点 `npu02`）、分级 SLA Goodput 口径、MTP Prefill 显存预算、Wave 并行排程（7.5h 可落地）、`2×EP32` 端口/KV 对齐以及 `H2` Radix Cache 聚焦真实多轮语料策略。

---

## 1. 项目主线与核心产出目标

本项目依托清华 910C 集群（`ustc` 单账号并发上限 **16 节点 = 256 Dies**），围绕 **GLM-5.3 W8A8 + AgentX 32K 真实工作流** 产出 4 块可复现、可对外发布/汇报的硬核成果：

1. **真实满载性能与分级 SLA Goodput 曲线**：突破早期 `c=8` 限制，扫出 `c=1 → 256/384` 完整吞吐/延迟帕累托曲线与单 Die / 单卡 Goodput。按输入长度分级定义物理可达的 SLA 口径（避免 8K 输入用 2s 门槛导致全表归零）：
   - **`A3_2k1k`（2K→1K，测 Decode 极限吞吐）**：`TTFT ≤ 2s & TPOT ≤ 50ms`（辅助档 `≤ 80ms`）；
   - **`A1_8k1k`（8K→1K，测长输入 Prefill 压力）**：`TTFT ≤ 8s & TPOT ≤ 50ms`（注：单机 Prefill 处理 8K 的物理下限约 4.0–5.8s）；
   - **`AgentX 32K`（真实多轮 Agent 工作流）**：看端到端 Goodput 与缓存命中前后 TTFT 降幅。
2. **国产 910C 上 MTP（EAGLE/NEXTN）真实收益边界**：在**合成负载 + AgentX 32K 真实代码/推理语料**上双轨对比 `无 MTP` vs `steps=1 (draft=2)` vs `steps=3 (draft=4)`，量化低/中/高并发下的 TPOT 降幅、吞吐拐点与真实 `avg_accept_length`（剔除合成重复模板带来的假高接受率）。
3. **大副本 vs 多副本 & 百卡级扩展性**：实测 8 台同卡数下 **`1×EP64` vs `2×EP32`** 的吞吐/延迟/L3 专家偏斜/L4 硬件利用率差异，以及 **4 台（64D）→ 8 台（128D）→ 16 台（256D）** 的线性扩展效率；验证 **Prefill Radix Cache + Cache-Aware 路由** 在 AgentX 多轮场景下的加速收益。
4. **PD 分离 vs Non-PD 闭环 + L1–L4 全栈归因**：补齐同卡数（4 台）Non-PD 混部对照，结合 L2/L3/L4 指标定位瓶颈（算力 / HBM 带宽 / All2All / KV 传输 / 专家偏斜）。

---

## 2. 集群资源约束（实测硬红线）

- **节点实况**：集群共 23 节点（`npu01`~`npu23`）：
  - `npu01`：`drain` 不可用；
  - **`npu02`：异常毒节点**（NPU 0 启动即少 `4.00 GB` 可用显存，`56.75 GB` vs 正常 `60.74 GB`，已导致 Job `14293` OOM）——**所有 `sbatch` 必须统一加 `--exclude=npu02`**；
  - `npu[03-23]`：共 21 台干净可用节点。
- **Slurm 配额上限**：`ustc` 账号存在 **`AssocGrpNodeLimit = 16`** 硬限额（同时运行的所有作业总节点数 ≤ 16）：
  - 8 台作业最多**两两并行**（`8 + 8 = 16`）；
  - 16 台大集群作业必须等前面所有作业**完全退出（占用 = 0）**后才能启动，并优先申请物理连续节点。
- **MTP Prefill 显存红线**：开启 MTP 后 Prefill 会额外加载 `GlmMoeDsaForCausalLMNextN`（`+1.11 GB`），必须使用 `PREFILL_MEM_FRACTION=0.86`、`PREFILL_MAX_TOTAL_TOKENS=24576`（留出 `~9.1 GB` 余量给 `npu_lightning_indexer` 与 SDMA，无 MTP 组保持 `0.90 / 40960`）。
- **严禁干扰非 `ustc` 用户作业**，所有任务统一走 Slurm `--partition=npu` 正常提交排队。

---

## 3. 夜间 4-Wave 高密度并行排程（01:30 – 09:00，7.5 小时可落地）

> **统一压测矩阵原则**：为在 7.5 小时内跑完所有核心对比且不因 4K 长输出拖垮进度，全线砍掉耗时极长的 `A2_2560_4k` 全并发扫参，统一使用 **`A1_8k1k` + `A3_2k1k` + 限时 20 分钟 `AgentX 32K`**（仅在需要验证真实语料/路由的实验组开启 AgentX）。

### Wave 1（进行中，01:07 – ~02:20，8 + 8 = 16 台并行）
- **左路 8 台 — Job `14292`（`F_4p4d_ep64_dpa_on_hc256`，`npu[16-23]`，无 MTP）**：
  - `4P + 1×EP64 (TP64/DP4/EP64 + DPA)`，扫 `A1_8k1k c=1/8/16/32/64/128` + `A3_2k1k c=64/128/192/256`。
- **右路 8 台 — Job `14294`（`G_4p4d_ep64_dpa_on_mtp3_hc256`，`npu[03-10]`，`--exclude=npu02`，MTP `steps=3, topk=1, draft=4`）**：
  - 同拓扑同矩阵，已应用 `PREFILL_MEM_FRACTION=0.86 / PREFILL_MAX_TOTAL_TOKENS=24576` 修复。
- **Wave 1 产出**：4P4D 无 MTP vs MTP `steps=3` 完整 `c=1..256` 吞吐/TPOT 帕累托曲线，以及 L2 指标判断 4P4D 的真实 P/D 瓶颈。

---

### Wave 2（~02:20 – ~04:00，8 + 8 = 16 台并行）
> 等 Wave 1 两个作业释出节点后，立即并行拉起两组最具决定性的 8 台实验：

- **左路 8 台 — `G_4p4d_2x_ep32_dpa_on`（核心架构对照：`1×EP64` vs `2×EP32`）**：
  - **依托脚本**：[launch_4p4d_2x_ep32.sbatch](scripts/slurm/launch_4p4d_2x_ep32.sbatch)（`--exclude=npu02`）
  - **拓扑**：4 台独立 `TP16/EP16` Prefill + **2 组独立 2 机 `TP32/DP2/EP32 (DPA on)` Decode**（每组跨 2 机、组间零通信，共享 `STORE_URL`，隔离 `DIST_INIT_ADDR` 与 `HCCL_IF_BASE_PORT`，Router 注册 `4P + 2D`）。
  - **对齐基线配置**：先与 `14292`（无 MTP）严格单变量对齐；每组 `EP32`（`DP=2`）设 `DECODE_MAX_TOTAL_TOKENS=131072`（每 DP 131K，4 DP 合计 524K）、`DECODE_MAX_RUNNING_REQUESTS=128`（每 DP 64，两组 4 DP 合计 256，与 `1×EP64` 严格对齐）、`DECODE_GRAPH_MAX_BS=64`、`DECODE_GRAPH_BS_LIST=16,32,64`（若显存紧张自动回退 `16,32`）。
  - **压测**：与 `14292` 完全一致的 `A1_8k1k c=1..128` + `A3_2k1k c=64..256`（同步采 L4 硬件遥测）。
- **右路 8 台 — `F_4p4d_ep64_mtp1_agentx`（MTP `steps=1` 扫参 + AgentX 真实语料验证）**：
  - **依托脚本**：[launch_4p4d_ep64.sbatch](scripts/slurm/launch_4p4d_ep64.sbatch)（`--exclude=npu02`）
  - **配置**：`SPEC_ALGO=EAGLE`, `SPEC_NUM_STEPS=1`, `SPEC_EAGLE_TOPK=1`, `SPEC_NUM_DRAFT_TOKENS=2`，`SKIP_AGENTX_FLAG=""`，`--agentx-max-duration-s 1200 --agentx-max-workers 32`。
  - **压测**：精简锚点 `A1_8k1k c=1/8/32/64/128` + `A3_2k1k c=64/128/256` + **20 分钟 `AgentX 32K` 真实回放**（提取真实语料 `avg_accept_length`）。
- **Wave 2 决策输出**：
  1. 定死黄金 Decode 单元 `BEST_D_UNIT`（`2 机 EP32` 还是 `4 机 EP64`）；
  2. 结合 Wave 1 & Wave 2 真实语料表现定死 `BEST_MTP`（`无 MTP` / `steps=1` / `steps=3`）。

---

### Wave 3（~04:00 – ~07:00，整占 16 台 = 256 Dies）
> **前置条件**：Wave 2 两个作业全部结束（`ustc` 占用 = 0），使用 `--exclude=npu02` 整占 16 台物理尽量连续节点。

- **拓扑选择**（按 Wave 1/2 的 P/D 瓶颈与 `BEST_D_UNIT` 自动择一）：
  - 若 `4P4D` 偏 Prefill 瓶颈或均衡（大概率）：选 **`8P + 8D`**（8 独立 P + `4×EP32` 或 `2×EP64`）；
  - 若 `4P4D` 偏 Decode 瓶颈：选 **`6P + 10D`**（`5×EP32`）或 **`4P + 12D`**（`6×EP32` 或 `3×EP64`）。
- **两组严格单变量对比**（统一使用 `BEST_D_UNIT` + `BEST_MTP`）：
  1. **`H1_16n_rr`（纯轮询基线 + 百卡扩展性压测）**：
     - 路由：`--policy round_robin` + `--disable-radix-cache`；
     - 压测：高并发锚点 **`A1_8k1k c=64/128/256`**、**`A3_2k1k c=128/256/384`**（扫出 4→8→16 台线性扩展效率！）+ **20 分钟 `AgentX 32K`（`max_workers=64`）**。
  2. **`H2_16n_radix_cache_aware`（Agent 生产路由专项对照）**：
     - 路由：开启 **Prefill Radix Cache**（`PREFILL_ENABLE_RADIX_CACHE=1`，去掉 Prefill 侧 `--disable-radix-cache`，Decode 侧保持 `--disable-radix-cache` 确保 910C+DPA 稳定）+ Router 开启 **`cache_aware`**（若当前 `sglang_router` 支持分角色参数，设为 `--prefill-policy cache_aware --decode-policy power_of_two`；否则 `--policy cache_aware`）；
     - 压测：**仅跑 20 分钟 `AgentX 32K`（`max_workers=64`，加 `--skip-anchors`）**——不浪费 1 小时重跑无公共前缀的随机合成请求，直击多轮 Agent 前缀复用的 TTFT 与吞吐收益！
- **工程注意**：Router 可绑定至专用轻载节点或末位 P 节点，确认 16 台节点 `/tmp/glm53-ep32-cache-ustc` 均可写复用。

---

### Wave 4（~07:00 – ~08:30，4 台 + 自动汇总）
- **`I_nonpd_4n_ep64`（4 台 Non-PD 混部闭环对照，对标 `Group C 2P2D`）**：
  - 4 台统一 `TP64/DP4/EP64 + DPA on` 混部（不开 PD 分离），跑 `A1_8k1k c=1/8/16/32/64` + `A3_2k1k c=64/128` + 15 分钟 `AgentX 32K`；
  - 补齐同卡数（64 Dies）下 **Non-PD vs PD 分离** 的 P99 TPOT、TTFT 抖动与 Goodput 闭环。
- **08:30 – 09:00 自动验真与报告生成**：运行 `scripts/analysis/summarize_runs.py` 汇总全部运行目录，产出最终交付文档。

---

## 4. 无人值守执行护栏（Agent 必须严格遵守）

### 4.1 每组跑完必做 5 项自动验真（防止假数据）
1. **输出完整性（Strict OK）**：核对 `requests_raw.jsonl`，确认 `output_tokens_actual >= output_tokens_expected - 1`（过滤 HTTP 200 但 decode 中途截断的假成功）。
2. **显存与驱逐**：核对 L2 指标 `retracted_reqs == 0`（若 `> 0`，标红并记录触发并发度）。
3. **KV 传输与零错误**：核对日志 `KVTransferError == 0`、`SDMA_OOM == 0`，记录 `prefill_transfer_kv_cache` 均值与 P95 延迟。
4. **MTP 真实接受率**：凡开启 MTP 的组，必须分别提取 **合成锚点** 与 **AgentX 32K 真实语料** 的 `avg_accept_length`。
5. **硬件利用率**：汇总 L4 遥测的 `Aicore%`、`Aivector%`、`HBM%`、`HBM_BW%` 均值与峰值。

### 4.2 失败止损与自动降级规则（严禁死磕浪费卡时）
- **冷启动/抓图超时**：单次作业超过 **35 分钟** 未进入 `READY` 状态，立即收集失败日志并 `scancel`。
- **脏节点兜底**：任何节点若在启动日志中出现 `TP0 avail mem < 59.0 GB`，立即记录节点名并在后续所有 `sbatch` 中加入 `--exclude`。
- **MTP 失败降级**：若 `steps=3` 出现 OOM 或异常退出，自动降级验证 `steps=1`；若仍失败则置 `BEST_MTP=""` 继续推进 Wave 2/3，保证百卡主线不断流。
- **Router / Radix 降级**：先通过 `sglang_router.launch_router --help` 核验分角色参数；若 `H2` 开启 Prefill Radix Cache 出现异常，记录日志后仅测 `cache_aware` 路由或回退保留 `H1` 完整百卡数据。
- **高并发 OOM 保护**：某高并发点（如 `c=256/384`）触发 OOM 或大量超时时，保留前面已成功的低并发数据，标记该点为 `OOM/Saturation` 并自动进入下一阶段。

---

## 5. 明早交付物要求（09:00 前生成）

Agent 须在所有阶段结束（或到达 08:45 汇总时间点）后，自动生成 **`results/overnight_summary_20261223.md`**（含 CSV/JSON 原始汇总），包含以下 4 张核心表与简要结论：

1. **AWS 三层总览对比表**：各组（`C 2P2D` / `E 2P4D` / `F 4P4D` / `F+MTP3` / `F+MTP1` / `G 4P4D 2×EP32` / `H1 16机 RR` / `H2 16机 Radix+Cache-Aware` / `I 4机 Non-PD`）在 `A1_8k1k`、`A3_2k1k`、`AgentX 32K` 下的 **Strict OK、TTFT (P50/P99)、TPOT (P50/P99)、Output tok/s、单 Die 吞吐 (tok/s/Die)、分级 SLA Goodput**。
2. **MTP 收益对照表**：`无 MTP` vs `steps=1` vs `steps=3` 在各并发度及 AgentX 真实语料下的 TPOT 降幅、吞吐拐点与 `avg_accept_length`。
3. **架构与百卡扩展性结论表**：
   - 8 台同卡数：`1×EP64` vs `2×EP32` 胜负及 L2/L3/L4 归因；
   - 4 台（64D）→ 8 台（128D）→ 16 台（256D）线性扩展效率（%）；
   - `round_robin` vs `Prefill Radix Cache + Cache-Aware` 在 `AgentX 32K` 上的 TTFT 与吞吐收益；
   - 同卡数 `Non-PD` vs `PD 分离` 尾延迟与 Goodput 闭环。
4. **异常与待办记录**：列出夜间跳过的实验、脏节点/报错日志路径及下一步深度优化项（如 EPLB / TBO / Decode Radix Cache）。
