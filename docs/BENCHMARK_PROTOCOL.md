# Ascend 910C GLM-5.3 256-Die MoE Benchmark & Verification Protocol (`v1.0`)

> **适用范围**：Ascend 910C（Ascend A3 双 Die 封装，16 Die/节点）1–16 节点（16–256 Dies）PD 分离与 Non-PD 混部基准测试规范。
> **目标模型**：`GLM-5.3-w8a8`（750B / 78 总层 / 75 MoE 层 / 256 路由专家 / 原生 1 层 MTP）。

---

## 1. 标准负载矩阵与语料口径（禁止 `2K/1K` 作为主结论）

所有正式对比统一采用以下 4 类行业生产负载（早期 `A3_2k1k` 仅保留作离线极限吞吐归档）：

| 负载类型 | 输入 / 输出 | 测试模式 | 语料口径 | 核心指标 |
| :--- | :---: | :---: | :--- | :--- |
| **`8K/1K`** | `8,192 / 1,024` | 固定并发 (`c=64/128/256`) + **Poisson QPS 扫描** | `calibrated` 或 `realistic`（带 `--tokenizer-path` 精确截断，无分词器时默认 `1.53 tok/word`） | `TTFT/TPOT P50 & P99`、`8s/50ms` 稳态 Arrival Goodput & SLA 通过率 |
| **`16K/1K`** | `16,384 / 1,024` | 固定并发 (`c=64/128`) + **Poisson QPS 扫描** | 同上（**严禁跨对照组混用不同输入长度口径**） | 长上下文 Prefill 吞吐、`8s/50ms` SLA Goodput |
| **`4K/4K`** | `4,096 / 4,096` | 固定并发 (`c=64/128`) + **Poisson QPS 扫描** | 开启 MTP 时强制 `--corpus-mode realistic` 或 `--corpus-mode dir`（外部真实语料） | 长输出 Decode 吞吐、`TPOT P50/P99`、真实 `spec_accept_length` |
| **`AgentX 32K`** | 5-play / `409` 条 DAG（≤ `32,766`） | 依赖触发回放（`--agentx-max-workers 64`） | 保留父子公共前缀 DAG 结构（离线复现可用 `generate_synthetic_agentx.py`） | `409/409` Strict OK（0 空输出）、`TTFT P50`、`8s/50ms` & `2s/50ms` SLA 通过率 |

### Poisson QPS Goodput 与单变量对照铁律
- **稳态 SLA 资格门槛**：发包窗口必须满足 `dispatch_window_s >= 3 × E2E_P50`（脚本自动输出 `steady_state_qualified=True`）方可用于宣称稳态 SLA 容量；当受机时限制采用有限样本突发（`N = 24..64`，`drain_dominated=True` / `steady_state_qualified=False`）时，仅可作为初步容量参考，且**必须同时报告**：
  1. **稳态到达估算 Goodput**：`steady_goodput = effective_arrival_qps × sla_pass_rate`（以及 `sustained_sla_90pct`）；
  2. **原始全窗口 Goodput**：`raw_wall_goodput = sla_ok / wall_seconds`（含尾部排空，仅作保守下界参考）。
- **AgentX 32K 公平无截尾铁律**：跨拓扑对比 `AgentX 32K` 时，所有对照组必须统一超时上限（默认 `AGENTX_MAX_DURATION_S=7200`，禁用提前停止发包截断），跑完同一批全部 `409/409` 请求，并归档脱敏逐请求 `responses.jsonl`（供 `summarize_runs.py` 复核 `strict_ok_source == "raw_rows"`）。凡触发截尾（`censored=True` 或 `completed_requests < target_requests`）的运行均不得参与同负载倍数宣称。
- **拓扑单变量控制铁律**：论证纯 P/D 配比效应时，必须保持优化栈（`HiCache / MLA TP-Dedup / EPLB / MTP`）与精确输入长度（`--tokenizer-path`）在所有拓扑间完全一致（例如 `4P12D Clean` vs `8P8D Clean` vs `12P4D Clean`）；叠加全栈优化的运行须明确标注为全栈方案对比。

---

## 2. 集群约束、环境准备与 Fail-Fast 红线

### 2.1 硬件与配额硬红线
- **毒节点隔离**：所有 `sbatch` 必须声明 `#SBATCH --exclude=npu02`（`npu02` NPU 0 可用显存少 4 GB）；任何节点启动日志出现 `TP0 avail mem < 59.0 GB` 立即排除。
- **Slurm 配额**：单租户上限 `AssocGrpNodeLimit = 16`（16 机作业需等在途作业归零后提交）。
- **句柄与端口隔离**：
  - 所有启动脚本必须设置 `ulimit -n 65536`；
  - `DIST_INIT_ADDR` 与 `STORE_URL` 统一落在 `< 32768`（避开 Linux 临时端口段 `32768–60999`），`launch_16n_pd.sbatch` 支持最多 6 组 Decode（`DIST_PORT_BASES=(25000 26000 27000 29000 22000 23000)`）；
  - `HCCL_IF_BASE_PORT` 采用 20-Job 无冲突分区：Prefill `42000 + (job%20)*1000 + prefill_rank*40`（支持至 14P），Decode `42000 + (job%20)*1000 + 560 + (group_rank*4 + rank)*20`（支持至 `4×EP64` / `6×EP32`）。

### 2.2 补丁物化与上下文/显存红线
1. **启动前必须物化补丁**（禁止静默回退到未修上游版）：
   ```bash
   bash scripts/prepare_patches.sh --container sglang-ascend
   ```
   若开启 `DECODE_ENABLE_EPLB=1` 或 `PREFILL_HICACHE_MLA_TP_DEDUP=1` 但缺失对应 `.py` 文件，启动器将自动 fail-fast 报错退出。
2. **多 Prefill Store Override**：多机 Prefill（`P_COUNT >= 2`）要求 `scripts/gate/python_override/` 下存在集群对应的 store-create 跳过模块（若镜像已原生支持跳过重复创建，可显式设置 `ALLOW_NO_STORE_OVERRIDE=1`）。
3. **MTP 边界与 Prefill KV 预算**：开启 `SPEC_ALGO=EAGLE` 时强制 `PD_CONTEXT_LENGTH=33024`（补偿 `num_reserved_tokens=4` 防止 `32765/32766` 边界空输出）与 `PREFILL_MAX_TOTAL_TOKENS=34816`（`PREFILL_MEM_FRACTION=0.88`，防止长上下文 Prefill 饥饿）；无 MTP 组保持 `32768 / 40960 / 0.90`。
4. **编译缓存隔离**：跨容器/CANN 版本升级时通过 `NPU_COMPILE_CACHE_TAG=<tag>` 隔离 `/tmp/glm53-npu-cache-<tag>`，防止并发损坏算子缓存。

---

## 3. L1–L4 验真与 P3 算子归因规范

1. **L1（Strict OK）**：校验每条请求 `output_tokens_actual > 0` 且 `output_tokens_actual >= output_tokens_expected - 1`，过滤 HTTP 200 空输出或中途截断假成功；当 `strict_ok == 0` 时严禁回退至 `http_ok` 计算 SLA/延迟（所有 SLA/吞吐置 `0`、延迟置 `None`），当缺少逐请求日志时必须标记为 `unverified_missing_raw`（严禁以 `http_ok` 伪造 `strict_ok`）；
2. **L2（框架遥测）**：5s 采样确认 `KVTransferError == 0`、`SDMA OOM == 0`、`retracted_reqs == 0`（若 `>0` 标红），记录真实 `spec_accept_length`；
3. **L3（专家热点）**：Decode 侧导出 `75×256` 专家路由张量与 `Expert Balancedness`；
4. **L4（硬件遥测 & P3 `msprof`）**：5s 采集 `AICore% / AIVector% / HBM% / HBM_BW%`；离线 `msprof` 归因使用 `scripts/analysis/analyze_ep64_profiler.py`：
   - 步数归一严格按 `MoeLowLatencyDispatchV2 / 75`（仅在缺失 DeepEP 算子时回退 `SparseFlashAttention / 78`），且对 `communication_statistic_*.csv` 与 `op_statistic_*.csv` 中的同名 `OP Type` 自动去重；
   - 解释 `kernel-sum` 时需明确其**不等于**真实 Decode Step 关键路径墙钟耗时（受多流并行重叠与主机发射气泡影响），且聚合 `op_statistic.csv` 跨层 `Max/Mean` 属于逐层栅栏偏斜的 Jensen 下界；涉及 HBM 访存带宽因果归因时，需以 HBM PMU 访存计数、单步激活专家数与 `REDUNDANT=0` 纯重排对照作为硬件闭环依据。
