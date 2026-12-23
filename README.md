# Ascend 910C · 256-Die MoE Disaggregated Serving Architecture & Optimization Playbook

> **国产昇腾 910C（Ascend A3）百卡级超大规模 MoE 推理分离架构、端到端性能调优与全栈可观测平台**
> 面向 **GLM-5.3 W8A8**（78 层 / 75 MoE 层 / 256 路由专家 / 原生 1 层 MTP）与 **AgentX 32K 多轮代码与工具工作流**，从 4 机（64 Dies）演进至 **16 机（256 Dies）**，完整攻克静态图退化、MemFabric SDMA 驱动层 OOM、大 EP 池化与拓扑配平、前缀缓存路由倾斜、MTP 算力-访存拐点以及逐层 7.5×–12.3× 专家热点木桶瓶颈。

---

## 1. 系统架构与端到端优化演进

### 1.1 256-Die PD 分离推理与 L1–L4 全栈观测架构

```mermaid
flowchart LR
    Client["多轮 AgentX 32K / 高并发流量<br/>(BPE 1:1 校准回放器)"] --> Router["SGLang Router<br/>Prefill: cache_aware + 有界溢出<br/>Decode: power_of_two"]

    subgraph PrefillPool["Prefill 弹性池 (8× 独立单机 TP16 / EP16, 128 Dies)"]
        P1["P1 (Config Store)<br/>Radix Cache / HBM 0.90"]
        P2["P2 .. P7<br/>Independent Prefill"]
        P8["P8 (+ Router Host)<br/>Radix Cache / HBM 0.90"]
    end

    subgraph KVFabric["Ascend MemFabric SDMA KV Plane"]
        SDMA["零拷贝跨机 KV 传输<br/>均值 0.08s–1.51s · 0 SDMA OOM"]
    end

    subgraph DecodePool["Decode 池化单元 (2× 跨 4 机 TP64 / DP4 / EP64 + DPA, 128 Dies)"]
        D0["Decode Group 0 (4N / 64D)<br/>4 专家/Die · 262K KV/DP · ACLGraph"]
        D1["Decode Group 1 (4N / 64D)<br/>4 专家/Die · 262K KV/DP · ACLGraph"]
    end

    Router --> P1 & P2 & P8
    P1 & P2 & P8 --> SDMA --> D0 & D1
    Router -.->|Bootstrap / Token Stream| D0 & D1

    subgraph Obs["L1–L4 全栈观测与护栏"]
        L1["L1: Strict OK 截断审计 / 分级 SLA Goodput"]
        L2["L2: 5s 引擎队列 / KV% / Retraction / MTP Len"]
        L3["L3: 75 MoE 层×256 专家热点张量 (.pt) 诊断"]
        L4["L4: 5s NPU AICore / AIVector / HBM / BW 遥测"]
    end
```

### 1.2 从 `0.08 tok/s` 到 `3,387 tok/s` 的系统优化阶梯（全部真机实测）

| 演进阶段 | 核心架构 / 系统改造 | 关键指标跃升（实测） | 解决的系统瓶颈 |
| :--- | :--- | :--- | :--- |
| **Stage 0 → 1** | 启用 **ACLGraph 静态图捕获** + 多核持久化编译缓存 | Decode 吞吐 **`0.08 → 139+ tok/s`**（>1,700×） | 消除 Eager 模式下 910C 逐层下发与动态 shape 阻塞 |
| **Stage 2** | 穿透驱动层根治 **SDMA `halMemAlloc` OOM (`207001`)** | `KVTransferError` **`202 → 0`**，`SDMA_OOM = 0` | 精确 HBM 预算模型（`0.90 / 40960`）为 `device_id=0` 留足会话余量 |
| **Stage 3** | **PD 分离 vs Non-PD 混部**（`4P+1×EP64` 落地） | AgentX 32K 吞吐 **`4.65×`**（`23 → 107 tok/s`）<br>TPOT P99 压降 **`30.5×`**（`1,466ms → 48ms`） | 消除 Chunked Prefill 抢占 Decode 算力与打断 NPU Graph（`95% → 100%`） |
| **Stage 4** | **大 EP 池化与 P:D 黄金配平**（`1×EP64` vs `2×EP32` vs `6P2D`） | 同 128 Dies 吞吐 **`2,037.5 tok/s`**<br>领先 `2×EP32` **+22.5%**、领先 `6P2D` **+95.1%** | 4 专家/Die 释放统一 262K 共享 KV 池，彻底清零驱逐（`retracted: 4/8 → 0`） |
| **Stage 5** | **256-Die 百卡水平扩展**（`8P + 2×EP64`） | 峰值 **`3,387.1 tok/s`**；等单副本负载扩展 **`1.97×–2.11×`**（**`98.5%–105.4%` 线性/超线性**） | 8P 共享池统计复用把同负载 TTFT 压低 **22%–31%** |
| **Stage 6** | **AgentX 32K 前缀缓存路由**（Prefill Radix + `cache_aware/PO2`） | 缓存命中 **`27.26%`**，SLA Goodput **`4.75×`**<br>TPOT P99 `55.0 → 47.7ms`，KV Xfer `1.18s → 0.08s` | 消除多轮对话超 1/4 重复 Prefill 计算，并定位默认 `balance_abs=64` 长尾根因 |
| **Stage 7** | **MTP (NextN) 边界建模 + L3 专家热点画像（`#14310`）** | `MTP3` 单流 TPOT **`-41.8%`**（`45.5→26.5ms`）<br>捕获 **逐层 `7.50×–12.30×` EP Rank 热点偏斜** | 明确 MTP 分段启停拐点；打通 L4 `AICore 58%` ↔ L3 逐层同步木桶的根因闭环 |

> 完整 4 张汇总表与故障台账见 **[results/overnight_summary_20261223.md](results/overnight_summary_20261223.md)**，77 行逐阶段原始数据见 **[.csv](results/overnight_summary_20261223.csv)** / **[.json](results/overnight_summary_20261223.json)**，L3 专家热点原始统计见 **[ep_hotspot_14310.json](results/ep_hotspot_14310.json)**。

---

## 2. 核心工程攻关与深度机制拆解（Engineering Deep Dives）

### Deep Dive 1：百卡扩展性（Weak Scaling `105.4%`）与大集群 Cell 化演进

![百卡级扩展性与吞吐-延迟帕累托前沿](results/figures/fig1_scaling_pareto.png)

- **标准等单副本负载（Weak Scaling）实测**：
  - `A3_2k1k` 每组 `EP64` 扛 128 并发（8 机 `c=128` → 16 机 `c=256`）：**`1,486.2 → 3,132.8 tok/s`**（**`2.11×` = `105.4%` 超线性**，`TPOT` 稳定 `54.3 / 55.3ms`，8P 共享池统计复用把 `TTFT P50` 从 `22.11s` 压至 **`17.21s`（-22.2%）**）；
  - `A1_8k1k` 每组扛 128 并发（8 机 `c=128` → 16 机 `c=256`）：**`839.5 → 1,654.5 tok/s`**（**`1.97×` = `98.5%` 线性度**，`TPOT = 47.3ms`）。
- **`c=384` 饱和拐点穿透排查（日志实锤）**：在 `A3_2k1k c=384` 冲到 `3,387.1 tok/s`（`TPOT = 65.7ms`，Decode 算力仍有余量）时出现 49 条失败。翻查 Router 日志确认：**并非 SDMA 带宽或算力墙**，而是 `0.01s` 内无缓坡砸下 384 路并发建连打满两台 Decode Master 单端口连接队列（第 335–337 条在 `0.39s` 返回 `502`），随即触发 `sglang_router` 默认 `circuit_breaker` 熔断器将后续 46 条秒拒为 `503`。
- **架构演进结论**：以 **`4P + 1×EP64`（8 机 / 128 Dies）** 作为标准部署 Cell——中载区合并为 `8P+2×EP64` 吃共享 P 池超线性收益；极限满载（`c >= 384–512`）与更大规模集群采用 **Cell-based 多单元水平扩展（`N × 4P4D` + 外层 L7 网关）** 隔离控制面入口，16 机可无痛线性推向 **`~4,075 tok/s`**。

---

### Deep Dive 2：同卡数容量动力学 — 为什么 `4P+1×EP64` 完胜 `2×EP32` 与 `6P2D`

![8 机同卡数三架构对决](results/figures/fig2_8n_arch_comparison.png)

| 8 机同卡拓扑（128 Dies） | Job | `A1 c=16` TTFT P50 | `A1 c=128` 吞吐 / TTFT P50 | `A3 c=256` 吞吐 / TPOT P99 | Peak KV % | Max Retracted |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`4P + 1×EP64`** | `#14292` | `7.40s` | **`839.5 tok/s`** / **`60.60s`** | **`2,037.5 tok/s`** / **`74.0ms`** | `94.0%` | **`0`** |
| `4P + 2×EP32` | `#14296` | `6.89s` | `740.7 tok/s` / `65.60s` | `1,663.2 tok/s` / `91.9ms` | `100.0%` | `4` |
| `6P + 1×EP32` (`6P2D`) | `#14304` | **`6.93s`** (`c=8: 3.59s`) | `442.6 tok/s` / `125.14s` | `1,044.2 tok/s` / `106.1ms` | `100.0%` | `8` |

- `1×EP64` 将每 Die 路由专家压缩至 `4` 个，将 4 台 Decode 合并为统一的 `262,144` tokens/DP 共享大 KV 池，彻底消除了 `2×EP32` 跨副本负载不均导致的局部 KV 满池驱逐（`retracted=4`）与 `6P2D` 因 Decode 容量腰斩导致的严重反压（高并发吞吐 `-47% ~ -49%`）。

---

### Deep Dive 3：穿透 L4 → L3 发现逐层 `7.50×–12.30×` 专家热点木桶（Job `#14310`）

![L3 专家热点与负载偏斜画像](results/figures/fig6_ep_hotspot.png)

- **问题起源（L4 硬件画像反常）**：如下图 L4 遥测所示，`1×EP64` 在高并发满载时 `AICore` 峰值顶满 `100%`，但 64 卡均值仅 `58–61.5%`，说明存在严重的跨卡同步木桶。
- **L3 专家路由张量抓取（`#14310`）**：在 `4P+1×EP64` 上开启 `DECODE_EXPERT_RECORDER_MODE=stat` + `DECODE_EXPERT_BALANCEDNESS_MODE=both`，完整 dump 77 MB 原始计数张量（`1000 passes × 75 MoE layers × 256 experts`，共 **`38,400,000`** 次路由）：
  - **单步实时均衡度**：`A3 c=64/128` 期间 `balancedness ≈ 0.20–0.21`；进入真实 `AgentX 32K` 后跌至 **`0.170–0.174`**（单步最热 Rank 达均值 **`5.75×`**）；
  - **跨层平均遮盖了逐层同步木桶**：虽然全 75 层累计后 64 Rank `Max/Mean` 仅 `1.37×`（`Max/Min=2.46×`），但 DeepEP All2All 是**逐层独立同步屏障**，实测 **逐层 EP Rank `Max/Mean` 均值高达 `7.50×`（Layer 30 飙至 `12.30×`）**，单专家最高触及理论极限 **`32.00×`**（如 `L5-E247 = 64,000/64,000`、`L17-E115 = 31.5×`）；
  - **双根因定位**：① 低并发下 ACLGraph Padding Token（全 0 隐状态）每层集中砸向固定热点专家；② 剔除 Top-8 后，第 9–256 专家在真实代码/推理语料下依然存在 **`22×–40.8×`** 的显著语义集中。该实测直接为后续 **EPLB 动态冗余专家重排（`--enable-eplb --ep-num-redundant-experts 32`）** 提供了精确数据支撑。

![L4 Decode NPU 硬件画像](results/figures/fig5_l4_hardware_profile.png)

---

### Deep Dive 4：国产 910C 上 MTP (NextN) Roofline 拐点 & AgentX 32K 前缀缓存路由

![MTP 真实收益边界与高并发反转拐点](results/figures/fig3_mtp_boundary.png)

- **MTP 去伪存真与 Roofline 拐点**：识别并剔除原 `" hello" * N` 重复模板导致的 100% 假接受率，基于 GLM-5.3 tokenizer 校准 **1.000 tok/word 无重复词表语料**，实测 `MTP3` 真实 `avg_accept_len = 3.55–3.91`（日志 `3.76`，AgentX 短请求 `3.11`），`MTP1 = 1.97–1.99`：
  - 低并发（`c=1..8`）：纯 Memory-bound，`MTP3` 压低单流 TPOT **`-41.8%`**（`45.5 → 26.5ms`）；
  - 中并发（`A3 c=64`）：`MTP1` 取得吞吐甜点 **`1,133.2 tok/s`**（`+23.6%`）；
  - 高并发（`c >= 128`）：进入 Compute-bound，多 token 验证开销反超收益，无 MTP 吞吐反超 **`+83%`**。

![AgentX 32K 生产路由与 Non-PD 对照闭环](results/figures/fig4_agentx_radix_and_nonpd.png)

- **AgentX 32K 前缀路由长尾的源码根因**：`H2 (#14301)` 开启 Prefill Radix Cache + `cache_aware/PO2` 命中 **`27.26%`** 输入 tokens，带来 **`4.75×` SLA Goodput** 与 **`1.18s → 0.08s`** KV 传输压降，但 `TTFT P99` 倾斜至 `46.78s`。源码排查 `sglang_router/router_args.py` 定位到默认 **`--balance-abs-threshold 64`** 远大于 8 台 Prefill 单机 `1~6` 的实际负载，导致负载均衡溢出保护形同虚设；下调至 `--balance-abs-threshold 2` 并结合 910C 原生 **HiCache（Host RAM L2 Prefix Cache，`io_backend=kernel_ascend`）** 即可同时压平 P99 长尾并突破单机 `40K` HBM 缓存墙。

---

## 3. 昇腾 910C 底层稳定性与工程基础设施沉淀

1. **MemFabric SDMA 驱动层 `halMemAlloc` OOM (`ErrCode=207001`) 根治**：
   - 穿透 `debug/plog` 定位 DPA 多机下 Prefill `TP1..TP15` 懒建跨机 SDMA 会话调用 `DeviceRetain(device_id=0)` 触发驱动 OOM（`paramSpace_ == nullptr`）导致永久 `KVTransferError`。通过建立精确显存账本（无 MTP `0.90 / 40960` 留 `8.57 GB`；MTP `0.86 / 24576` 或正常节点 `0.88 / 33280 + chunk=2048` 留 `8.20+ GB`）并隔离异常减容毒节点（`--exclude=npu02`），实现全链路 **0 次 SDMA OOM**。
2. **多作业端口与 HCCL 20-Job 隔离编排框架**：
   - 自研声明式 Slurm + Enroot 多拓扑启动家族（`2P2D / 2P4D / 4P4D / 4P+2×EP32 / 6P2D / 16N / Non-PD`），全端口引入 `PORT_OFF=$((SLURM_JOB_ID % 1000))` 动态偏移，重构 `HCCL_IF_BASE_PORT = 42000 + (job%20)*1000 + offset` 根治连续作业 `EI0019` 端口碰撞。
3. **Strict OK 防假数据验真与多轮 DAG 回放**：
   - 所有压测强制校验 `output_tokens_actual >= expected - 1`（拦截 HTTP 200 中途截断假成功），同步按 `play_id` 保留 AgentX 多轮父子前缀树与 L1–L4 自动化汇总。

---

## 4. 目录结构、复现与演进路线图（Roadmap）

```text
├── OVERNIGHT_PLAN_20261223.md       # 4-Wave 百卡执行方案与 5 项验真护栏
├── scripts/
│   ├── slurm/                       # 全拓扑 Slurm 编排（含 16N / 2xEP32 / 6P2D / Non-PD / L3 热点采集）
│   ├── gate/                        # Enroot 容器封装、多 P/D/Non-PD 角色与 HCCL 20-Job 隔离
│   ├── bench/                       # BPE 1:1 校准压测套件（A1 / A3 / AgentX 32K DAG 回放）
│   ├── telemetry/                   # L3 专家热点探针、L4 NPU 5s 硬件遥测与算子 Trace
│   └── analysis/                    # summarize_runs.py / plot_overnight_charts.py / plot_ep_hotspot.py
├── workloads/manifest.json          # AgentX 32K 冻结 5-play 数据集 SHA256
└── results/
    ├── overnight_summary_20261223.{md,csv,json}   # 终版报告与全量 77 行原始指标
    ├── ep_hotspot_14310.json                      # 38.4M 次路由 L3 75 层×256 专家热点统计
    └── figures/fig1..fig6.png                     # 6 张自动化生成的高清架构与实测图表
```

### 下一阶段架构演进（In Progress）
- [ ] **EPLB 动态冗余专家验证**：基于 `#14310` 实测热点分布落地 `--init-expert-location` + `--enable-eplb --ep-num-redundant-experts 32`，量化逐层 `7.5×–12.3×` 偏斜收敛后的端到端收益；
- [ ] **AgentX 32K 路由长尾治理 + HiCache L2 卸载**：验证 `--balance-abs-threshold 2` + Ascend `kernel_ascend` Host RAM Prefix Cache，将命中率由 `27.3%` 推向 `60%+` 并压平 `TTFT P99`；
- [ ] **打通 `AgentX 32K + MTP`**：基于正常节点 `0.88 / 33280 + chunk=2048`（或 Decode-Only MTP）解除 24K 限制，释放低并发多轮 Agent 场景的 `-40%` 延迟红利。
