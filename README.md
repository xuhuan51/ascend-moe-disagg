# Ascend 910C · 256-Die MoE Disaggregated Serving Architecture & Full-Stack Optimization (`v1.0`)

> **国产昇腾 910C（Ascend A3，双 Die 封装）16 机 256-Die（128 卡）超大规模 MoE PD 分离推理架构、芯片算子级归因与上游源码攻关**
> 面向 **GLM-5.3 W8A8**（750B / 78 层 / 75 MoE 层 / 256 路由专家 / 原生 1 层 MTP）与 **长上下文 / AgentX 32K 多轮工作流**，从 4 机（64D）演进至 **16 机（256D / 128 卡）**，完整打通 **ACLGraph 静态图**、**MemFabric SDMA 零 OOM**、**64-Die Online EPLB 热重排**、**自研 `MLA TP-Dedup + HCCS Broadcast` HiCache**、**有界溢出前缀路由** 与 **Native MTP-3（真实语料校准 + `ctx=33024` 零空输出）**。
>
> **v1.0 核心实证（全部真机复验，主结果去除 `2K/1K` 短文本微负载）**：
> - **同卡数 PD 公平对照**（4 机 64D & 8 机 128D）：同等硬件下 `8K/1K` 泊松 QPS 生产 SLA Goodput（`8s/50ms`）提升 **`12.4×`**（`100%` 达标 vs Non-PD `<10%`），`AgentX 32K` 吞吐提升 **`3.14×–3.37×`**、`TPOT P99` 压低 **`12.7×–29.6×`**；
> - **16 机（256D）三拓扑 SLA Goodput 选型矩阵（`4P12D` / `8P8D` / `12P4D`）**：`12P4D` 统治长输入（`16K/1K` `+64.2%`，`8K/1K 1.5 qps` Goodput **`0.496 req/s`**），`4P12D` 专攻非 MTP 长输出（`4K/4K` 至 `0.75 qps` **100% SLA**），**`8P8D` 全栈合体（修复版 `#15304`）实现 `AgentX 32K` `409/409` Strict OK（0 空输出、0 超时）、`172.0 tok/s`、`TTFT P50 = 1.32 s`、`TPOT P50 = 29.74 ms`、`SLA Goodput = 0.279 req/s`（`3.67×–5.37×` vs 12P4D/4P12D）**，并在 `4K/4K 1.0 qps` 达成 **`952.5 tok/s`**（`91.7%` SLA，`TPOT P50 = 30.08 ms`）；
> - **P3 全 64-Die `msprof` 算子级硬件归因**：首次从芯片内核耗时实证 EP64 Online EPLB-64 的 **「冗余专家 HBM 带宽税」**（均衡度 `0.258 → 0.556`、DeepEP+HCCL 实降 `-2.11 ms/step`，但 `4→5` 专家/Die 引发 `GroupedMatmul +1.79 ms` 抵消 85% 收益），量化锚定后续 >30% TBO/SBO 计算通信重叠空间；
> - **上游 SGLang 源码贡献**：[PR #60754](https://github.com/sgl-project/sglang/pull/60754)（EPLB fail-fast）· [PR #60808](https://github.com/sgl-project/sglang/pull/60808)（64-Die `chunk=1` 防死锁）· [PR #60873](https://github.com/sgl-project/sglang/pull/60873)（`MLA TP-Dedup + HCCS Broadcast` HiCache，`TP4/8/16` **21/21 byte-exact + 0 内存泄漏**）。

---

## 1. 系统架构与核心实证总览

### 1.1 256-Die 全栈 PD 分离架构与 L1–L4 观测闭环

```mermaid
flowchart LR
    Client["AgentX 32K DAG / 8K·16K·4K4K 泊松压测<br/>(Realistic 语料 · Strict OK 验真)"] --> Router["SGLang Router<br/>Prefill: cache_aware (abs=2, rel=1.5)<br/>Decode: power_of_two · CB_DISABLE"]

    subgraph PrefillPool["Prefill 弹性池 (4× / 8× / 12× 单机 TP16 / EP16)"]
        P1["P1 .. PN (HBM 0.88–0.90, max_total_tokens>=34816)<br/>L1 Radix + L2 HiCache (write_through_selective + kernel_ascend)"]
        HR["Rank 0 独占锁页 Host RAM (MLA TP-Dedup, 16x 省内存)<br/>16-Die HCCS 广播 (3.61x D2H)"]
        P1 <-->|PCIe + HCCS| HR
    end

    subgraph KVFabric["Ascend MemFabric SDMA KV Plane"]
        SDMA["零拷贝跨机 KV 传输<br/>0 SDMA OOM · ctx=33024 防 MTP 边界截断"]
    end

    subgraph DecodePool["Decode 池化单元 (1× / 2× / 3× 4N EP64)"]
        D0["Decode Group 0..2 (4N / 64D / DP4+DPA)<br/>Online EPLB-64 (chunk=1 热迁移 3.0s)<br/>ACLGraph (bs<=64..96) + Native MTP-3"]
    end

    Router --> P1
    P1 --> SDMA --> D0
    Router -.->|Bootstrap / Token Stream| D0

    subgraph Obs["L1–L4 全栈观测与算子级归因"]
        L1["L1: Strict OK / 统一 8s·50ms & 2s·50ms SLA Goodput"]
        L2["L2: 5s 队列 / KV% / Retraction / Realistic MTP Len"]
        L3["L3: 75×256 专家热点张量 (.pt) + EPLB Balancedness"]
        L4["L4: 5s NPU 遥测 + 全 64-Die CANN msprof 算子归因"]
    end
```

### 1.2 核心结论速查（按问题驱动，全部可点击追溯数据）

| 核心维度 | 关键实证结果（全部真机数据） | 详细报告 |
| :--- | :--- | :--- |
| **同卡数 PD vs Non-PD 公平对照** | **同 4 机（64D）**：`AgentX 32K` `23.0 → 77.4 tok/s`（**`3.37×`**），`TPOT P99` `1,466 → 49.6 ms`（**`29.6×`↓**）<br>**同 8 机（128D）**：`8K/1K` 泊松 `1.0 qps` SLA Goodput **`12.4×`**（`0.037 → 0.458 req/s`，`100%` 达标），`AgentX 32K` **`3.14×`**，`8K/1K c=128` **`+23.7%`**，`16K/1K c=64` **`+17.6%`** | [`fair_pd_vs_nonpd_4n_8n.md`](results/fair_pd_vs_nonpd_4n_8n.md) |
| **16 机三拓扑 SLA Goodput 与 AgentX 409/409 终验** | **`12P4D`**：`16K/1K c=128` **`703.4 tok/s`**（`+64.2%` vs 4P12D）、`8K/1K 1.5 qps` **`0.496 req/s`**<br>**`4P12D`**：`4K/4K` 至 `0.75 qps` **100% `8s/50ms` SLA**（`751.1 tok/s`，`TPOT P99=47.4 ms`）<br>**`8P8D` 全栈修复版（`#15304`）**：**`AgentX 32K` `409/409` Strict OK（0 空输出、0 超时）**，**`172.0 tok/s`**，`TTFT P50=1.32 s`（`11.0×`↓），`TPOT P50=29.74 ms`，**Goodput `0.279 req/s`（`3.67×–5.37×`）**；`4K/4K 1.0 qps` **`952.5 tok/s`**（`91.7%` SLA，`TPOT=30.08 ms`） | [`stage4_16n_topology_sla_and_agentx409.md`](results/stage4_16n_topology_sla_and_agentx409.md) |
| **P3 全 64-Die `msprof` 算子级硬件归因** | `bs=16/DP`：`GroupedMatmul` 仅占 `9.1%`，EPLB 阿姆达尔上限 `+0.59%–1.77%`<br>`bs=64/DP`：EPLB-64 将均衡度从 `0.258 → 0.556`（`2.16×`）、跨卡偏斜 `1.05× → 1.012×`、实降 DeepEP+HCCL **`-2.11 ms/step`**；但 `4→5` 专家/Die 引发 **`GroupedMatmul +1.79 ms` HBM 权重税**，净降 `-0.63 ms (-0.89%)` | [`p3_ep64_operator_attribution.md`](results/p3_ep64_operator_attribution.md) |
| **HiCache MLA TP-Dedup 与 MTP 全矩阵回归** | `TP4 / TP8 / TP16` **21/21 byte-exact**（非 0 rank 锁页 Host KV 严格 `0 B`，压测 `stress_vmpin_delta_mb = 0.0`），750B 实测 L2 驱逐重载提速 **`1.99×`**，真实多领域非重复语料下 MTP-3 **`mean spec_accept_length = 2.52`**（`1.92–3.05`，真实约 `2.0×` 加速） | [`hicache_mtp_regression_1n.json`](results/hicache_mtp_regression_1n.json) |

---

## 2. 核心工程攻关与深度机制拆解（Engineering Deep Dives）

### Deep Dive 1：同卡数 PD 分离 vs Non-PD 混部公平对照（4 机 64D & 8 机 128D）

![同卡数 4N(64D) 与 8N(128D) PD vs Non-PD 公平对照](docs/figures/fig11_fair_pd_vs_nonpd_4n_8n.png)

- **为何即使把 Non-PD 硬件翻倍（8 机 `2×EP64`），在生产 SLA 下仍不敌 4 机 PD？**
  - 在 `8K/1K` 泊松到达流（`0.5 / 1.0 qps`）下，Non-PD 混部的 Chunked Prefill 会频繁插队打断 Decode，使 `NPU Graph` 命中率从 `100%` 掉至 `95%`、Decode HBM 带宽利用率从 `13.7%` 跌至 `7.3%`，`TPOT P50` 恶化至 `71.9–73.8 ms`（SLA 通过率 `<10%`）；
  - 同 8 机 PD（`4P+1×EP64`）将 `TPOT` 稳锁在 `47.0–47.6 ms`（`P99 = 47.9 ms < 50 ms`），`8K/1K 1.0 qps` 达成 **`100.0%` SLA 通过（`0.458 req/s`，`468.5 tok/s`）**，相对同卡数 Non-PD 实现 **`12.4×` 有效 SLA Goodput**；在 `AgentX 32K` 上实现 **`3.14×`（8N）与 `3.37×`（4N）** 吞吐领先。

---

### Deep Dive 2：16 机（256-Die）三拓扑 SLA Goodput 矩阵与 `AgentX 32K` `409/409` 零空输出终验

![16 机三拓扑 SLA Goodput 选型与 AgentX 32K 409/409 零空输出终验](docs/figures/fig12_16n_topology_sla_goodput.png)

- **三拓扑选型铁律（256 Die 同卡数，全程 `8K/1K` / `16K/1K` / `4K/4K` / `AgentX 32K`）**：
  1. **长输入 / 无缓存 Prefill 密集（`16K/1K`、`8K/1K`）→ 选 `12P4D`（`12P + 1×EP64`，`#15236`）**：`16K/1K c=128` 达 **`703.4 tok/s`**（领先 `4P12D` **`+64.2%`**），`8K/1K c=256` 达 **`1,307.7 tok/s`**（`+45.1%`），`8K/1K 1.5 qps` 泊松 SLA Goodput 达 **`0.496 req/s`**（`75.0%` 达标），`16K/1K 0.5 qps` SLA 通过率 `65.6%`（`2.62×` vs `4P12D`）。
  2. **长输出 / 非 MTP Decode 密集（`4K/4K`）→ 选 `4P12D`（`4P + 3×EP64`，`#15109`）**：`4K/4K` 泊松 `0.25 / 0.50 / 0.75 qps` **三档全部 `100.0%` 通过 `8s/50ms` SLA**（最高 **`751.1 tok/s`**，`TTFT P50 = 1.84 s`，`TPOT P99 = 47.44 ms`）；但在 `8K/1K` / `16K/1K` 上受 4P 限制明显饥饿。
  3. **多轮前缀复用 Agent（`AgentX 32K`）与开启 MTP-3 的长输出（`4K/4K`）→ 选 `8P8D` 全栈（`8P + 2×EP64`，`#15150 / #15304`）**：
     - 彻底根治此前历史版 `H6` 的 `10/409` 空输出缺陷（原因：`tokenizer_manager.py` 为 MTP `draft=4` 预留 `num_reserved_tokens=4` 导致 `ctx=32768` 拦截 `sum ∈ {32765, 32766}`）与 Prefill KV 池不足（`24576 → 34816`），以 **`PD_CONTEXT_LENGTH=33024` + `PREFILL_MAX_TOTAL_TOKENS=34816` + `write_through_selective` + `kernel_ascend` + MLA TP-Dedup + Online EPLB-64 + Native MTP-3** 在 256 Die 上实现 **`AgentX 32K` `409/409`（`100.0%` Strict OK，0 空输出，0 超时）**，输出吞吐 **`172.0 tok/s`**（`+47.8%` vs `12P4D`，`+71.3%` vs `4P12D`），`TTFT P50 = 1.32 s`（`11.0×`↓），`TPOT P50 = 29.74 ms`（`1.59×`↓），`8s/50ms` Goodput **`0.279 req/s`（`3.67×–5.37×`）**，`2s/50ms` 严格 SLA 通过率 **`60.1%`（`5.32×`）**；
     - 在 `--corpus-mode realistic` 真实语料下，`4K/4K c=128` 达 **`1,567.3 tok/s`**（`TPOT P50 = 49.16 ms`，以少 1/3 的 Decode 卡数反超 `4P12D`），`4K/4K 1.0 qps` 达 **`952.5 tok/s`**（`91.7%` SLA，`TPOT P50 = 30.08 ms`）。
  - *诚实边界说明*：在 **0% 命中率的随机前缀** 负载下，开启 `SPEC_ALGO=EAGLE` 会额外执行一次 Prefill Draft Pass 并缩减 Prefill KV 余量，带来约 `3 s` 的 TTFT 增量（故无缓存长输入首选 `12P4D`，多轮前缀 Agent 与长输出首选 `8P8D` 全栈）。历史饱和极限数据（含早期 `2K/1K` `c=768` 离线饱和测试）已归档于 [`stage3_256die_fullstack.md`](results/stage3_256die_fullstack.md) 以备追溯。

---

### Deep Dive 3：P3 全 64-Die `msprof` 算子级硬件归因与「冗余专家 HBM 带宽税」

![P3 全 64-Die EP64 算子级硬件归因与冗余专家 HBM 带宽税](docs/figures/fig13_ep64_operator_attribution_eplb_tax.png)

- **L3 热点定位与 EPLB-64 死锁修复（`#14310 / #14405`）**：
  - 采集 `1000 passes × 75 MoE layers × 256 experts`（`38.4M` 次路由）揭示逐层 EP Rank 偏斜高达 **`7.50×–12.30×`**；通过 [`0001`](patches/sglang/0001-fix-npu-eplb-zerocopy-chunk1.patch)（`chunk=1` + per-chunk sync）与 [`0002`](patches/sglang/0002-npu-eplb-tp-prewarm.patch)（64-Die `tp_prewarm`）彻底根除跨 4 机重排死锁，75 层全量热迁移仅 `3.04–3.46 s`。
- **P3 芯片内核级归因（`#14877` / `#15098` / `#15044`，全 64 Die CANN `msprof`，按 75 MoE 层精确归一）**：
  1. **中小 Batch（`bs=16/DP`）受阿姆达尔定律封顶**：`GroupedMatmul` 仅占全步 **`9.1%`**（`6.23 / 68.63 ms`，`Max/Mean = 1.07×`），聚合阿姆达尔上限仅 `+0.59% ~ +1.77%`；
  2. **高 Batch（`bs=64/DP`）揭示「冗余专家 HBM 带宽税」**：开启 Online EPLB-64 将 `Expert Balancedness` 翻倍（`0.258 → 0.556`，`2.16×`）、将 64-Die `GroupedMatmul` 偏斜压窄 76%（`1.049× → 1.012×`），实降 **`DeepEP Dispatch+Combine` `-1.52 ms (-16.6%)`** + **`HCCL` `-0.59 ms (-7.6%)`** = **`-2.11 ms/step`**；但受 SGLang `num_physical_experts % ep_size == 0` 约束，EP64 最小冗余需加 `+64` 专家（每 Die `4 → 5` 专家，权重 `+25%`），在内存带宽受限区（每专家均仅 ~8 tokens）引发 **`GroupedMatmul +1.79 ms (+18.5%)`**，吃掉了 **85%** 的通信红利（净降 `-0.63 ms / -0.89%`）；
  3. **量化锚定下一代优化路线**：零冗余纯重排 Online EPLB（免 `+1.79 ms` 权重税）+ **TBO/SBO 计算通信重叠**（覆盖 `21%–37%` 的 DeepEP + HCCL）+ `QuantBatchMatmulV3 / SparseFlashAttention` 融合（占 `~30%`）。

---

### Deep Dive 4：`MLA TP-Dedup + HCCS Broadcast` HiCache 与 1 机 Prefill A/B 裁决

- **`MLA TP-Dedup + HCCS Broadcast`（[PR #60873](https://github.com/sgl-project/sglang/pull/60873) · [`0003`](patches/sglang/0003-npu-hicache-mla-tp-dedup-broadcast.patch)）**：
  - 证伪“PCIe 慢”假说（实测并发 PCIe 带宽 `265 GB/s`），定位上游 `MLATokenToKVPoolHost` 在 16 张 TP 卡重复锁页 `588 GB` Host RAM 导致 DMA 争抢将 P→D SDMA 拖垮 `70×`（`3,833 ms`）；
  - 补丁 `0003` 令 **Rank 0 独占锁页 Host KV（`16×` 省内存）**、复用 `attn_tp` HCCS 广播（D2H 提速 **`3.61×`**），并支持 1 层 `PACKED` MTP draft buffer；在 `Job #14703` 通过 `TP4/TP8/TP16` **21/21 byte-exact + 零 Host/HBM 泄漏** 回归。
- **1 机 Prefill 并行 A/B 裁决（`#14620`）**：`Arm A (TP16+EP16)` `8/8` 全过（峰值 `2,414.1 input tok/s`），`Arm B (DP2+attn_TP8+EP16)` 因权重 `+1.15 GB/die` 致 DeepEP `2.00 GB` 通信缓冲触发 `EL0004/207001` OOM，实证 Prefill 必须保留 `TP16+EP16`。

<details>
<summary>点击展开历史阶段图集（扩展性帕累托 / 8 机三架构 / L3 热点 / Prefill A/B / L4 硬件画像）</summary>

![百卡级扩展性与吞吐-延迟帕累托前沿](docs/figures/fig1_scaling_pareto.png)
![8 机同卡数三架构对决](docs/figures/fig2_8n_arch_comparison.png)
![L3 专家热点与负载偏斜画像](docs/figures/fig6_ep_hotspot.png)
![1 机 Prefill TP16+EP16 vs DP2+TP8+EP16](docs/figures/fig8_prefill_dp2_vs_tp16_1n.png)
![L4 Decode NPU 硬件画像](docs/figures/fig5_l4_hardware_profile.png)

</details>

---

## 3. 上游 PR、工程加固与复现指南

### 3.1 上游 SGLang PR 与补丁集（`patches/sglang/`）
- **[PR #60754](https://github.com/sgl-project/sglang/pull/60754)**：EPLB 参数配置 fail-fast 校验
- **[PR #60808](https://github.com/sgl-project/sglang/pull/60808)** · [`0001-fix-npu-eplb-zerocopy-chunk1.patch`](patches/sglang/0001-fix-npu-eplb-zerocopy-chunk1.patch)：`chunk=1` + per-chunk `torch.npu.synchronize()` 消除 64-Die 重排死锁
- [`0002-npu-eplb-tp-prewarm.patch`](patches/sglang/0002-npu-eplb-tp-prewarm.patch)：64-Die 启动期 `tp_prewarm` 预热
- **[PR #60873](https://github.com/sgl-project/sglang/pull/60873)** · [`0003-npu-hicache-mla-tp-dedup-broadcast.patch`](patches/sglang/0003-npu-hicache-mla-tp-dedup-broadcast.patch)：`MLA TP-Dedup + HCCS Broadcast` + MTP Draft Buffer 支持

### 3.2 目录结构

```text
├── docs/BENCHMARK_PROTOCOL.md                       # 百卡执行方案与验真护栏
├── docs/figures/                                    # fig1..fig13 高清展示图
├── patches/sglang/                                  # 3 项已验证上游 SGLang NPU 补丁
├── scripts/
│   ├── slurm/                                       # 4N/8N/16N PD, Non-PD, P3 Profiler 编排 (零临时端口冲突)
│   ├── gate/                                        # Enroot 容器封装、多 P/D/Non-PD 角色与 HCCL 20-Job 隔离
│   ├── bench/                                       # Realistic 语料压测、Poisson QPS 扫描与离线合成 AgentX 生成器
│   ├── telemetry/                                   # L3 专家热点探针、L4 5s 遥测与 P3 全 64-Die Profiler 探针
│   └── analysis/                                    # 汇总脚本、P3 算子归因分析器与图表渲染器
├── tests/test_benchmark_suite.py                    # 20 项全流程回归单测
└── results/
    ├── fair_pd_vs_nonpd_4n_8n.{md,csv}              # 同卡数 4N(64D) & 8N(128D) PD vs Non-PD 公平对照
    ├── stage4_16n_topology_sla_and_agentx409.{md,csv} # 16N 三拓扑 SLA Goodput 与 AgentX 409/409 零空输出终验
    ├── p3_ep64_operator_attribution.{md,json}       # 全 64-Die msprof 算子归因与冗余专家 HBM 带宽税
    ├── hicache_mtp_regression_1n.json               # TP4/8/16 21/21 byte-exact + 750B 真实语料回归
    ├── s{1,2,2b,3}_16n_*_summary.json               # 16N 四轮原始脱敏汇总 JSON
    └── stage{1,2,3}_*.{md,csv,json}                 # 早期扩展基线、消融与离线饱和历史归档
```

### 3.3 本地复现、补丁物化与测试验真

```bash
# 1. 在集群节点上从 Enroot 容器（或 --sglang-root）物化 3 份 SGLang NPU 补丁（启动器在缺补丁时自动 fail-fast）：
bash scripts/prepare_patches.sh --container sglang-ascend

# 2. 运行全流程单元测试与契约校验（含统一补丁 hunk 校验、12P4D/6xEP32 端口隔离、稳态 Goodput、P3 75/78 步数归一）：
python -m unittest discover -s tests -v

# 3. 脱离集群 NFS 生成可独立复现的合成 AgentX 32K DAG 轨迹：
python scripts/bench/generate_synthetic_agentx.py --out workloads/synthetic-agentx-32k.jsonl --plays 5 --turns-per-play 80 --max-context 32764

# 4. 重新生成 v1.0 主图表：
python scripts/analysis/plot_v1_hardened_charts.py --docs-dir docs/figures --results-dir results/figures
```
