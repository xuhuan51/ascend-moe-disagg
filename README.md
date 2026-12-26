<div align="center">

# Ascend 910C · 256-Die MoE Disaggregated Serving (`v1.0`)

**国产昇腾 910C（Ascend A3）16 机 256-Die 超大规模 MoE PD 分离架构、芯片算子级归因与 SGLang 上游源码攻关**

[![Hardware](https://img.shields.io/badge/Hardware-Ascend_910C_(256_Dies)-blue)](#1-软硬件基线与全栈架构)
[![Model](https://img.shields.io/badge/Model-GLM--5.3_750B_W8A8-059669)](#1-软硬件基线与全栈架构)
[![Upstream PRs](https://img.shields.io/badge/SGLang_PRs-%2360754_%7C_%2360808_%7C_%2360873-7c3aed)](#3-上游-sglang-贡献与补丁集)
[![Tests](https://img.shields.io/badge/Unit_%26_Contract_Tests-28%2F28_PASS-16a34a)](#5-快速开始与复现指南)
[![Protocol](https://img.shields.io/badge/Benchmark-Zero_2K%2F1K_%7C_Strict_OK-d97706)](#4-方法论严谨性与已知边界)

[核心战果](#核心战果速览) • [全栈架构](#1-软硬件基线与全栈架构) • [深度机制拆解](#2-核心工程攻关与深度机制拆解) • [上游 PR](#3-上游-sglang-贡献与补丁集) • [方法论与边界](#4-方法论严谨性与已知边界) • [快速复现](#5-快速开始与复现指南) • [演进路线](#6-仓库结构与下一步路线图)

</div>

---

面向 **GLM-5.3 W8A8**（`750B` / `78` 层 / `75` MoE 层 / `256` 路由专家 / 原生 `1` 层 MTP）与 **长上下文（`8K/1K`、`16K/1K`、`4K/4K`）及 `AgentX 32K` 多轮工作流**，本项目将昇腾 910C PD 分离架构从 4 机（64D）推进至 **16 机（256 Dies / 128 卡）**，完整打通并真机复验了 **ACLGraph 静态图**、**MemFabric SDMA 零 OOM**、**64-Die Online EPLB 热重排**、**自研 `MLA TP-Dedup + HCCS Broadcast` HiCache**、**有界溢出前缀路由** 与 **Native MTP-3（`ctx=33024` 零空输出）**。

---

## 核心战果速览

> 所有主结论均基于真机复验数据，**主表彻底剔除 `2K/1K` 短文本微负载**，并经 L1 Strict OK 与 L2–L4 遥测审计。

| 攻关方向 | 关键量化实证（真机实测） | 原始报告与数据 |
| :--- | :--- | :--- |
| **同卡数 PD vs Non-PD 公平对照**<br>*(4N 64D & 8N 128D)* | • `8K/1K` 泊松 `1.0 qps` 生产 SLA Goodput（`8s/50ms`）提升 **`12.4×`**（`100%` 达标 vs Non-PD `<10%`）<br>• `AgentX 32K` 输出吞吐 **`3.14×–3.37×`**，`TPOT P99` 压低 **`12.7×–29.6×`**<br>• 长上下文饱和锚点：`8K/1K c=128` **`+23.7%`**、`16K/1K c=64` **`+17.6%`** | [`fair_pd_vs_nonpd_4n_8n.md`](results/fair_pd_vs_nonpd_4n_8n.md) |
| **16 机（256D）四臂受控矩阵与稳态 SLA**<br>*(4P12D / 8P8D Clean / 12P4D / 8P8D 全栈)* | • **单变量三拓扑 Clean 对照（`#16009` vs `#15109/#15236`）**：**`8P8D Clean`** 拿下全部饱和锚点第一（`8K/1K c=256` **`1,445.1 tok/s`**，`+10.5%` 超 `12P4D`、`+60.3%` 超 `4P12D`；`16K/1K c=128` **`726.9 tok/s`**）<br>• **稳态长窗口（`dispatch ≥ 3×E2E`）抓出短突发假象**：`8K/1K 1.5 qps`（`N=330`）下 `12P4D` 单 Decode 组超 `bs=64` 图边界，`TPOT` 恶化至 `57.6 ms`、SLA 从突发 `75.0%` 崩至 **`0.3%`**（`0.005 req/s`）；**`8P8D Clean`** 稳锁 `TPOT P99 = 48.5 ms`，稳态 Goodput 达 **`0.853–0.880 req/s`**（`1.0 qps` 达 `82.7%` 稳态 SLA）<br>• **四臂无截尾 `AgentX 32K`（全 `409/409` Strict OK、`194,545` tok）**：**`8P8D` 全栈（`#15304`）**达 **`172.0 tok/s`**、`TTFT P50 = 1.32 s`、`TPOT P50 = 29.74 ms`、`Goodput 0.279 req/s`——相对同拓扑 **`8P8D Clean`（`#16009`, `86.4 tok/s`, `0.053 req/s`）确定性提升 `1.99×` 吞吐 / `11.0×` TTFT / `5.26×` SLA Goodput**（相对三组 Clean 提升 **`1.97×–2.18×` 吞吐 / `5.26×–7.34×` SLA Goodput**） | [`stage4_16n_topology_sla_and_agentx409.md`](results/stage4_16n_topology_sla_and_agentx409.md) |
| **P3 全 64-Die `msprof` 算子归因**<br>*(三臂受控对照实证冗余专家税)* | • `bs=64/DP` 三臂对照（`OFF #15098` vs **`RED0 #15809`** vs `RED64 #15044`）：<br>  - **`RED0` 纯重排（4 专家/Die）**：均衡度 `0.258 → 0.426`，**`GroupedMatmul` 零回归（`9.67 → 9.56 ms, -0.11 ms`）**，同时白拿走 `72%` 的 DeepEP 降幅（`-1.09 ms / -11.9%`）<br>  - **`RED64` 冗余扩展（5 专家/Die）**：均衡度 `0.556`、DeepEP+HCCL 降 `-2.11 ms`，但 **`GroupedMatmul` 跳涨 `+1.79 ms (+18.5%)`** 抵消 **85%** 通信红利（直接实证增量来自 `+64` 冗余专家扩展）<br>• 量化锚定 **`DeepEP + HCCL = 21%–37%`** 的下一代 TBO/SBO 重叠空间 | [`p3_ep64_operator_attribution.md`](results/p3_ep64_operator_attribution.md) |
| **自研 `MLA TP-Dedup` HiCache**<br>*(上游 [PR #60873](https://github.com/sgl-project/sglang/pull/60873))* | • 锁页 Host KV 显存/内存直降 **`16×`**（`588 GB → 36.7 GB`），D2H 提速 **`3.61×`**，SDMA 恢复 `70×`<br>• `TP4 / TP8 / TP16` **21/21 byte-exact + 0 内存/HBM 泄漏**（`stress_vmpin_delta_mb = 0.0`）<br>• 750B 真实多领域非重复语料下 L2 重载提速 **`1.99×`**，MTP-3 真实平均接受长度 **`2.52`** | [`hicache_mtp_regression_1n.json`](results/hicache_mtp_regression_1n.json) |

---

## 1. 软硬件基线与全栈架构

### 1.1 实验基线栈

| 组件 | 规格 / 版本 | 关键生产配置 |
| :--- | :--- | :--- |
| **硬件集群** | 16 × Ascend 910C（Ascend A3 双 Die，16 Die / 节点，共 **256 Dies / 128 卡**） | HCCS 机内全互联 + RoCE/SDMA 跨机，Slurm 隔离毒节点（`--exclude=npu02`） |
| **模型与精度** | **GLM-5.3 W8A8**（750B / 78 总层 / 75 MoE 层 / 256 路由专家 / 1 层原生 MTP） | ModelSlim W8A8 量化，BF16 激活，`SparseFlashAttention` + `DeepEP` |
| **推理框架** | SGLang `0.5.20.dev388` + CANN 9.0 + Ascend MemFabric SDMA | 叠加 3 项自研 NPU 补丁（`0001 / 0002 / 0003`），支持 fail-fast 启动校验 |
| **关键生产红线** | Prefill：`TP16 + EP16`（禁 DP2） / Decode：`4N TP64/DP4/EP64 + DPA` | MTP 模式强制 `ctx=33024` + `PREFILL_MAX_TOTAL_TOKENS=34816`（`HBM 0.88`）；ACLGraph `bs∈{16,32,64}` |

### 1.2 256-Die 全栈 PD 分离架构与 L1–L4 观测闭环

```mermaid
flowchart LR
    Client["AgentX 32K DAG / 8K·16K·4K4K 泊松压测<br/>(Calibrated & Realistic 语料 · Strict OK 验真)"] --> Router["SGLang Router<br/>Prefill: cache_aware (abs=2, rel=1.5)<br/>Decode: power_of_two · CB_DISABLE"]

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
        L1["L1: Strict OK / 稳态 Arrival Goodput & Raw Goodput"]
        L2["L2: 5s 队列 / KV% / Retraction / Realistic MTP Len"]
        L3["L3: 75×256 专家热点张量 (.pt) + EPLB Balancedness"]
        L4["L4: 5s NPU 遥测 + 全 64-Die CANN msprof 算子归因"]
    end
```

---

## 2. 核心工程攻关与深度机制拆解

### 2.1 同卡数 PD 分离 vs Non-PD 混部公平对照（4N 64D & 8N 128D）

![同卡数 4N(64D) 与 8N(128D) PD vs Non-PD 公平对照](docs/figures/fig11_fair_pd_vs_nonpd_4n_8n.png)

- **核心机理：为何硬件翻倍的 8 机 Non-PD（`2×EP64`）在生产 SLA 下仍全面落后？**
  - 在 `8K/1K` 泊松到达流（`0.5 / 1.0 qps`）下，Non-PD 混部的 Chunked Prefill 频繁插队打断 Decode，导致 `NPU Graph` 命中率从 `100%` 跌至 `95%`、Decode HBM 带宽利用率从 `13.7%` 掉至 `7.3%`，`TPOT P50` 恶化至 `71.9–73.8 ms`（`8s/50ms` SLA 通过率 `<10%`）；
  - 同 8 机 PD（`4P + 1×EP64`）将 `TPOT` 稳锁在 `47.0–47.6 ms`（`P99 = 47.9 ms < 50 ms`），`8K/1K 1.0 qps` 实现 **`100.0%` SLA 达标**（有效 Goodput **`12.4×`**），并在 `AgentX 32K` 上实现 **`3.14×`（8N）与 `3.37×`（4N）** 输出吞吐领先、`TPOT P99` 压低 **`12.7×–29.6×`**。

---

### 2.2 16 机（256-Die）四臂受控选型矩阵、稳态 SLA 悬崖与 `AgentX 32K` 全员 `409/409` 终验

![16 机四臂受控对比：Clean 三拓扑饱和、稳态 SLA 悬崖与全员 409/409 AgentX 终验](docs/figures/fig12_16n_topology_sla_goodput.png)

#### 256-Die 生产拓扑选型矩阵（单变量 Clean 对照 + 全栈剥离）

| 业务场景 | 推荐拓扑与配置 | 实测核心表现 | 选型原因与边界 |
| :--- | :--- | :--- | :--- |
| **通用均衡负载 & 稳态长输入**<br>(`8K/1K`, `16K/1K`, `4K/4K`) | **`8P8D` Clean**<br>(`8P + 2×EP64`, `#16009`) | **三拓扑 Clean 饱和全胜**：`8K/1K c=256` **`1,445.1 tok/s`**（`+10.5%` 超 `12P4D`）、`16K/1K c=128` **`726.9 tok/s`**<br>**稳态 `8K/1K`（`N=220/330`, `dispatch ≥ 3×E2E`）**：`1.0 qps` **`82.7%` SLA（`0.880 req/s`）**、`1.5 qps` **`52.4%` SLA（`0.853 req/s`）**；`4K/4K 0.5/0.75 qps` 全 **`100%`** SLA | 双 EP64 Decode 扛住高并发稳态批大小，避免 `12P4D` 单 Decode 组在稳态 `1.5 qps` 下 `TPOT` 突破 `57.6 ms` 致 SLA 崩至 `0.3%` |
| **短突发极低 TTFT / 低 QPS 超长输入**<br>(`16K/1K 0.5 qps` 短突发) | **`12P4D` Clean**<br>(`12P + 1×EP64`, `#15236 / #16011`) | `16K/1K 0.5 qps`: `TTFT P50 = 7.15 s`（`65.6%` 突发 SLA）；无缓存短突发 TTFT 最低 | 充沛 Prefill 算力；但单 Decode 组不适合高 QPS 持续稳态（`8K/1K 1.5 qps` 稳态 SLA 跌至 `0.3%`） |
| **多轮前缀复用 Agent (`AgentX 32K`)<br>& 开启 MTP-3 的长输出 (`4K/4K`)** | **`8P8D` 全栈合体**<br>(`8P + 2×EP64`, `#15304`) | **四臂同负载 `409/409` Strict OK（全 `194,545` tok）**：**`172.0 tok/s`**（vs `8P8D Clean 86.4` / `4P12D 78.8` / `12P4D 87.2`，**`1.97×–2.18×`**）、`TTFT P50 = 1.32 s`（**`11.0×`↓**）、`TPOT P50 = 29.74 ms`（**`1.56×`↓**）、Goodput **`0.279 req/s`**（**`5.26×–7.34×`**）；`4K/4K 1.0 qps` 达 **`952.5 tok/s`**（`91.7%` 突发 SLA） | L2 `HiCache MLA TP-Dedup` 消除多轮 32K 重复 Prefill + `MTP-3` 压低 TPOT；`ctx=33024` + `max_total_tokens=34816` 根治边界失败 |

> 历史早期饱和极限数据（含 `2K/1K c=768` 离线极限 `4,258.9 tok/s`）完整归档于 [`stage3_256die_fullstack.md`](results/stage3_256die_fullstack.md)。

---

### 2.3 P3 全 64-Die `msprof` 算子级硬件归因与冗余专家 GroupedMatmul 开销

![P3 全 64-Die EP64 算子级硬件归因与冗余专家 GroupedMatmul 开销](docs/figures/fig13_ep64_operator_attribution_eplb_tax.png)

- **L3 专家热点与 64-Die 热重排死锁根治（`#14310 / #14405 / #15808 / #15809`）**：
  - `1000 passes × 75 MoE layers × 256 experts`（`38.4M` 路由样本）揭示逐层 EP Rank 偏斜达 **`7.50×–12.30×`**；通过 [`0001`](patches/sglang/0001-fix-npu-eplb-zerocopy-chunk1.patch)（`chunk=1` + 流级 `torch.npu.current_stream().synchronize()`）与 [`0002`](patches/sglang/0002-npu-eplb-tp-prewarm.patch)（TP 组对称环形偏移分块 P2P 预热）彻底消除跨 4 机重排死锁，64-Die 连续 8 轮 75 层在线热迁移零挂死（稳态 `2.67–2.92 s`，零冗余 `2.12–2.20 s`）。
- **P3 芯片内核三臂受控归因（`#14877 / #15098 / #15809 / #15044`，全 64 Die CANN `msprof`，按 75 MoE 层精确归一）**：
  1. **中小 Batch（`bs=16/DP`）受阿姆达尔封顶**：`GroupedMatmul` 仅占全步 Kernel-Sum **`9.1%`**（`6.23 / 68.63 ms`，`Max/Mean = 1.07×`），聚合阿姆达尔上限 `+0.59% ~ +1.77%`。
  2. **高 Batch（`bs=64/DP`）三臂对照直接实证冗余专家 `GroupedMatmul` 开销**：
     - **`RED0` 纯重排对照（`#15809`, 4 专家/Die）**：同样开启 Online EPLB 与热迁移，均衡度从 `0.258 → 0.426`（峰值 `0.494`），`DeepEP Dispatch+Combine` 实降 **`-1.09 ms (-11.9%)`**（拿到 `RED64` 通信降幅的 `72%`），而 **`GroupedMatmul` 完全零回归（`9.67 → 9.56 ms, -0.11 ms`）**。
     - **`RED64` 冗余扩展（`#15044`, 5 专家/Die）**：受 SGLang `num_physical_experts % ep_size == 0` 约束，EP64 最小非零冗余需加 `+64` 专家（权重占用 `+25%`），进一步把均衡度推高至 `0.556`、把 `GroupedMatmul` 偏斜压窄 76%（`1.049× → 1.012×`）并实降 `DeepEP+HCCL -2.11 ms`，但 **`GroupedMatmul` 跳涨至 `11.46 ms`（较 OFF `+1.79 ms / +18.5%`，较 RED0 `+1.90 ms`）**，抵消了 **85%** 的通信降幅（净 Kernel-Sum 仅 `-0.63 ms / -0.89%`）。
  3. **结构权衡与微架构边界**：三臂实验（`OFF / RED0 / RED64`）已直接实证 `+1.79 ms` 增量来自 `4 → 5` 冗余专家扩展（非 EPLB 机制本身），同时揭示 `RED0` 无法拆分单个超级热点专家导致 `Combine Max/Mean = 2.12×`（`RED64` 为 `1.11×`）——指明“亚 EP 粒度仅复制 Top-8~16 超级热点专家”的下一代优化方向。在 `+1.79 ms` 内部继续细分 HBM 权重读取流量 vs 分组算子调度开销（以及多流重叠下 Kernel-Sum 到墙钟关键路径的精确映射）仍需 HBM PMU 访存计数与单步激活专家数。

---

### 2.4 `MLA TP-Dedup + HCCS Broadcast` HiCache 与 1N Prefill A/B 裁决

- **证伪“PCIe 慢”假说，直降 `16×` 锁页内存（[PR #60873](https://github.com/sgl-project/sglang/pull/60873) · [`0003`](patches/sglang/0003-npu-hicache-mla-tp-dedup-broadcast.patch)）**：
  - 16-Die 微基准测出并发 PCIe 带宽 `265 GB/s`，证伪“PCIe 慢”；锁定根因为上游 `MLATokenToKVPoolHost` 在 16 张 TP 卡重复锁页 `588 GB` Host RAM 引发 OS/DMA 争抢，将 P→D SDMA 拖垮 `70×`（`3,833 ms`）。
  - 补丁 `0003` 让 **Rank 0 独占锁页 Host KV（`36.7 GB`）**、复用 `attn_tp` HCCS 分块广播（D2H 提速 **`3.61×`**），并以 `(layers, pool_pages)` 展平到 `dim=0` 绕开 `torch_npu` 非 `dim=0` `index_copy_` 的 `3.2 GB` 转置拷贝 OOM；同时支持 1 层 `PACKED` MTP draft buffer，启动期预分配 staging buffer 并通过 `TP4/TP8/TP16` **21/21 byte-exact + 0 泄漏**回归（`#14703`）。
- **1 机 Prefill 并行 A/B 裁决（`#14620`）**：`Arm A (TP16+EP16)` `8/8` 全过（峰值 `2,414.1 input tok/s`）；`Arm B (DP2+attn_TP8+EP16)` 因权重 `+1.15 GB/die` 致 DeepEP `2.00 GB` 通信缓冲触发 `EL0004/207001` OOM，实证 910C 750B Prefill 必须保留 `TP16+EP16`。

<details>
<summary>点击展开历史阶段实验图集（扩展性帕累托 / 8 机三架构 / L3 热点 / Prefill A/B / L4 硬件画像 / 白天六路消融）</summary>

![百卡级扩展性与吞吐-延迟帕累托前沿](docs/figures/fig1_scaling_pareto.png)
![8 机同卡数三架构对决](docs/figures/fig2_8n_arch_comparison.png)
![L3 专家热点与负载偏斜画像](docs/figures/fig6_ep_hotspot.png)
![1 机 Prefill TP16+EP16 vs DP2+TP8+EP16](docs/figures/fig8_prefill_dp2_vs_tp16_1n.png)
![L4 Decode NPU 硬件画像](docs/figures/fig5_l4_hardware_profile.png)
![白天 EPLB 与 HiCache 六路受控消融](docs/figures/fig10_daytime_eplb_hicache_ablation.png)

</details>

---

## 3. 上游 SGLang 贡献与补丁集

| 上游 PR / 补丁文件 | 目标文件 | 解决的核心问题与加固点 | 验证结果 |
| :--- | :--- | :--- | :--- |
| **[PR #60754](https://github.com/sgl-project/sglang/pull/60754)** | EPLB 配置校验 | 提前拦截非法 EPLB/冗余专家参数组合，避免长启动后崩溃 | 上游提交 |
| **[PR #60808](https://github.com/sgl-project/sglang/pull/60808)**<br>[`0001-fix-npu-eplb-zerocopy-chunk1.patch`](patches/sglang/0001-fix-npu-eplb-zerocopy-chunk1.patch) | `sglang/srt/eplb/expert_location_updater.py` | 零拷贝 NZ 存储视图 + `chunk=1` 与 per-chunk 流级 `torch.npu.current_stream().synchronize()` 消除 CANN 9.0 64-Die 环状 `batch_isend_irecv` 死锁；保留 `get_tp_group()` 避免 CANN 9.0 ACLGraph `507035` 污染 | **最新版真机全过（`#15808 / #15809`）**：64-Die 连续 **8 轮 75 层在线热迁移零挂死**（稳态 `2.67–2.92s`，`99/99` Strict OK）+ `RED0` 3 轮（`2.12–2.20s`）；64-Die 5/5 层逐字节一致 |
| [`0002-npu-eplb-tp-prewarm.patch`](patches/sglang/0002-npu-eplb-tp-prewarm.patch) | `sglang/srt/eplb/eplb_manager.py` | 启动期在 `tp_group` 上按**对称环形偏移分块（`≤32` offsets/batch）**预热 HCCL P2P 传输，保证每块 send/recv 严格对称防死锁、限制 EP128+ 显存峰值并兼容 CANN 9.0 ACLGraph | **最新版真机全过（`#15808 / #15809`）**：修复 `#15445` 非对称分块死锁及 `#15797/#15803` `moe_ep_group` ACLGraph `507035` 后，64-Die 启动预热 `29.2–30.8s` + ACLGraph 捕获 100% 通过 |
| **[PR #60873](https://github.com/sgl-project/sglang/pull/60873)**<br>[`0003-npu-hicache-mla-tp-dedup-broadcast.patch`](patches/sglang/0003-npu-hicache-mla-tp-dedup-broadcast.patch) | `sglang/srt/mem_cache/pool_host/mla.py` | Rank 0 独占锁页 Host KV（`16×` 省内存）+ 复用 `attn_tp` HCCS 分块广播 + `dim=0` 展平防 3.2 GB 转置 OOM + MTP draft buffer + `__init__` 预分配与页连续/dtype 校验 | **加固版真机全过（`#15444`）**：`TP4/TP8/TP16` **21/21 byte-exact**、`stress_vmpin/hbm_delta_mb = 0.0` + 750B 3-Arm E2E & `32766` 边界全过 |

---

## 4. 方法论严谨性与已知边界

为经得起外部同行评审与生产容量规划审计，本项目在脚本与报告中显式约束并披露以下边界（详见 [`docs/BENCHMARK_PROTOCOL.md`](docs/BENCHMARK_PROTOCOL.md)）：

1. **Strict OK 完整性审计（零回退原则）**：逐条校验 `output_tokens_actual > 0` 且 `output_tokens_actual >= expected - 1`，剔除 HTTP 200 空输出或中途截断假成功；当 `strict_ok == 0` 时所有 SLA/吞吐置 `0`、延迟置 `None`（绝不回退 `http_ok`），当缺少逐请求日志时显式标记 `unverified_missing_raw`。四臂完整 `AgentX 32K`（`#16010 / #16009 / #16011 / #15304`）及历史截尾记录的脱敏逐请求 JSONL 已全部归档至 [`results/agentx_raw_audit/`](results/agentx_raw_audit/)，独立复核四臂均为 **`409/409` Strict OK（`empty=0, trunc=0`, `194,545` output tokens）**。
2. **稳态开环 SLA 容量（`dispatch_window_s >= 3×E2E_P50`）vs 有限突发扫描**：脚本区分短突发（`steady_state_qualified=False`）与稳态开环扫描（`steady_state_qualified=True`），输出 `dispatch_window_s`、`drain_dominated` 与 `steady_goodput`。`#16009 / #16011` 的 `N=220/330`（`dispatch ≈ 202–206 s ≥ 3×E2E_P50`）实测证明了稳态测试的必要性：短突发下 `12P4D` 看似达 `75.0%` SLA，稳态下因单 Decode 组超 `bs=64` 悬崖实跌至 `0.3%`，而 `8P8D Clean` 稳守 `0.853–0.880 req/s`。
3. **单变量控制与全栈剥离闭环**：
   - `4P12D`（`#15109 / #16010`）、**`8P8D Clean`（`#16009`）** 与 `12P4D`（`#15236 / #16011`）在完全一致的 Clean 配置与相同输入长度下完成三拓扑单变量对照；`8P8D Clean`（`#16009`）vs `8P8D Full-Stack`（`#15150 / #15304`）在同拓扑上剥离全栈优化收益与无缓存 MTP Draft Prefill 代价。
   - 早期 `#15150 / #15304` 的 `--corpus-mode realistic` 合成提示比 `calibrated` 长 `+17.4%`（已在报告注明，且脚本现已校准为 `1.53 tok/word` 并支持 `--tokenizer-path` 精确截断）；`AgentX 32K` 四臂均为真实同一份 409 条轨迹，输入输出 token 零偏差。
4. **P3 `msprof` 归因口径与因果边界**：步数归一严格按 `MoeLowLatencyDispatchV2 ÷ 75`（回退 `SparseFlashAttention ÷ 78`）并对 `communication_statistic` 去重；`kernel-sum` 受多流重叠影响**不等于**真实 Decode Step 关键路径耗时，聚合 `op_statistic.csv` 跨层 `Max/Mean` 属于 Jensen 下界；`#15809`（`REDUNDANT=0`）三臂对照已直接实证 `+1.79 ms` `GroupedMatmul` 增量由 `4 → 5` 冗余专家扩展引入，其内部 HBM 访存流量 vs 算子调度开销拆分仍待 PMU 访存计数与单步激活专家统计进一步量化。

---

## 5. 快速开始与复现指南

### 5.1 集群部署（Ascend 910C + Slurm + Enroot）

```bash
# Step 1: 从 Enroot 容器（或 --sglang-root）物化 3 份 SGLang NPU 补丁（缺失时启动器自动 fail-fast）
bash scripts/prepare_patches.sh --container sglang-ascend

# Step 2: 确认多 Prefill Store 覆盖模块就位（详见 scripts/gate/python_override/README.md）
# 若镜像已原生支持跳过重复创建 Ascend Config Store，可 export ALLOW_NO_STORE_OVERRIDE=1

# Step 3: 提交 16 机 256-Die 作业示例（支持 4P12D / 8P8D 全栈 / 12P4D，20-Job HCCL 端口零冲突）
# 示例 A：12P4D 长输入优化
P_COUNT=12 D_GROUP_COUNT=1 DECODE_NODES_PER_GROUP=4 GROUP_NAME=16n_12p4d \
  sbatch scripts/slurm/launch_16n_pd.sbatch

# 示例 B：8P8D 全栈（HiCache MLA TP-Dedup + EPLB-64 + Native MTP-3 + AgentX 32K）
P_COUNT=8 D_GROUP_COUNT=2 DECODE_NODES_PER_GROUP=4 \
  PREFILL_ENABLE_RADIX_CACHE=1 PREFILL_ENABLE_HICACHE=1 PREFILL_HICACHE_MLA_TP_DEDUP=1 \
  PREFILL_HICACHE_IO_BACKEND=kernel_ascend PREFILL_HICACHE_WRITE_POLICY=write_through_selective \
  DECODE_ENABLE_EPLB=1 DECODE_EP_REDUNDANT_EXPERTS=64 \
  SPEC_ALGO=EAGLE SPEC_NUM_STEPS=3 SPEC_EAGLE_TOPK=1 SPEC_NUM_DRAFT_TOKENS=4 \
  P2_ROUTER_PREFILL_POLICY=cache_aware P2_ROUTER_DECODE_POLICY=power_of_two P2_ROUTER_DISABLE_CB=1 \
  SKIP_AGENTX_FLAG="" GROUP_NAME=16n_8p8d_fullstack \
  sbatch scripts/slurm/launch_16n_pd.sbatch
```

### 5.2 本地离线验真与图表重绘（无需 NPU）

```bash
# 1. 运行全部 28 项单元测试与契约检查（补丁 hunk 精确校验、0002 环形对称预热、Strict OK 零回退与截尾审计、12P4D/6xEP32 端口隔离、稳态 Goodput、P3 75/78 步数归一）
python -m unittest discover -s tests -v

# 2. 脱离集群 NFS 生成可独立复现的合成 AgentX 32K DAG 轨迹
python scripts/bench/generate_synthetic_agentx.py --out workloads/synthetic-agentx-32k.jsonl --plays 5 --turns-per-play 80 --max-context 32764

# 3. 重新渲染 v1.0 核心图表
python scripts/analysis/plot_v1_hardened_charts.py --docs-dir docs/figures --results-dir results/figures
```

---

## 6. 仓库结构与下一步路线图

### 6.1 目录结构

```text
├── configs/                                         # 生产默认环境变量 (common.env) 与早期 4N 对照配置
├── docs/
│   ├── BENCHMARK_PROTOCOL.md                        # v1.0 压测规范、Poisson Goodput 口径与 fail-fast 红线
│   └── figures/                                     # fig1..fig13 高清展示图
├── patches/sglang/                                  # 3 份已验证上游 SGLang NPU 统一补丁 (0001 / 0002 / 0003)
├── scripts/
│   ├── prepare_patches.sh                           # 一键从容器/源码物化并校验 SGLang NPU 补丁
│   ├── slurm/                                       # 4N/8N/16N PD, Non-PD, 1N HiCache 回归与 P3 Profiler 编排
│   ├── gate/                                        # Enroot 容器封装、fail-fast 守卫、python_override 与 20-Job 端口隔离
│   ├── bench/                                       # 分词校准 Realistic 压测、Poisson QPS 扫描与离线 AgentX 生成器
│   ├── telemetry/                                   # L3 专家热点探针、L4 5s 遥测与 P3 全 64-Die Profiler 探针
│   └── analysis/                                    # 汇总审计、P3 75/78 层算子归因分析器与图表渲染器
├── tests/test_benchmark_suite.py                    # 28 项全流程回归与契约单测
└── results/
    ├── fair_pd_vs_nonpd_4n_8n.{md,csv}              # 同卡数 4N(64D) & 8N(128D) PD vs Non-PD 公平对照
    ├── stage4_16n_topology_sla_and_agentx409.{md,csv} # 16N 四臂受控对照、稳态 SLA 与全员 AgentX 409/409 终验
    ├── p3_ep64_operator_attribution.{md,json}       # 全 64-Die msprof 三臂算子归因与 RED0/RED64 因果对照
    ├── hicache_mtp_regression_1n.json               # TP4/8/16 21/21 byte-exact + 750B 真实语料回归
    ├── agentx_raw_audit/                            # 四臂完整 409/409 (194,545 tok) 脱敏逐请求审计 JSONL
    ├── s{1,2,2b,3,4}_16n_*_summary.json             # 16N 七轮原始脱敏汇总 JSON
    └── stage{1,2,3}_*.{md,csv,json}                 # 早期扩展基线、消融与离线饱和历史归档
```

### 6.2 下一阶段演进路线与待补真机闭环清单

- [x] **P0 16 机单变量对照 + 全员无截尾 `AgentX 409/409` + 逐请求留证（`#16009 / #16010 / #16011 / #15304`）**：`8P8D Clean` 在同配置同长度下完成三拓扑单变量对照，四臂全部跑完 `409/409` Strict OK（`194,545` output tokens，0 截断 0 空输出）并归档全部脱敏逐请求 JSONL。
- [x] **P1 稳态开环 SLA Goodput 闭环（`#16009 / #16011`）**：在 `dispatch_window_s ≈ 202–206 s ≥ 3×E2E_P50`（`N=220/330`）稳态开环压测下验证 `8P8D Clean` `0.853–0.880 req/s` 稳态容量，并捕获 `12P4D` 单 Decode 组稳态 TPOT 悬崖（`75.0%` 突发 → `0.3%` 稳态）。
- [x] **全套最新补丁（`0001 / 0002 / 0003`）真机回归闭环**：`#15444`（`0003` 21/21 byte-exact + 750B E2E）与 `#15808 / #15809`（`0001` 流级同步 + `0002` 对称环形 prewarm，64-Die 连续 8 轮 + 3 轮在线热迁移零挂死）全部通过。
- [x] **零冗余纯重排 Online EPLB（`REDUNDANT=0`）对照实证（`#15809`）**：三臂对照（`OFF / RED0 / RED64`）实证 `RED0` 零 `GroupedMatmul` 回归（`9.67 → 9.56 ms`）并拿走 `72%` DeepEP 通信收益（`-1.09 ms`），锁定 `+1.79 ms` 增量因果归属 `+64` 冗余专家扩展；后续可补充 HBM PMU 计数细拆内部微架构成分。
- [ ] **EP64 Decode TBO / SBO 计算通信重叠（#1 收益点）**：覆盖占 Decode 步长 **`21%–37%`** 的 `DeepEP Dispatch/Combine` 与 `TP/DP HCCL` 通信耗时。
- [ ] **无缓存长输入下的 MTP 退化治理**：探索按前缀命中率/输入长度路由分流（无缓存长输入走无 MTP 池，多轮 Agent 与长输出走 MTP 池）或 Decode-only Draft 初始化。
- [ ] **面向生产流量的动态 P/D 弹性池化**：基于 L2 `num_queue_reqs` / `prefill_inflight_queue_reqs` 实现细粒度 P/D 角色弹性扩缩容，打破静态配比边界。
