# Ascend 910C · 256-Die MoE Disaggregated Serving Architecture & Full-Stack Optimization

> **国产昇腾 910C（Ascend A3，双 Die 封装）16 机 256-Die（128 卡）超大规模 MoE PD 分离推理架构、底层系统攻关与全栈可观测平台**
> 面向 **GLM-5.3 W8A8**（750B / 78 层 / 75 MoE 层 / 256 路由专家 / 原生 1 层 MTP，比 DeepSeek-V3 61 层多 28% 串行层数）与 **AgentX 32K 多轮工作流**，从 4 机（64D）演进至 **16 机（256D / 128 卡）**，完整打通 **ACLGraph 静态图**、**MemFabric SDMA 零 OOM**、**64-Die Online EPLB 热重排**、**自研 `MLA TP-Dedup + HCCS Broadcast` HiCache**、**有界溢出前缀路由** 与 **Native MTP-3**，实现离线饱和峰值 **`4,258.9 output tok/s`**（`A3_2k1k c=768`, `768/768` 零截断，此时 `TTFT P50=43.12s / TPOT P50=118.9ms / SLA Goodput=0`；总吞吐 `12,777–16,174 total tok/s` = `100–126 tok/s/910C卡`）与 32K Agent 工作流在 **`8s/50ms` 生产 SLA** 下的 **`16.25×` Goodput** 跃升（`TTFT P50 14.69s → 1.24s`、`TPOT P50 49.5ms → 34.5ms`；上游 PR：[sglang#60754](https://github.com/sgl-project/sglang/pull/60754) · [#60808](https://github.com/sgl-project/sglang/pull/60808) · [#60873](https://github.com/sgl-project/sglang/pull/60873)）。

---

## 1. 系统架构与十级演进阶梯

### 1.1 256-Die 全栈 PD 分离架构与 L1–L4 观测闭环

```mermaid
flowchart LR
    Client["AgentX 32K DAG / 长上下文压测<br/>(BPE 1:1 校准 · Strict OK 验真)"] --> Router["SGLang Router<br/>Prefill: cache_aware (abs=2, rel=1.5)<br/>Decode: power_of_two · CB_DISABLE"]

    subgraph PrefillPool["Prefill 弹性池 (8× 或 12× 单机 TP16 / EP16)"]
        P1["P1 .. P8 / P12 (HBM 0.90)<br/>L1 Radix + L2 HiCache (MLA TP-Dedup)"]
        HR["Rank 0 独占锁页 Host RAM (36.7 GB)<br/>16-Die HCCS 广播 (3.61× D2H)"]
        P1 <-->|PCIe + HCCS| HR
    end

    subgraph KVFabric["Ascend MemFabric SDMA KV Plane"]
        SDMA["零拷贝跨机 KV 传输<br/>均值 0.48s–1.51s · 0 SDMA OOM"]
    end

    subgraph DecodePool["Decode 池化单元 (2× 4N EP64 或 1× 4N EP64)"]
        D0["Decode Group 0..1 (4N / 64D / DP4+DPA)<br/>Online EPLB-64 (chunk=1 热迁移 3.0s)<br/>ACLGraph (bs<=96) + Native MTP-3"]
    end

    Router --> P1
    P1 --> SDMA --> D0
    Router -.->|Bootstrap / Token Stream| D0

    subgraph Obs["L1–L4 全栈观测与护栏"]
        L1["L1: Strict OK / 分级 SLA Goodput"]
        L2["L2: 5s 队列 / KV% / Retraction / MTP Len"]
        L3["L3: 75×256 专家热点张量 (.pt) + EPLB 监控"]
        L4["L4: 5s NPU AICore / AIVector / HBM / BW"]
    end
```

### 1.2 从 `0.08 tok/s` 到 `4,258.9 tok/s` 的十级系统优化阶梯（全部真机实测）

| 演进阶段 | 核心架构 / 系统改造 | 关键指标跃升（实测） | 解决的系统瓶颈 |
| :--- | :--- | :--- | :--- |
| **Stage 0 → 1** | 启用 **ACLGraph 静态图捕获** + 多核持久化编译缓存 | Decode 吞吐 **`0.08 → 139+ tok/s`**（>1,700×） | 消除 Eager 模式下 910C 逐层下发与动态 shape 阻塞 |
| **Stage 2** | 穿透驱动层根治 **SDMA `halMemAlloc` OOM (`207001`)** | `KVTransferError` **`202 → 0`**，`SDMA_OOM = 0` | 精确 HBM 预算模型（`0.90 / 40960`）为 `device_id=0` 留足会话余量 |
| **Stage 3** | **同卡数 PD 分离 vs Non-PD 混部公平对照**（4 机 64D & 8 机 128D 严格同资源） | **同 4 机（64D）**：`AgentX 32K` **`3.37×`**（`23.0 → 77.4 tok/s`）、TPOT P99 降 **`29.6×`**（`1,466 → 49.6 ms`）<br>**同 8 机（128D）**：`AgentX 32K` **`3.14×`**（`34.1 → 107.0 tok/s`）、`8K/1K` 泊松 QPS 有效 SLA Goodput **`12.4×`**（`0.037 → 0.458 req/s`, `100%` 达标）、`8K/1K c=128` **`+23.7%`**、`16K/1K c=64` **`+17.6%`** | 消除 Chunked Prefill 抢占 Decode 与打断 NPU Graph（`95% → 100%`），Decode HBM 带宽利用率提升 `1.88×–2.26×`（详表见 [`fair_pd_vs_nonpd_4n_8n.md`](results/fair_pd_vs_nonpd_4n_8n.md)） |
| **Stage 4** | **大 EP 池化与 P:D 黄金配平**（`1×EP64` vs `2×EP32` vs `6P2D`） | 8 机同 128D 吞吐 **`2,037.5 tok/s`**<br>领先 `2×EP32` **+22.5%**、领先 `6P2D` **+95.1%** | 4 专家/Die 释放统一 262K 共享 KV 池，彻底清零驱逐（`retracted: 4/8 → 0`） |
| **Stage 5** | **256-Die 百卡水平扩展**（`H1 #14300` `8P+2×EP64`） | Weak Scaling **`1.97×–2.11×`（`98.5%–105.4%`）**<br>初步冲顶 **`3,387.1 tok/s`**（`c=384` 暴露控制面瓶颈） | 8P 共享池统计复用将同负载 TTFT 压低 **22%–31%** |
| **Stage 6** | **L3 专家热点画像（`#14310`）+ 64-Die Online EPLB 修复（`#14405`）** | 定位逐层 **`7.50×–12.30×`** 热点偏斜<br>修复 `chunk=32` 死锁 -> `Balancedness` **`2.69×`**, `2,357.6 tok/s` | 修复跨 4 机全员重排死锁（[`0001`](patches/sglang/0001-fix-npu-eplb-zerocopy-chunk1.patch) / [`0002`](patches/sglang/0002-npu-eplb-tp-prewarm.patch)），8 机 `c=256` `+4.7%` |
| **Stage 7** | **256-Die 饱和冲顶**（`H4b #14596`: EPLB-64 + `ulimit -n 65536` + `bs<=96`） | **离线饱和峰值 `A3 c=768` 达 `4,258.9 tok/s`（`768/768` 零截断）**<br>注：高并发饱和态 `TTFT 43.1s / TPOT 118.9ms`（`SLA Goodput=0`）；在线 SLA 上限需由 QPS 到达率扫描测定 | 解除 FD 限制与 batch 门限，零驱逐、零 KV 失败跑满 256 卡 |
| **Stage 8** | **自研 `MLA TP-Dedup + HCCS Broadcast` HiCache（`M4c #14454`）** | 8 机 AgentX 32K 命中 **`91.8%`**，`TTFT P50` **`16.39s → 0.988s`**<br>锁页 Host RAM **`16×`↓（`588 → 36.7 GB`）**，Goodput **`48.9×`** | 根除 16 卡重复锁页 DMA 争抢（SDMA `3,833ms → 54.8ms`），合入 [`0003`](patches/sglang/0003-npu-hicache-mla-tp-dedup-broadcast.patch) |
| **Stage 9** | **16 机全栈合龙：`H5 (#14642)` & `H6 + Native MTP-3 (#14670)`** | `H5`: 85.35% 命中，TTFT P50 **`1.24s`**，Goodput `0.162 req/s`<br>`H6`: **AgentX `152.43 tok/s` (`+30.7%`)，TPOT `34.5ms`**<br>**`4k/4k c=48` 达 `1,505.2 tok/s` @ TPOT `25.3ms` (`len=3.924`)** | `cache_aware(abs=2, rel=1.5)` + `M4c` + `EPLB-64` + `MTP-3` 全量跑通 16 机高并发 32K 工作流与长推理输出 |
| **Stage 10** | **Prefill 并行 A/B（`#14620`）& 16 机 P:D 配比边界（`H7 #14671`）** | 实证保留 `TP16+EP16`（`DP2+TP8` 因 `2.00 GB` DeepEP OOM 退出）<br>`12P+1×EP64` 在 `16k/1k` 领先 `8P8D` **`+11.9%..+44.5%`** | 精准划定 **Prefill-bound (`12P4D`)** 与 **Decode-bound (`8P8D`)** 的生产拓扑切换阈值 |

> **完整数据与自动化报告**：
> - 同卡数 4N（64D）& 8N（128D）PD vs Non-PD 公平对照与 QPS SLA 曲线：**[results/fair_pd_vs_nonpd_4n_8n.md](results/fair_pd_vs_nonpd_4n_8n.md)**（[`.csv`](results/fair_pd_vs_nonpd_4n_8n.csv)）
> - HiCache MLA TP-Dedup（`TP4/TP8/TP16` 21/21 byte-exact + 零泄漏 + 750B 真实语料 MTP-3 与 `32,766` 边界实测）：**[results/hicache_mtp_regression_1n.json](results/hicache_mtp_regression_1n.json)**
> - Day 1 全量 77 阶段明细与 4 张汇总表：**[results/stage1_scaling_baseline.md](results/stage1_scaling_baseline.md)**（[`.csv`](results/stage1_scaling_baseline.csv) / [`.json`](results/stage1_scaling_baseline.json)）
> - Day 2 白天 EPLB-64 + HiCache 六路消融 + MTP-3：**[results/stage2_eplb_hicache_mtp.md](results/stage2_eplb_hicache_mtp.md)**（[`.json`](results/stage2_eplb_hicache_mtp.json)）
> - Day 3 16 机最终全栈（`14596 / 14642 / 14670 / 14671`）：**[results/stage3_256die_fullstack.md](results/stage3_256die_fullstack.md)**（[`.csv`](results/stage3_256die_fullstack.csv) / [`.json`](results/stage3_256die_fullstack.json)）
> - 1 机 Prefill A/B (`#14620`) & L3 专家热点原始统计 (`#14310`)：**[prefill_parallelism_ab.json](results/prefill_parallelism_ab.json)** · **[l3_ep_hotspot_profile.json](results/l3_ep_hotspot_profile.json)**

---

## 2. 核心工程攻关与深度机制拆解（Engineering Deep Dives）

### Deep Dive 1：百卡扩展性、`4,258.9 tok/s` 冲顶与 `12P+1×EP64` P:D 配比边界

![16 机 EPLB-64 峰值冲顶与 12P4D vs 8P8D P:D 配比对比](docs/figures/fig7_16n_peak_and_pd_ratio.png)
![百卡级扩展性与吞吐-延迟帕累托前沿](docs/figures/fig1_scaling_pareto.png)

- **等单副本负载（Weak Scaling）、`ulimit -n=1024` 破案与 `c=768` 无报错登顶**：
  - 早期 `H1 (#14300)` 在 `A3_2k1k c=256` 达到 `3,132.8 tok/s`（相对 8 机 `c=128` `1,486.2 tok/s` 达 **`2.11× = 105.4%` 超线性**，共享 8P 池将 TTFT P50 压低 `22.2%`），但 `c=384` 时触发 Router 熔断停在 `335/384`（`3,387.1 tok/s`）。
  - 实测 `H4 (#14579)` 关熔断后，在 `A3_2k1k c=384` 与 `A1_8k1k c=384` 仍双双精准卡在 **`344/384`**（余下报 HTTP 502）：根因定位为单点 `sglang_router` 默认软限制 **`ulimit -n = 1024`**，PD 分离下每条在飞请求同时占用 **3 个 TCP socket**（Client→Router / Router→Prefill / Router→Decode），物理上限正好锁定在 **`1024 ÷ 3 ≈ 341`** 并发，导致 Decode 最高只喂到 `bs=57`。
  - 提升至 **`ulimit -n 65536`** 并合入 **Online EPLB-64 + `bs<=96`** 后，`H4b (#14596)` 在 `A3_2k1k` 从 `c=384` 到 `c=768` 连续四档 **`100%` Strict OK**：`3,614.2 (c=384) → 4,016.5 (c=512) → 4,172.2 (c=640) → 4,258.88 output tok/s (c=768)`，Decode `Max Retracted = 0`、`KVTransferError = 0`、`NPU Graph = 100%`、`A1_8k1k c=384` 达 `1,797.11 output tok/s`。
  - **910C 双 Die 单卡对齐口径**：910C 为双芯封装（1 卡 = 2 Dies，16 机 = 128 卡 = 256 Dies）。按业界常用 Total TPS（输入+输出）口径，`H4b` 在 `A3 c=768` 达 **`12,777 total tok/s`（`100 tok/s/910C卡`）**、在 `A1 c=384` 达 **`16,174 total tok/s`（`126 tok/s/910C卡`）**；按纯 Decode 稳态峰值（扣除 Batch Drain 首尾排空损耗，单 DP `bs=80–84` 达 `948–972 tok/s`），Decode 侧稳态达 **`~118 output tok/s/Decode卡`**（考虑到 GLM-5.3 为 78 层，等效 61 层 DeepSeek-V3 约 **`~151 tok/s/Decode卡`**，已贴近 910C Roofline 带宽上限）。
- **16 机 P:D 配比边界实测（`12P+1×EP64 #14671` vs `8P+2×EP64 #14300/#14642`）**：
  - **Prefill-bound 区间（长输入 / 中低并发）`12P` 绝对占优**：`W_warmup c=128` 吞吐 `1,808.8 tok/s`、TTFT P50 从 `14.73s` 骤降至 **`4.56s`（3.23× 提速）**；`L1_16k1k c=32/64/128` 吞吐达到 **`480.1 (+44.5%) / 536.9 (+11.9%) / 692.6 (+22.2%) tok/s`**，TTFT P50 分别压降 `57.0% / 37.4% / 15.6%`；`A1_8k1k c=64` 达 **`904.1 tok/s`（`+16.3%`）**。
  - **Decode-bound 区间（高并发 `c>=128`）`2×EP64` 胜出**：当并发推至 `A1_8k1k c=128 / 256` 时，单 `EP64` Decode（64 Dies vs 128 Dies）KV 槽位打满至 `100.0%`（`Max Retracted = 1`），吞吐收窄至 `1,025.0 / 1,296.1 tok/s`（低于 `8P+2×EP64` 的 `1,264.6 / 1,654.5 tok/s`），为动态 P:D 池调度提供精确切换判据。

---

### Deep Dive 2：1 机 Prefill 并行 A/B 裁决（`#14620`）& 8 机 Decode 容量动力学

![1 机 Prefill TP16+EP16 vs DP2+TP8+EP16 HBM 与吞吐对比](docs/figures/fig8_prefill_dp2_vs_tp16_1n.png)
![8 机同卡数三架构对决](docs/figures/fig2_8n_arch_comparison.png)

- **Prefill 并行度 A/B 裁决（`Job #14620`, `npu23`）**：
  - **`Arm A (TP16 + EP16)`**：权重仅占 `47.97 GB/die`，剩余 `12.78–13.10 GB` HBM（分配 `40,960` KV `4.20 GB`），在 `2k_c16`、`8k_c1..c16`、`16k_c1..c8` **8/8 全部 100% 通过**，单机峰值输入吞吐 **`2,414.09 tok/s`**（`8k_c8`）。
  - **`Arm B (DP2 + attn_TP8 + EP16)`**：注意力层从 TP16 退化为 TP8 双副本使权重增至 **`49.12 GB`（`+1.15 GB/die`）**，分配 KV 后仅剩 **`available_gpu_mem=7.42 GB`**；启动 `/health` 阶段 DeepEP `aclnnNotifyDispatch` 调用 `HcclAllocComResourceByTiling` 申请 **`2,148,532,224 B`（`2.00 GB`）** 通信缓冲时立即触发 `Memory_Allocation_Failure(EL0004) / runtime=207001`。实测结论：**Prefill 必须保留 `TP16 + EP16`**。
- **8 机同卡数 Decode 拓扑选择（`1×EP64` vs `2×EP32` vs `6P2D`）**：`4P+1×EP64 (#14292)` 在 `A3 c=256` 达 **`2,037.5 tok/s`**（`retracted=0`, `KV=94%`），分别领先 `2×EP32 (#14296)` **+22.5%**（`retracted=4`）和 `6P2D (#14304)` **+95.1%**（`retracted=8`）。

---

### Deep Dive 3：穿透 L4 → L3 发现 `7.50×–12.30×` 逐层木桶 & 64-Die Online EPLB 修复

![L3 专家热点与负载偏斜画像](docs/figures/fig6_ep_hotspot.png)
![8 机日间 EPLB-64 / M4c HiCache / MTP-3 消融](docs/figures/fig10_daytime_eplb_hicache_ablation.png)

- **L3 专家热点张量实证（`Job #14310`）**：`1×EP64` 在 `AICore` 峰值 `100%` 时 64 卡均值仅 `58–61.5%`。采集 `1000 passes × 75 MoE layers × 256 experts`（`38.4M` 次路由）发现：虽然跨 75 层累计总负载 `Max/Mean` 仅 `1.37×`，但 DeepEP All2All 是**逐层独立同步屏障**，实测 **逐层 EP Rank `Max/Mean` 均值高达 `7.50×`（Layer 30 达 `12.30×`）**，单专家最高达 `32.00×`（`L5-E247`）。
- **64-Die 在线动态 EPLB 修复与收益（`#14382 / #14383 / #14405`）**：
  - 定位上游 `batch_chunk_size=32` 在 64-Die 跨 4 机重排时于 Layer 0 立即死锁（退出码 `124`），提出 **chunk=1 + per-chunk `torch.npu.synchronize()` + 64-Die `tp_prewarm`**（[`0001`](patches/sglang/0001-fix-npu-eplb-zerocopy-chunk1.patch) / [`0002`](patches/sglang/0002-npu-eplb-tp-prewarm.patch)），使 5 层微基准迁移耗时压至 **`0.528s`**（稳态 `21–26 ms/layer`，100% 字节校验通过）。
  - 8 机服务实测 `Expert Balancedness` 从 `0.208` 提升至 **`0.559`（`2.69×`）**，75 层全量热迁移稳态仅 **`3.04–3.46s`**、`0` 死锁，`A3 c=256` 吞吐提升 `+4.7%`（`2,133.1 tok/s`）、`c=384` 冲至 `2,357.6 tok/s`。

---

### Deep Dive 4 & 5：`MLA TP-Dedup` 破局 910C HiCache & 16 机全栈 `AgentX 32K` + Native MTP-3

![16 机 AgentX 32K 四代演进与 H6 4k/4k 长推理扩展](docs/figures/fig9_16n_agentx_progression_and_mtp3.png)
![MTP 真实收益边界与高并发反转拐点](docs/figures/fig3_mtp_boundary.png)

- **`MLA TP-Dedup + HCCS Broadcast` 根治 16× 锁页内存灾难（补丁 `0003`）**：
  - `14422`（`npu06`）16 卡微基准证伪“PCIe 慢”假说（实测并发 PCIe 带宽 `265 GB/s`），确认真凶为上游 `MLATokenToKVPoolHost` 在 16 张 TP 卡上重复申请 16 份完全相同的锁页 Host RAM（`r=8` 占 **`588 GB`**）引发 DMA 争抢，将 P→D SDMA 拖垮 `70×`（`3,833.1 ms`）。
  - 自研补丁 [`0003`](patches/sglang/0003-npu-hicache-mla-tp-dedup-broadcast.patch) 令 **Rank 0 独占锁页 Host KV（`36.7 GB`，直降 `16×`）**、复用 `attn_tp.device_group` 执行 **16-Die HCCS Broadcast（D2H 提速 `3.61×`：`312.2 → 86.5 ms`）**，并展平 `(layers, pool_pages)` 至 `dim=0` 原地拷贝避免 5-D 转置 OOM。在 8 机 `M4c (#14454)` 上实现 **`91.8%` 命中**、`TTFT P50 = 0.988s`（`16.6×`）、SLA Goodput **`48.9×`**。
- **16 机 `AgentX 32K` 四代演进（`H1 → H2 → H5 → H6`, `max_workers=64`）**：
  - **`H1 (#14300)`**（RR, 无缓存）：`TTFT P50 = 14.69s`, `TPOT P50 = 46.2ms`, `SLA Goodput (8s/50ms) = 0.012 req/s`
  - **`H2 (#14301)`**（L1 Radix, `abs=64`）：`27.26%` 命中，`Goodput = 0.057 req/s`（`4.75×`），但默认 `abs=64` 致 `TTFT P99 = 46.78s`
  - **`H5 (#14642)`**（`M4c` HiCache + `abs=2, rel=1.5` + `DISABLE_CB=1` + EPLB-64）：**`85.35%` 命中**，`395/396` Strict OK，`TTFT P50 = 1.24s`（`P99 = 16.81s` 压平 `2.78×`），**`Goodput = 0.162 req/s`（`13.5×` vs H1）**
  - **`H6 (#14670)`**（`H5` + **Native MTP-3** `steps=3, topk=1, draft=4`）：全部 409 条请求 20.96 min 跑完（`399/409` Strict OK、`0` 截断；**10 条边界失败已定位根因并实测修复**：SGLang 在 MTP 下扣除 `num_reserved_tokens=4`，导致 `--context-length 32768` 拦截全部 `input+output ∈ {32765, 32766}` 请求，已通过 `PD_CONTEXT_LENGTH=33024` 与客户端 SSE 错误透传根治，并在 750B `Job #14703` 上实测 `32,766` 边界 **2/2 通过**），**吞吐再涨 `+30.7%` 达 `152.43 tok/s`**、**`TPOT P50` 压至 `34.5 ms`（`-30.3%`）**、**`Goodput = 0.195 req/s`（`16.25×` vs H1，统一 `8s/50ms` 门槛）**、`84.80%` 命中。
  - **HiCache + MTP 全矩阵真机回归（`Job #14703`）**：`TP4 / TP8 / TP16` **21/21 byte-exact**（Rank 0 独占 `2.249 GB` 主 KV + `28.84 MB` Draft KV，其余 rank `0 B`，零 Host/HBM 泄漏 `stress_vmpin_delta_mb=0.0`），750B 实测 L2 驱逐重载提速 `1.99×`，真实多领域非重复语料下 MTP-3 实测 **`mean spec_accept_length = 2.52`（`1.92–3.05`，真实加速 `~2.0×`）**。
  - *口径与已知边界注*：
    1. 冻结工作负载 `agentx-32k-selected-5plays.jsonl` 为**真实生产请求形状/DAG 回放**（非原始对话文本，仅含 5 条多轮串行会话链、484 条父子依赖边、单条 13,727-token 长尾回复），受 Amdahl 定律与关键路径单流延迟约束，Decode HBM 带宽均值仅 `8.0%`，核心指标为 **TTFT（`14.69s → 1.24s`）、单流 TPOT（`49.5ms → 34.5ms`）与 SLA Goodput（`16.25×`）**；
    2. `H6 (#14670)` 的 `A5_4k4k`（`c=16/32/48`：`499.3 → 963.7 → 1,505.2 tok/s`，`TPOT P50=25.3ms`）实测 `spec_accept_length = 3.887–3.924`（`spec_accept_rate = 96.3%–97.5%`，公式 `accept_len = completion_tokens / verify_ct`、`accept_rate = accepted_drafts / proposed_drafts`）。事后抽检 `text_preview` 发现，随机无语义词表输入在 `ignore_eos=True` 下会诱发两词复读循环，抬高 MTP 接受率；已在 `run_2p2d_suite.py` 新增 `--corpus-mode realistic/dir` 多领域自然语言/代码/数学语料与 `--rate-spec` QPS 到达速率扫描，用于下一轮真实语料与 SLA 上限复测；
    3. `Strict OK` 仅验证输出完整性（`output_tokens_actual >= expected - 1`），不等同于模型语义正确性；8 机消融曾采用 `2s/100ms` 门槛而 16 机采用 `8s/50ms` 门槛，两者 Goodput 倍数不可直接跨阈值横向比较（新版 `summarize_runs.py` 已统一固化 `2s/50ms` 与 `8s/50ms` 双列）。

<details>
<summary>点击展开其余 2 张专项技术图（AgentX 32K 生产路由 & Non-PD 对照 / L4 Decode NPU 硬件画像）</summary>

![AgentX 32K 生产路由与 Non-PD 对照闭环](docs/figures/fig4_agentx_radix_and_nonpd.png)
![L4 Decode NPU 硬件画像](docs/figures/fig5_l4_hardware_profile.png)

</details>

---

## 3. 昇腾 910C 底层稳定性与可复现工程沉淀

1. **上游 PR 与 SGLang NPU 补丁集（`patches/sglang/`）**：
   - **[PR #60754](https://github.com/sgl-project/sglang/pull/60754)**：EPLB 参数配置 fail-fast 校验（拦截 `eplb_rebalance_num_iterations < expert_distribution_recorder_buffer_size` 引发的静默崩溃）
   - **[PR #60808](https://github.com/sgl-project/sglang/pull/60808)** · [`0001-fix-npu-eplb-zerocopy-chunk1.patch`](patches/sglang/0001-fix-npu-eplb-zerocopy-chunk1.patch)：`batch_chunk_size=1` + per-chunk `torch.npu.synchronize()` 消除 64-Die Ascend HCCL P2P 重排死锁
   - [`0002-npu-eplb-tp-prewarm.patch`](patches/sglang/0002-npu-eplb-tp-prewarm.patch)：集群启动阶段 64-Die `tp_prewarm` 消除首次跨机通信阻塞
   - **[PR #60873](https://github.com/sgl-project/sglang/pull/60873)** · [`0003-npu-hicache-mla-tp-dedup-broadcast.patch`](patches/sglang/0003-npu-hicache-mla-tp-dedup-broadcast.patch)：Rank 0 独占锁页 Host KV + 复用 `attn_tp` HCCS 广播 + MTP 1 层 `PACKED` draft buffer 支持（已合入 L3 存储门禁与跨 rank 一致性单测）
2. **MemFabric SDMA OOM（`207001`）与集群基础设施加固**：
   - 建立精确 HBM 账本与毒节点隔离（`--exclude=npu02`）；在 `launch_16n_pd.sbatch` 固化 `ulimit -n 65536` 与动态端口偏移 `PORT_OFF=$((SLURM_JOB_ID % 1000))`；在 `run_prefill_multi_node.py` / `run_decode_group_node.py` 修复 `HCCL_IF_BASE_PORT = 42000 + (job%20)*1000 + offset` 保证 20 个连续作业零端口冲突。
3. **BPE 1:1 非重复语料校准与 Strict OK 验真**：
   - 基于 `/models/GLM-5.3-w8a8/tokenizer.json` 生成严格等 token 长度无重复词表，杜绝重复文本带来的假 MTP 接受率；所有阶段强制校核 `output_tokens_actual >= expected - 1` 与 `KVTransferError` / `retracted_reqs`。

---

## 4. 目录结构与本地测试验真

```text
├── docs/BENCHMARK_PROTOCOL.md                  # 百卡执行方案与验真护栏
├── patches/sglang/                             # 3 项已验证上游 SGLang NPU 补丁
├── scripts/
│   ├── slurm/                                  # 全拓扑 Slurm 编排 (含 16N / 1N Prefill A/B / L3 热点 / EPLB / HiCache)
│   ├── gate/                                   # Enroot 容器封装、多 P/D/Non-PD 角色与 HCCL 20-Job 隔离
│   ├── bench/                                  # BPE 1:1 校准压测套件 (A1 / A3 / A5 4k4k / L1 16k1k / AgentX 32K)
│   ├── telemetry/                              # L3 专家热点探针、L4 NPU 5s 硬件遥测与算子 Trace
│   └── analysis/                               # summarize_runs.py / plot_overnight_charts.py / plot_16n_fullstack_charts.py
├── tests/test_benchmark_suite.py             # 全流程回归单测 (端口隔离 / ulimit / BPE 校准 / 汇总 / 图表渲染)
├── docs/figures/                               # fig1..fig10 高清展示图
└── results/
    ├── stage1_scaling_baseline.{md,csv,json}# Day 1 全量 77 阶段明细
    ├── stage2_eplb_hicache_mtp.{md,json} # Day 2 EPLB-64 & HiCache M4c & MTP-3 消融
    ├── stage3_256die_fullstack.{md,csv,json}    # Day 3 16 机全栈 (14596 / 14642 / 14670 / 14671)
    ├── prefill_parallelism_ab.json               # 1 机 Prefill TP16 vs DP2+TP8 裁决数据
    └── l3_ep_hotspot_profile.json                   # 38.4M 次路由 L3 75 层×256 专家热点统计
```

### 运行回归单测、生成合成 Trace 与重新生成图表

```bash
python -m unittest discover -s tests -v
# 脱离集群 NFS 生成可独立复现的合成 AgentX 32K DAG 轨迹：
python scripts/bench/generate_synthetic_agentx.py --out workloads/synthetic-agentx-32k.jsonl --plays 5 --turns-per-play 80 --max-context 32764
python scripts/analysis/plot_overnight_charts.py --docs-dir docs/figures
python scripts/analysis/plot_ep_hotspot.py --docs-out docs/figures/fig6_ep_hotspot.png
python scripts/analysis/plot_16n_fullstack_charts.py --docs-dir docs/figures
```
