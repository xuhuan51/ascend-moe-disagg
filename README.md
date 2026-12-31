# Ascend 910C 上 GLM-5.3 750B 的 PD 分离推理优化（16 机 / 128 卡）

在 16 台昇腾 910C（128 卡 / 256 Die）上，用 SGLang 部署 GLM-5.3 W8A8（750B MoE），完成 PD 分离、跨机大 EP、Online EPLB、HiCache 和 MTP 的打通、调优与对照测试，并把其中 3 个问题修复整理成上游 SGLang PR。

## 30 秒摘要

- **做了什么**：把 910C 上的 PD 分离部署从 4 机扩到 16 机；修复了 64-Die EPLB 热迁移死锁和 HiCache 多卡重复锁页两个问题；用 msprof 对 64 Die 做了算子级归因，量化了冗余专家的收益和代价。
- **主要结果**：
  - 同卡数下，PD 分离相对混部，在 8K/1K、1.0 qps、SLA 8s/50ms 条件下 Goodput 提升 12.4×（SLA 达标率 100% vs <10%）。
  - 16 机 8P8D 拓扑，8K/1K、并发 256 下吞吐 1,445 tok/s；叠加 HiCache + EPLB + MTP 后，32K 多轮 Agent 负载吞吐 1.99×（86.4 → 172.0 tok/s），TTFT P50 降低 11.0×。
  - HiCache 改为 Rank 0 独占锁页 + HCCS 广播后，Host 锁页内存从 588 GB 降到 36.7 GB（16×），D2H 提速 3.61×。
- **上游 PR**：SGLang [#60873](https://github.com/sgl-project/sglang/pull/60873)、[#60808](https://github.com/sgl-project/sglang/pull/60808)、[#60754](https://github.com/sgl-project/sglang/pull/60754)，目前均在 Review 中。
- **离线验证**（无需 NPU）：`python -m unittest discover -s tests -v`（28 项测试）。

## 结果总览

| 方向 | 关键结果 | 详细报告 |
| :--- | :--- | :--- |
| 同卡数 PD vs 混部（4 机 / 8 机） | 8K/1K 1.0 qps 下 SLA Goodput 12.4×；32K Agent 吞吐 3.14–3.37× | [fair_pd_vs_nonpd_4n_8n.md](results/fair_pd_vs_nonpd_4n_8n.md) |
| 16 机三种拓扑对照 + 稳态 SLA | 8P8D 在所有饱和测试点吞吐最高；12P4D 短突发看似 75% 达标，稳态下跌到 0.3% | [stage4_16n_topology_sla_and_agentx409.md](results/stage4_16n_topology_sla_and_agentx409.md) |
| 64-Die msprof 算子归因 | 零冗余重排拿到冗余方案 72% 的通信收益，且 GroupedMatmul 不回退；+64 冗余专家使 GroupedMatmul 增加 18.5%，抵消 85% 通信收益 | [p3_ep64_operator_attribution.md](results/p3_ep64_operator_attribution.md) |
| HiCache MLA 去重 | 锁页内存 16×↓，D2H 3.61×↑；TP4/8/16 共 21/21 项逐字节一致，无内存泄漏 | [hicache_mtp_regression_1n.json](results/hicache_mtp_regression_1n.json) |

## 1. 实验环境

| 项目 | 配置 |
| :--- | :--- |
| 硬件 | 16 × Ascend 910C（每节点 16 Die，共 256 Die / 128 卡）；机内 HCCS，跨机 RoCE/SDMA |
| 模型 | GLM-5.3 W8A8：750B，78 层（75 层 MoE），256 路由专家，1 层原生 MTP |
| 软件 | SGLang 0.5.20.dev388 + CANN 9.0 + MemFabric SDMA，叠加 3 个自研补丁（0001 / 0002 / 0003） |
| Prefill | 单机 TP16 + EP16（DP2 会 OOM，见 2.4） |
| Decode | 4 机一组：TP64 / DP4 / EP64 + DP Attention；ACLGraph bs ∈ {16, 32, 64} |
| MTP 约束 | ctx=33024，PREFILL_MAX_TOTAL_TOKENS=34816，HBM 利用率 0.88 |

```mermaid
flowchart LR
    Client["压测客户端: 8K/16K/4K4K 泊松 + 32K 多轮 Agent"] --> Router["SGLang Router: Prefill cache_aware / Decode power_of_two"]
    subgraph PrefillPool["Prefill 池: 4/8/12 台, 每台 TP16 EP16"]
        P1["Prefill 实例: Radix Cache + HiCache"]
        HR["Host KV: Rank 0 独占锁页 + HCCS 广播"]
        P1 <--> HR
    end
    subgraph DecodePool["Decode 池: 1-3 组, 每组 4 机 EP64"]
        D0["Decode 组: Online EPLB + ACLGraph + MTP-3"]
    end
    Router --> P1
    P1 -->|"MemFabric SDMA 跨机 KV 传输"| D0
    Router -.-> D0
```

## 2. 主要工作

### 2.1 同卡数 PD 分离 vs 混部

![同卡数 PD vs Non-PD 对照](docs/figures/fig11_fair_pd_vs_nonpd_4n_8n.png)

- **问题**：8 机混部（2 × EP64）比 8 机 PD 分离多一倍 Decode 资源，为什么在生产 SLA 下反而更差？
- **原因**：混部时 Chunked Prefill 会打断 Decode，NPU Graph 命中率从 100% 降到 95%，Decode HBM 带宽利用率从 13.7% 降到 7.3%，TPOT P50 升到 72–74 ms，超过 50 ms 的 SLA 线。
- **结果**：8 机 PD（4P + 1 × EP64）TPOT P99 稳定在 47.9 ms，8K/1K 1.0 qps 下 SLA 100% 达标（Goodput 12.4×）；32K Agent 负载吞吐 3.14×（8 机）/ 3.37×（4 机）。

### 2.2 16 机拓扑选型与稳态 SLA

![16 机拓扑对照](docs/figures/fig12_16n_topology_sla_goodput.png)

在相同配置、相同输入长度下，对比 4P12D、8P8D、12P4D 三种拓扑，再在 8P8D 上叠加全部优化：

| 场景 | 推荐配置 | 结果 | 原因与边界 |
| :--- | :--- | :--- | :--- |
| 通用长输入（8K/1K、16K/1K、4K/4K） | 8P8D（8P + 2 × EP64） | 8K/1K c=256 吞吐 1,445 tok/s，比 12P4D 高 10.5%；稳态 1.0 qps SLA 82.7% | 两个 Decode 组能承受稳态批大小 |
| 低 QPS 超长输入、短突发 | 12P4D | 16K/1K 0.5 qps TTFT P50 7.15 s | 只有一个 Decode 组，稳态 1.5 qps 时超过 bs=64 图边界，TPOT 升到 57.6 ms，SLA 跌到 0.3% |
| 多轮前缀复用 Agent、长输出 | 8P8D + HiCache + EPLB + MTP-3 | 32K Agent 172.0 tok/s（无优化 8P8D 为 86.4），TTFT P50 1.32 s（11.0×↓），Goodput 5.26× | HiCache 消除多轮重复 Prefill，MTP 降低 TPOT |

一个值得注意的发现：12P4D 在短突发测试下 SLA 达标率 75%，但把发压窗口拉长到 E2E 的 3 倍以上做稳态测试后，只剩 0.3%。只做短突发测试会严重高估容量。

早期饱和数据（含 2K/1K 离线极限 4,259 tok/s）见 [stage3_256die_fullstack.md](results/stage3_256die_fullstack.md)。

### 2.3 EPLB 热迁移死锁修复与 64-Die 算子归因

![64-Die 算子归因](docs/figures/fig13_ep64_operator_attribution_eplb_tax.png)

**死锁修复**

- 专家热点采样（1000 次前向 × 75 层 × 256 专家）显示，各层 EP Rank 负载偏斜达 7.5–12.3×，需要 Online EPLB。
- 跨 4 机做 64-Die 专家热迁移时出现 HCCL P2P 死锁。修复方法：
  - [0001](patches/sglang/0001-fix-npu-eplb-zerocopy-chunk1.patch)：P2P 传输按 chunk=1 分块，每块后做流级同步；
  - [0002](patches/sglang/0002-npu-eplb-tp-prewarm.patch)：启动时在 TP 组上按对称环形偏移预热 P2P 连接。
- 结果：连续 8 轮、75 层全量热迁移无挂死，单轮耗时 2.7–2.9 s。

**算子归因（全 64 Die msprof）**

- bs=16/DP 时，GroupedMatmul 只占 Kernel 总耗时的 9.1%，EPLB 的理论收益上限只有 0.6–1.8%（阿姆达尔定律）。
- bs=64/DP 时做三组对照（不开 EPLB / 零冗余重排 RED0 / 64 个冗余专家 RED64）：
  - RED0：负载均衡度 0.258 → 0.426，DeepEP 耗时降 1.09 ms（-11.9%，相当于 RED64 通信收益的 72%），GroupedMatmul 没有回退；
  - RED64：均衡度提升到 0.556，通信降 2.11 ms；但由于 SGLang 要求物理专家数能被 EP 整除，最少要加 64 个冗余专家，GroupedMatmul 增加 1.79 ms（+18.5%），抵消了 85% 的通信收益。
- 结论：在这个配置下，零冗余重排的性价比更高。下一步方向是只复制 Top 8–16 的超级热点专家。

### 2.4 HiCache 多卡重复锁页修复（PR #60873）

- **现象**：开启 HiCache 后，P→D 的 SDMA 传输慢了 70×（3,833 ms）。
- **排查**：先测了 16 Die 并发 PCIe 带宽（265 GB/s），排除"PCIe 慢"；定位到上游 `MLATokenToKVPoolHost` 在 16 张 TP 卡上各自锁页一份相同的 Host KV，共 588 GB，引起 OS 和 DMA 争抢。
- **修复**（[0003](patches/sglang/0003-npu-hicache-mla-tp-dedup-broadcast.patch)）：
  - 只由 Rank 0 锁页 Host KV（36.7 GB），其他卡通过 attn_tp 组 HCCS 分块广播获取，D2H 提速 3.61×；
  - 把布局展平为 (layers, pool_pages)，规避 torch_npu 在非 dim=0 上 `index_copy_` 产生的 3.2 GB 转置拷贝 OOM；
  - 支持 MTP draft 层的 KV buffer，启动时预分配 staging buffer。
- **验证**：TP4 / TP8 / TP16 共 21 项逐字节一致，锁页内存和 HBM 无泄漏；750B 真实语料下 L2 重载提速 1.99×，MTP-3 平均接受长度 2.52。

另外做了 1 机 Prefill 并行方式对照：TP16 + EP16 8/8 通过；DP2 + attn_TP8 + EP16 因每 Die 权重多 1.15 GB，DeepEP 通信缓冲分配失败 OOM。因此 750B 在 910C 上 Prefill 需要用 TP16 + EP16。

<details>
<summary>早期阶段图表（扩展性、8 机架构对照、专家热点、Prefill A/B、NPU 硬件画像、消融）</summary>

![扩展性与帕累托前沿](docs/figures/fig1_scaling_pareto.png)
![8 机三架构对照](docs/figures/fig2_8n_arch_comparison.png)
![专家热点与负载偏斜](docs/figures/fig6_ep_hotspot.png)
![1 机 Prefill 并行方式对照](docs/figures/fig8_prefill_dp2_vs_tp16_1n.png)
![Decode NPU 硬件画像](docs/figures/fig5_l4_hardware_profile.png)
![EPLB 与 HiCache 消融](docs/figures/fig10_daytime_eplb_hicache_ablation.png)

</details>

## 3. 上游 PR 与补丁

| PR / 补丁 | 修改文件 | 内容 | 状态 |
| :--- | :--- | :--- | :--- |
| [#60873](https://github.com/sgl-project/sglang/pull/60873) / [0003](patches/sglang/0003-npu-hicache-mla-tp-dedup-broadcast.patch) | `srt/mem_cache/pool_host/mla.py` | HiCache MLA Host KV 多卡去重 + HCCS 广播 | Open，Review 中 |
| [#60808](https://github.com/sgl-project/sglang/pull/60808) / [0001](patches/sglang/0001-fix-npu-eplb-zerocopy-chunk1.patch) | `srt/eplb/expert_location_updater.py` | 昇腾 HCCL 下 EPLB P2P 默认 chunk=1 + 每块同步，修复热迁移死锁 | Open，Review 中 |
| [0002](patches/sglang/0002-npu-eplb-tp-prewarm.patch) | `srt/eplb/eplb_manager.py` | 启动时对称环形预热 HCCL P2P，兼容 ACLGraph | 仅补丁，未提 PR |
| [#60754](https://github.com/sgl-project/sglang/pull/60754) | EPLB 配置校验 | rebalance 迭代数小于 recorder buffer 时启动即报错，避免长时间运行后才失败 | 见 PR 页面 |

## 4. 测试方法与已知局限

完整口径见 [docs/BENCHMARK_PROTOCOL.md](docs/BENCHMARK_PROTOCOL.md)。

1. **只统计完整输出的请求**：每条请求校验实际输出长度不少于预期减 1，HTTP 200 但输出为空或被截断的不计入成功。32K Agent 四组测试均为 409/409 条完整输出，逐请求日志脱敏后放在 [results/agentx_raw_audit/](results/agentx_raw_audit/)。
2. **区分短突发和稳态**：发压窗口不少于 3 × E2E P50 才标记为稳态结果，2.2 节的 12P4D 就是短突发高估容量的例子。
3. **单变量对照**：三种拓扑使用相同配置和输入长度；全栈优化的收益在同一拓扑（8P8D）上单独剥离。早期两组测试的合成语料比校准语料长 17.4%，已在报告中注明，脚本也已修正。
4. **msprof 归因的局限**：Kernel 耗时总和受多流重叠影响，不等于实际 Decode Step 耗时；RED64 的 1.79 ms 增量中，HBM 访存和算子调度各占多少，还需要 PMU 计数进一步拆分。
5. **负载局限**：测试负载是合成泊松流和一份固定的 Agent 轨迹，不是线上真实流量。

## 5. 复现

### 5.1 集群运行（Ascend 910C + Slurm + Enroot）

```bash
# 1. 从容器或源码准备 3 个 SGLang NPU 补丁（缺失时启动脚本会直接报错退出）
bash scripts/prepare_patches.sh --container sglang-ascend

# 2. 多 Prefill Store 覆盖模块说明见 scripts/gate/python_override/README.md
#    如果镜像已支持跳过重复创建 Ascend Config Store，可 export ALLOW_NO_STORE_OVERRIDE=1

# 3a. 16 机 12P4D
P_COUNT=12 D_GROUP_COUNT=1 DECODE_NODES_PER_GROUP=4 GROUP_NAME=16n_12p4d \
  sbatch scripts/slurm/launch_16n_pd.sbatch

# 3b. 16 机 8P8D + HiCache + EPLB + MTP-3 + 32K Agent 负载
P_COUNT=8 D_GROUP_COUNT=2 DECODE_NODES_PER_GROUP=4 \
  PREFILL_ENABLE_RADIX_CACHE=1 PREFILL_ENABLE_HICACHE=1 PREFILL_HICACHE_MLA_TP_DEDUP=1 \
  PREFILL_HICACHE_IO_BACKEND=kernel_ascend PREFILL_HICACHE_WRITE_POLICY=write_through_selective \
  DECODE_ENABLE_EPLB=1 DECODE_EP_REDUNDANT_EXPERTS=64 \
  SPEC_ALGO=EAGLE SPEC_NUM_STEPS=3 SPEC_EAGLE_TOPK=1 SPEC_NUM_DRAFT_TOKENS=4 \
  P2_ROUTER_PREFILL_POLICY=cache_aware P2_ROUTER_DECODE_POLICY=power_of_two P2_ROUTER_DISABLE_CB=1 \
  SKIP_AGENTX_FLAG="" GROUP_NAME=16n_8p8d_fullstack \
  sbatch scripts/slurm/launch_16n_pd.sbatch
```

### 5.2 离线验证（无需 NPU）

```bash
# 28 项单元测试：补丁校验、预热对称性、完整输出判定、端口隔离、稳态 Goodput、msprof 步数归一
python -m unittest discover -s tests -v

# 生成合成 32K Agent 轨迹
python scripts/bench/generate_synthetic_agentx.py --out workloads/synthetic-agentx-32k.jsonl --plays 5 --turns-per-play 80 --max-context 32764

# 重新生成图表
python scripts/analysis/plot_v1_hardened_charts.py --docs-dir docs/figures --results-dir results/figures
```

## 6. 目录结构与后续计划

```text
├── configs/                 # 默认环境变量与早期 4 机对照配置
├── docs/                    # 测试规范 BENCHMARK_PROTOCOL.md 与图表
├── patches/sglang/          # 3 个 SGLang NPU 补丁（0001 / 0002 / 0003）
├── scripts/
│   ├── prepare_patches.sh   # 准备并校验补丁
│   ├── slurm/               # 4/8/16 机 PD、混部、HiCache 回归、Profiler 作业
│   ├── gate/                # 容器封装、启动检查、端口隔离
│   ├── bench/               # 压测客户端、QPS 扫描、Agent 轨迹生成
│   ├── telemetry/           # 专家热点采样、NPU 遥测、msprof 采集
│   └── analysis/            # 汇总、算子归因分析、绘图
├── tests/                   # 28 项单元测试
└── results/                 # 各阶段报告、CSV/JSON 汇总、逐请求日志
```

后续计划：

- [ ] EP64 Decode 计算通信重叠（TBO/SBO）：DeepEP 和 HCCL 通信占 Decode 步长的 21–37%，是下一个主要收益点。
- [ ] 无缓存长输入下 MTP 收益为负：考虑按前缀命中率和输入长度分流到有/无 MTP 的 Decode 池。
- [ ] 基于队列长度的 P/D 动态扩缩容，替代固定配比。
