"""Generate publication-grade 16-node full-stack & ablation charts (fig7-fig10)."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def setup_style() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans", "Arial"],
        "axes.unicode_minus": False,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FAFBFC",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "axes.grid": True,
        "axes.axisbelow": True,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0F172A",
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CBD5E1",
        "legend.framealpha": 0.94,
    })


def save_outputs(
    fig: plt.Figure,
    name: str,
    out_dir: Path,
    docs_dir: Path | None = None,
    obsidian_dir: Path | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    primary = out_dir / name
    fig.savefig(primary, dpi=220, bbox_inches="tight", pad_inches=0.18)
    if docs_dir is not None:
        docs_dir.mkdir(parents=True, exist_ok=True)
        dst = docs_dir / name
        if dst.resolve() != primary.resolve():
            shutil.copy2(primary, dst)
    if obsidian_dir is not None:
        obsidian_dir.mkdir(parents=True, exist_ok=True)
        dst = obsidian_dir / name
        if dst.resolve() != primary.resolve():
            shutil.copy2(primary, dst)
    plt.close(fig)
    print(f"Saved: {primary}")
    return primary


def index_stages(data: dict) -> dict[tuple[str, str], dict]:
    return {(str(r["job_id"]), r["stage"]): r for r in data.get("stages", [])}


def index_health(data: dict) -> dict[str, dict]:
    return {str(h["job_id"]): h for h in data.get("health", [])}


def get_series(data: dict, job_id: str, prefix: str) -> list[dict]:
    rows = [
        r for r in data.get("stages", [])
        if str(r.get("job_id")) == str(job_id) and str(r.get("stage", "")).startswith(prefix)
    ]
    return sorted(rows, key=lambda r: r.get("concurrency") or 0)


def plot_fig7_peak_and_pd_ratio(
    fullstack: dict,
    out_dir: Path,
    docs_dir: Path | None = None,
    obsidian_dir: Path | None = None,
    overnight: dict | None = None,
) -> Path:
    hl = index_health(fullstack)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 6.0))
    fig.suptitle(
        "16 机 (256 Dies) Ascend 910C 峰值吞吐扩展与 P:D 配比分析",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )

    # Left panel: #14596 A3 2k/1k concurrency scaling (c=384..768)
    pts_14596 = get_series(fullstack, "14596", "anchor_A3_2k1k_")
    h_14596 = hl.get("14596", {})
    max_retracted = h_14596.get("max_retracted_reqs", 0)

    x1 = np.arange(len(pts_14596))
    tps_vals = [float(p["out_tps"]) for p in pts_14596]
    tpot_vals = [float(p["tpot_p50_ms"]) for p in pts_14596]
    ttft_vals = [float(p["ttft_p50_s"]) for p in pts_14596]

    bars = ax1.bar(x1, tps_vals, width=0.48, color="#1D4ED8", alpha=0.88, label="Output TPS (tok/s, 左轴)")
    for b, p in zip(bars, pts_14596):
        v = float(p["out_tps"])
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v * 0.42,
            f"{v:,.1f}\ntok/s\n({p['strict_ok']}/{p['total_requests']} OK)",
            ha="center",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color="#FFFFFF",
        )

    ax1.set_xticks(x1)
    ax1.set_xticklabels([f"c={p['concurrency']}" for p in pts_14596], fontsize=10)
    ax1.set_ylabel("输出吞吐 Output Throughput (tok/s)", fontsize=10.5)
    ax1.set_ylim(0, max(tps_vals) * 1.28)

    ax1_r = ax1.twinx()
    ax1_r.grid(False)
    ax1_r.plot(x1, tpot_vals, color="#DC2626", marker="o", markersize=7.5, linewidth=2.3, label="TPOT P50 (ms, 右轴)")
    ax1_r.set_ylabel("TPOT P50 延迟 (ms)", fontsize=10.5, color="#DC2626")
    ax1_r.set_ylim(0, max(tpot_vals) * 1.34)
    for idx, (tpot_v, ttft_v) in enumerate(zip(tpot_vals, ttft_vals)):
        ax1_r.annotate(
            f"TPOT {tpot_v:.1f}ms\nTTFT {ttft_v:.1f}s",
            (idx, tpot_v),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontsize=8.0,
            fontweight="bold",
            color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec="#FCA5A5", lw=0.7),
        )

    c_min = pts_14596[0]["concurrency"]
    c_max = pts_14596[-1]["concurrency"]
    all_strict_ok = all(p["strict_ok"] == p["total_requests"] for p in pts_14596)
    badge_txt = f"0 retracted ({max_retracted}) | Strict OK 100% (c={c_min}..{c_max})" if all_strict_ok else f"max_retracted={max_retracted}"
    ax1.text(
        0.02, 0.95, badge_txt,
        transform=ax1.transAxes,
        va="top",
        fontsize=8.8,
        fontweight="bold",
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#10B981", lw=0.8),
    )

    h1_l, l1_l = ax1.get_legend_handles_labels()
    h1_r, l1_r = ax1_r.get_legend_handles_labels()
    ax1.legend(h1_l + h1_r, l1_l + l1_r, loc="upper right", fontsize=8.5)
    ax1.set_title("8P+2×EP64 + EPLB-64 (#14596) A3 2k/1k 峰值扩展", fontsize=11.3, fontweight="bold", pad=8)

    # Right panel: 16-Node P:D ratio comparison (8P+2xEP64 vs 12P+1xEP64 #14671 when present)
    stages_14671 = [r for r in fullstack.get("stages", []) if str(r.get("job_id")) == "14671"]
    st_map = index_stages(fullstack)
    ov_map = index_stages(overnight) if overnight else {}

    # Gather 8P+2xEP64 reference stages: 14300 (8k/1k), 14642 (16k/1k), 14596 (8k/1k c=384)
    ref_candidates = [
        ("14300", "anchor_A1_8k1k_c64", "8k/1k\nc=64", ov_map),
        ("14300", "anchor_A1_8k1k_c128", "8k/1k\nc=128", ov_map),
        ("14300", "anchor_A1_8k1k_c256", "8k/1k\nc=256", ov_map),
        ("14642", "anchor_L1_16k1k_c16", "16k/1k\nc=16", st_map),
        ("14642", "anchor_L1_16k1k_c32", "16k/1k\nc=32", st_map),
        ("14642", "anchor_L1_16k1k_c64", "16k/1k\nc=64", st_map),
        ("14642", "anchor_L1_16k1k_c128", "16k/1k\nc=128", st_map),
        ("14596", "anchor_A1_8k1k_c384", "8k/1k\nc=384", st_map),
    ]
    ref_rows = []
    for jid, st_name, lbl, src_map in ref_candidates:
        if (jid, st_name) in src_map:
            ref_rows.append((lbl, src_map[(jid, st_name)]))

    if stages_14671:
        # Dynamically match 14671 stages by (input_tokens, concurrency) or stage name
        map_14671 = {}
        for r in stages_14671:
            key = (r.get("input_tokens"), r.get("concurrency"))
            map_14671[key] = r
            map_14671[r["stage"]] = r

        matched = []
        for lbl, r_ref in ref_rows:
            r_h7 = map_14671.get(r_ref["stage"]) or map_14671.get((r_ref.get("input_tokens"), r_ref.get("concurrency")))
            if r_h7 is not None:
                matched.append((lbl, r_ref, r_h7))
        if not matched:
            for r_h7 in sorted(stages_14671, key=lambda r: (r.get("input_tokens") or 0, r.get("concurrency") or 0)):
                if r_h7["stage"].startswith("anchor_"):
                    lbl = f"{(r_h7.get('input_tokens') or 0)//1024}k/{(r_h7.get('output_tokens') or 0)//1024}k\nc={r_h7.get('concurrency')}"
                    matched.append((lbl, None, r_h7))

        x2 = np.arange(len(matched))
        w = 0.37
        v_8p = [float(m[1]["out_tps"]) if m[1] else 0.0 for m in matched]
        v_12p = [float(m[2]["out_tps"]) for m in matched]
        b_8p = ax2.bar(x2 - w / 2, v_8p, width=w, color="#059669", alpha=0.9, label="8P+2×EP64 (#14300 8k / #14642 16k)")
        b_12p = ax2.bar(x2 + w / 2, v_12p, width=w, color="#D97706", alpha=0.9, label="12P+1×EP64 (#14671)")
        for b, m in zip(b_8p, matched):
            if m[1] is not None:
                v = float(m[1]["out_tps"])
                ax2.text(b.get_x() + b.get_width() / 2, v + 22, f"{v:.0f}\n({m[1]['ttft_p50_s']:.1f}s)", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#065F46")
        for b, m in zip(b_12p, matched):
            v = float(m[2]["out_tps"])
            ax2.text(b.get_x() + b.get_width() / 2, v + 22, f"{v:.0f}\n({m[2]['ttft_p50_s']:.1f}s)", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#B45309")

        # Divider between 8k/1k and 16k/1k if both exist
        n_8k = sum(1 for m in matched if m[0].startswith("8k/1k"))
        if 0 < n_8k < len(matched):
            ax2.axvline(n_8k - 0.5, color="#94A3B8", linestyle=":", linewidth=1.2)
            ax2.text(
                0.98, 0.95,
                "16k/1k & 8k c=64: 12P4D 胜 (+12~45%, TTFT -16~57%)\n8k/1k c≥128: 8P8D 胜 (2×EP64 解码容量)",
                transform=ax2.transAxes,
                ha="right",
                va="top",
                fontsize=8.0,
                fontweight="bold",
                color="#1E293B",
                bbox=dict(boxstyle="round,pad=0.24", fc="#FFFBEB", ec="#F59E0B", lw=0.8),
            )
        ax2.set_xticks(x2)
        ax2.set_xticklabels([m[0] for m in matched], fontsize=9.0)
        ax2.set_ylim(0, max(v_8p + v_12p) * 1.28)
        ax2.set_title("16 机 P:D 配比实测对比：8P+2×EP64 vs 12P+1×EP64 (#14671)", fontsize=11.3, fontweight="bold", pad=8)
        ax2.legend(loc="upper left", fontsize=8.2)
    else:
        ref_rows = [r for r in ref_rows if r[1]["job_id"] in ("14642", "14596")]
        x2 = np.arange(len(ref_rows))
        v_8p = [float(r["out_tps"]) for _, r in ref_rows]
        ttft_8p = [float(r["ttft_p50_s"]) for _, r in ref_rows]
        tpot_8p = [float(r["tpot_p50_ms"]) for _, r in ref_rows]
        bar_cols = ["#059669" if r["job_id"] == "14642" else "#1D4ED8" for _, r in ref_rows]
        b_8p = ax2.bar(x2, v_8p, width=0.52, color=bar_cols, alpha=0.88, label="8P+2×EP64 Out TPS (tok/s, 左轴)")
        for b, (_, r) in zip(b_8p, ref_rows):
            v = float(r["out_tps"])
            tp = float(r["tpot_p50_ms"])
            if v >= 1000:
                ax2.text(
                    b.get_x() + b.get_width() / 2,
                    v * 0.42,
                    f"{v:,.1f}\n({tp:.1f}ms)",
                    ha="center",
                    va="center",
                    fontsize=8.4,
                    fontweight="bold",
                    color="#FFFFFF",
                )
            else:
                ax2.text(
                    b.get_x() + b.get_width() / 2,
                    v + 28,
                    f"{v:,.1f}\n({tp:.1f}ms)",
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    fontweight="bold",
                    color="#0F172A",
                )
        ax2.set_xticks(x2)
        ax2.set_xticklabels([lbl for lbl, _ in ref_rows], fontsize=9.5)
        ax2.set_ylim(0, max(v_8p) * 1.26)

        ax2_r = ax2.twinx()
        ax2_r.grid(False)
        ax2_r.plot(x2, ttft_8p, color="#D97706", marker="s", markersize=7, linewidth=2.1, linestyle="--", label="TTFT P50 (s, 右轴)")
        ax2_r.set_ylabel("TTFT P50 (s)", fontsize=10.5, color="#B45309")
        ax2_r.set_ylim(0, max(ttft_8p) * 1.28)
        for idx, tv in enumerate(ttft_8p):
            ax2_r.annotate(
                f"{tv:.1f}s",
                (idx, tv),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=8.0,
                fontweight="bold",
                color="#B45309",
                bbox=dict(boxstyle="round,pad=0.14", fc="#FFFBEB", ec="#F59E0B", lw=0.65),
            )

        ax2.text(
            0.02, 0.95,
            "8P+2×EP64 长输入基准 (#14642 16k/1k, #14596 8k/1k)\n注：12P+1×EP64 (#14671) 并入 JSON 后自动生成双柱对比",
            transform=ax2.transAxes,
            va="top",
            fontsize=8.3,
            color="#334155",
            bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=0.8),
        )
        h2_l, l2_l = ax2.get_legend_handles_labels()
        h2_r, l2_r = ax2_r.get_legend_handles_labels()
        ax2.legend(h2_l + h2_r, l2_l + l2_r, loc="upper left", bbox_to_anchor=(0.0, 0.80), fontsize=8.4)
        ax2.set_title("8P+2×EP64 长输入 P:D 负载画像 (16k/1k & 8k/1k)", fontsize=11.3, fontweight="bold", pad=8)

    ax2.set_ylabel("输出吞吐 Output Throughput (tok/s)", fontsize=10.5)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return save_outputs(fig, "fig7_16n_peak_and_pd_ratio.png", out_dir, docs_dir, obsidian_dir)


def plot_fig8_prefill_dp2_vs_tp16(
    prefill_ab: dict,
    out_dir: Path,
    docs_dir: Path | None = None,
    obsidian_dir: Path | None = None,
) -> Path:
    arm_a = prefill_ab["arms"]["A_TP16_EP16"]
    arm_b = prefill_ab["arms"]["B_DP2_TP8_EP16"]
    hbm_a = arm_a["hbm"]
    hbm_b = arm_b["hbm"]
    fail_b = arm_b["failure"]

    post_kv_a = round(min(hbm_a["post_weight_avail_mem_gb_range"]) - float(hbm_a["kv_cache_gb"]), 2)
    post_kv_b = float(hbm_b.get("available_gpu_mem_after_kv_gb", min(hbm_b["post_weight_avail_mem_gb_range"]) - float(hbm_b["kv_cache_gb"])))
    req_gb = float(fail_b["requested_bytes"]) / (1024 ** 3)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.8))
    fig.suptitle(
        f"单机 Prefill 并行策略 A/B 决策 (#{prefill_ab['job_id']}, {prefill_ab['node']})：TP16+EP16 vs DP2+attn_TP8+EP16",
        fontsize=13.8,
        fontweight="bold",
        y=0.99,
    )

    # Left panel: HBM breakdown
    cats = ["Weight Mem\n(单卡权重)", "Pre-KV Avail\n(加载后余量)", "KV Cache\n(40,960 tok)", "Post-KV Avail\n(预留后余量)"]
    vals_a = [
        float(hbm_a["weight_mem_usage_gb"]),
        float(min(hbm_a["post_weight_avail_mem_gb_range"])),
        float(hbm_a["kv_cache_gb"]),
        post_kv_a,
    ]
    vals_b = [
        float(hbm_b["weight_mem_usage_gb"]),
        float(min(hbm_b["post_weight_avail_mem_gb_range"])),
        float(hbm_b["kv_cache_gb"]),
        post_kv_b,
    ]
    x1 = np.arange(len(cats))
    w = 0.35
    ba = ax1.bar(x1 - w / 2, vals_a, width=w, color="#059669", alpha=0.9, label="A: TP16 + EP16 (PASS)")
    bb = ax1.bar(x1 + w / 2, vals_b, width=w, color="#DC2626", alpha=0.88, label="B: DP2 + attn_TP8 + EP16 (FAIL EL0004)")

    for b, v in zip(ba, vals_a):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#065F46")
    for b, v in zip(bb, vals_b):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#991B1B")

    ax1.axhline(req_gb, color="#B91C1C", linestyle="--", linewidth=1.3, alpha=0.85)
    ax1.annotate(
        f"DeepEP {fail_b['operator']} 申请 {req_gb:.2f} GB\nB 组 Post-KV 仅剩 {post_kv_b:.2f} GB → {fail_b['error_code']}",
        xy=(3 + w / 2 + 0.16, post_kv_b * 0.72),
        xytext=(0.95, 31.0),
        fontsize=8.4,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#DC2626", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.0, connectionstyle="arc3,rad=-0.28"),
    )

    ax1.set_xticks(x1)
    ax1.set_xticklabels(cats, fontsize=9.5)
    ax1.set_ylabel("单 Die HBM 显存 (GB)", fontsize=10.5)
    ax1.set_ylim(0, 58)
    ax1.legend(loc="upper right", fontsize=8.6)
    ax1.set_title("HBM 显存拆解与 DeepEP OOM 根因对比", fontsize=11.3, fontweight="bold", pad=8)

    # Right panel: A_TP16_EP16 measured throughput & TTFT P50
    res_a = arm_a["results"]
    x2 = np.arange(len(res_a))
    in_tps = [float(r["in_tok_per_s"]) for r in res_a]
    ttft_p50 = [float(r["ttft_p50_s"]) for r in res_a]
    peak_idx = int(np.argmax(in_tps))

    bar_colors = ["#1D4ED8" if i != peak_idx else "#059669" for i in range(len(res_a))]
    b_in = ax2.bar(x2, in_tps, width=0.56, color=bar_colors, alpha=0.88, label="Prefill 输入吞吐 (tok/s, 左轴)")
    for i, (b, v) in enumerate(zip(b_in, in_tps)):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v + 42,
            f"{v:,.1f}" + ("\n(峰值)" if i == peak_idx else ""),
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#065F46" if i == peak_idx else "#1E3A8A",
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([r["case"] for r in res_a], fontsize=9.0, rotation=15)
    ax2.set_ylabel("输入吞吐 Input Throughput (tok/s)", fontsize=10.5)
    ax2.set_ylim(0, max(in_tps) * 1.34)

    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    ax2_r.plot(x2, ttft_p50, color="#EA580C", marker="o", markersize=6.8, linewidth=2.2, label="TTFT P50 (s, 右轴)")
    ax2_r.set_ylabel("TTFT P50 (s)", fontsize=10.5, color="#C2410C")
    ax2_r.set_ylim(0, max(ttft_p50) * 1.85)
    for idx, tv in enumerate(ttft_p50):
        ax2_r.annotate(
            f"{tv:.1f}s",
            (idx, tv),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=7.8,
            fontweight="bold",
            color="#9A3412",
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFF7ED", ec="#FB923C", lw=0.7),
        )

    h2_l, l2_l = ax2.get_legend_handles_labels()
    h2_r, l2_r = ax2_r.get_legend_handles_labels()
    ax2.legend(h2_l + h2_r, l2_l + l2_r, loc="upper left", fontsize=8.5)
    ax2.set_title("A_TP16_EP16 单机实测 Prefill 吞吐与 TTFT P50 (全通过)", fontsize=11.3, fontweight="bold", pad=8)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return save_outputs(fig, "fig8_prefill_dp2_vs_tp16_1n.png", out_dir, docs_dir, obsidian_dir)


def plot_fig9_agentx_progression_and_mtp3(
    fullstack: dict,
    overnight: dict,
    out_dir: Path,
    docs_dir: Path | None = None,
    obsidian_dir: Path | None = None,
) -> Path:
    st_ov = index_stages(overnight)
    st_fs = index_stages(fullstack)

    prog_cfg = [
        ("H1 RR\n(#14300)", st_ov[("14300", "agentx_replay")]),
        ("H2 Radix+CA\n(#14301)", st_ov[("14301", "agentx_replay")]),
        ("H5 M4c+EPLB\n(#14642)", st_fs[("14642", "agentx_replay")]),
        ("H6 +MTP-3\n(#14670)", st_fs[("14670", "agentx_replay")]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 5.9))
    fig.suptitle(
        "16 机 (256 Dies) AgentX 32K 全栈演进与 4K/4K 长推理 MTP-3 扩展",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )

    # Left panel: AgentX 32K progression
    x1 = np.arange(len(prog_cfg))
    w = 0.35
    out_tps = [float(r["out_tps"]) for _, r in prog_cfg]
    sla_mreq = [float(r["sla_goodput_primary"]) * 1000.0 for _, r in prog_cfg]
    tpot_p50 = [float(r["tpot_p50_ms"]) for _, r in prog_cfg]

    b_tps = ax1.bar(x1 - w / 2, out_tps, width=w, color="#1D4ED8", alpha=0.88, label="Output TPS (tok/s, 左轴)")
    b_sla = ax1.bar(x1 + w / 2, sla_mreq, width=w, color="#059669", alpha=0.90, label="SLA Goodput 8s/50ms (mreq/s, 左轴)")

    for b, r in zip(b_tps, [p[1] for p in prog_cfg]):
        v = float(r["out_tps"])
        ax1.text(b.get_x() + b.get_width() / 2, v * 0.45, f"{v:.1f}", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#FFFFFF")
    for b, r in zip(b_sla, [p[1] for p in prog_cfg]):
        v_m = float(r["sla_goodput_primary"]) * 1000.0
        if v_m >= 50:
            ax1.text(b.get_x() + b.get_width() / 2, v_m * 0.45, f"{r['sla_goodput_primary']:.3f}\nreq/s", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#FFFFFF")
        else:
            ax1.text(b.get_x() + b.get_width() / 2, v_m + 3.5, f"{r['sla_goodput_primary']:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#065F46")

    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for lbl, _ in prog_cfg], fontsize=9.5)
    ax1.set_ylabel("Output TPS (tok/s) / SLA Goodput (mreq/s)", fontsize=10.2)
    ax1.set_ylim(0, max(out_tps + sla_mreq) * 1.38)

    ax1_r = ax1.twinx()
    ax1_r.grid(False)
    ax1_r.plot(x1, tpot_p50, color="#DC2626", marker="D", markersize=7.2, linewidth=2.2, label="TPOT P50 (ms, 右轴)")
    ax1_r.set_ylabel("TPOT P50 延迟 (ms)", fontsize=10.2, color="#DC2626")
    ax1_r.set_ylim(0, 72)
    for idx, (tv, (_, r)) in enumerate(zip(tpot_p50, prog_cfg)):
        ok_rate = 100.0 * r["strict_ok"] / r["total_requests"]
        ax1_r.annotate(
            f"TPOT {tv:.1f}ms\nOK {r['strict_ok']}/{r['total_requests']} ({ok_rate:.1f}%)",
            (idx, tv),
            xytext=(0, 12 if idx < 3 else -34),
            textcoords="offset points",
            ha="center",
            fontsize=7.6,
            fontweight="bold",
            color="#FFFFFF",
            bbox=dict(boxstyle="round,pad=0.20", fc="#B91C1C", ec="#7F1D1D", lw=0.7, alpha=0.92),
        )

    h1_l, l1_l = ax1.get_legend_handles_labels()
    h1_r, l1_r = ax1_r.get_legend_handles_labels()
    ax1.legend(h1_l + h1_r, l1_l + l1_r, loc="upper left", fontsize=8.3)
    ax1.set_title("AgentX 32K 全栈演进：SLA Goodput 16.25× 跃升 (0.012 → 0.195)", fontsize=11.2, fontweight="bold", pad=8)

    # Right panel: H6 (#14670) 4k/4k scaling
    pts_4k4k = get_series(fullstack, "14670", "anchor_A5_4k4k_")
    x2 = np.arange(len(pts_4k4k))
    tps_4k = [float(p["out_tps"]) for p in pts_4k4k]
    tpot_4k = [float(p["tpot_p50_ms"]) for p in pts_4k4k]

    b2 = ax2.bar(x2, tps_4k, width=0.48, color="#7C3AED", alpha=0.88, label="Output TPS (tok/s, 左轴)")
    for b, p in zip(b2, pts_4k4k):
        v = float(p["out_tps"])
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v * (0.28 if v > 1200 else 0.42),
            f"{v:,.1f} tok/s\n({p['tps_per_decode_die']:.2f}/D-Die)\n{p['strict_ok']}/{p['total_requests']} OK",
            ha="center",
            va="center",
            fontsize=8.4,
            fontweight="bold",
            color="#FFFFFF",
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"c={p['concurrency']}" for p in pts_4k4k], fontsize=10)
    ax2.set_ylabel("输出吞吐 Output Throughput (tok/s)", fontsize=10.5)
    ax2.set_ylim(0, max(tps_4k) * 1.28)

    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    ax2_r.plot(x2, tpot_4k, color="#EA580C", marker="o", markersize=7.5, linewidth=2.3, label="TPOT P50 (ms, 右轴)")
    ax2_r.axhline(50.0, color="#DC2626", linestyle="--", linewidth=1.2, alpha=0.8)
    ax2_r.text(0.02, 51.3, "50 ms SLA 线", color="#DC2626", fontsize=8.5, fontweight="bold")
    ax2_r.set_ylabel("TPOT P50 延迟 (ms)", fontsize=10.5, color="#C2410C")
    ax2_r.set_ylim(0, 62)

    for idx, (tv, p) in enumerate(zip(tpot_4k, pts_4k4k)):
        acc_len = p.get("avg_accept_length")
        acc_rate = p.get("avg_accept_rate")
        lbl = f"TPOT {tv:.1f}ms"
        if acc_len is not None:
            lbl += f"\nMTP Len {acc_len:.2f}"
        if acc_rate is not None:
            lbl += f" ({acc_rate*100:.1f}%)"
        ax2_r.annotate(
            lbl,
            (idx, tv),
            xytext=(0, 14),
            textcoords="offset points",
            ha="center",
            fontsize=8.1,
            fontweight="bold",
            color="#9A3412",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec="#FB923C", lw=0.75),
            arrowprops=dict(arrowstyle="->", color="#EA580C", lw=0.85),
        )

    h2_l, l2_l = ax2.get_legend_handles_labels()
    h2_r, l2_r = ax2_r.get_legend_handles_labels()
    ax2.legend(h2_l + h2_r, l2_l + l2_r, loc="upper left", fontsize=8.5)
    ax2.set_title("H6 (#14670) 4k/4k 长推理扩展：1,505.2 tok/s @ TPOT 25.3ms", fontsize=11.2, fontweight="bold", pad=8)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return save_outputs(fig, "fig9_16n_agentx_progression_and_mtp3.png", out_dir, docs_dir, obsidian_dir)


def plot_fig10_daytime_ablation(
    daytime: dict,
    overnight: dict,
    out_dir: Path,
    docs_dir: Path | None = None,
    obsidian_dir: Path | None = None,
) -> Path:
    st_ov = index_stages(overnight)
    runs = daytime["runs"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.0))
    fig.suptitle(
        "8 机 (4P+1×EP64) 白天三大工程优化消融：EPLB-64 / HiCache MLA TP-Dedup / MTP-3",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )

    # Left panel: Shot 1 EPLB-64 on A3_2k1k (c=128, 256, 384)
    def find_anchor(anchors: list[dict], name: str, conc: int) -> dict | None:
        for a in anchors:
            if a.get("name") == name and int(a.get("c", 0)) == conc:
                return a
        return None

    concs = [128, 256, 384]
    a14292 = {128: st_ov[("14292", "anchor_A3_2k1k_c128")], 256: st_ov[("14292", "anchor_A3_2k1k_c256")]}
    a14383 = {c: find_anchor(runs["14383"]["anchors"], "A3_2k1k", c) for c in (128, 256)}
    a14405 = {c: find_anchor(runs["14405"]["anchors"], "A3_2k1k", c) for c in (128, 256, 384)}

    x1 = np.arange(len(concs))
    w = 0.26
    v_base = [float(a14292[c]["out_tps"]) if c in a14292 else 0.0 for c in concs]
    v_dbg = [float(a14383[c]["out_tps"]) if a14383.get(c) else 0.0 for c in concs]
    v_l5 = [float(a14405[c]["out_tps"]) if a14405.get(c) else 0.0 for c in concs]

    b_base = ax1.bar(x1 - w, v_base, width=w, color="#64748B", alpha=0.88, label="无 EPLB 基线 (#14292)")
    b_dbg = ax1.bar(x1, v_dbg, width=w, color="#F59E0B", alpha=0.88, label="EPLB-64 Debug (#14383, iters=600)")
    b_l5 = ax1.bar(x1 + w, v_l5, width=w, color="#059669", alpha=0.92, label="EPLB-64 Tuned L5 (#14405, iters=2500)")

    for b, c in zip(b_base, concs):
        if c in a14292:
            r = a14292[c]
            ax1.text(b.get_x() + b.get_width() / 2, r["out_tps"] + 28, f"{r['out_tps']:.0f}\n({r['tpot_p50_ms']:.1f}ms)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#334155")
    for b, c in zip(b_dbg, concs):
        if a14383.get(c):
            r = a14383[c]
            ax1.text(b.get_x() + b.get_width() / 2, r["out_tps"] + 28, f"{r['out_tps']:.0f}\n({r['tpot_p50_ms']:.1f}ms)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#B45309")
    for b, c in zip(b_l5, concs):
        if a14405.get(c):
            r = a14405[c]
            ax1.text(b.get_x() + b.get_width() / 2, r["out_tps"] + 28, f"{r['out_tps']:.0f}\n({r['tpot_p50_ms']:.1f}ms)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#065F46")

    ax1.annotate(
        "8 机纪录 2,357.6 tok/s\n(TPOT 79.5ms, bs=96)",
        (2 + w - 0.13, float(a14405[384]["out_tps"]) + 10),
        xytext=(-140, 44),
        textcoords="offset points",
        fontsize=8.3,
        fontweight="bold",
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec="#10B981", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=0.9),
    )

    ax1.set_xticks(x1)
    ax1.set_xticklabels([f"A3 2k/1k\nc={c}" for c in concs], fontsize=9.8)
    ax1.set_ylabel("输出吞吐 Output Throughput (tok/s)", fontsize=10.5)
    ax1.set_ylim(0, max(v_l5) * 1.25)
    ax1.legend(loc="upper left", fontsize=8.4)
    ax1.set_title("Shot 1：在线动态 EPLB-64 (4P+1×EP64 A3_2k1k)", fontsize=11.3, fontweight="bold", pad=8)

    # Right panel: Shot 2 & Shot 3 AgentX 32K ablation
    r14303 = st_ov[("14303", "agentx_replay")]
    ablation_rows = [
        ("无缓存\n#14303", r14303["out_tps"], r14303["ttft_p50_s"], r14303["tpot_p50_ms"], f"{r14303['strict_ok']}/{r14303['total_requests']}", "#64748B", "0%"),
        ("M WT\n#14353", runs["14353"]["agentx_replay"]["output_tok_per_s"], runs["14353"]["agentx_replay"]["ttft_p50_s"], runs["14353"]["agentx_replay"]["tpot_p50_ms"], f"{runs['14353']['agentx_replay']['success_count']}/{runs['14353']['agentx_replay']['total_requests']}", "#EF4444", "76.1%"),
        ("M2 WTS\n#14387", runs["14387"]["agentx_replay"]["output_tok_per_s"], runs["14387"]["agentx_replay"]["ttft_p50_s"], runs["14387"]["agentx_replay"]["tpot_p50_ms"], f"{runs['14387']['agentx_replay']['success_count']}/{runs['14387']['agentx_replay']['total_requests']}", "#F97316", f"{runs['14387']['agentx_replay']['cache_hit_rate_4p']*100:.1f}%"),
        ("M3 Radix\n#14418", runs["14418"]["agentx_replay"]["output_tok_per_s"], runs["14418"]["agentx_replay"]["ttft_p50_s"], runs["14418"]["agentx_replay"]["tpot_p50_ms"], f"{runs['14418']['agentx_replay']['success_count']}/{runs['14418']['agentx_replay']['total_requests']}", "#3B82F6", f"{runs['14418']['agentx_replay']['cache_hit_rate_4p']*100:.1f}%"),
        ("M4c Dedup\n#14454", runs["14454"]["agentx_replay"]["output_tok_per_s"], runs["14454"]["agentx_replay"]["ttft_p50_s"], runs["14454"]["agentx_replay"]["tpot_p50_ms"], f"{runs['14454']['agentx_replay']['success_count']}/{runs['14454']['agentx_replay']['total_requests']}", "#059669", f"{runs['14454']['agentx_replay']['cache_hit_rate_4p']*100:.1f}%"),
        ("M5 +MTP3\n#14490", runs["14490"]["agentx_replay"]["output_tok_per_s"], runs["14490"]["agentx_replay"]["ttft_p50_s"], runs["14490"]["agentx_replay"]["tpot_p50_ms"], f"{runs['14490']['agentx_replay']['success_count']}/{runs['14490']['agentx_replay']['total_requests']}", "#7C3AED", f"{runs['14490']['agentx_replay']['cache_hit_rate_4p']*100:.1f}%"),
    ]

    x2 = np.arange(len(ablation_rows))
    tps_ab = [float(r[1]) for r in ablation_rows]
    ttft_ab = [float(r[2]) for r in ablation_rows]
    cols_ab = [r[5] for r in ablation_rows]

    b_ab = ax2.bar(x2, tps_ab, width=0.58, color=cols_ab, alpha=0.88, label="Output TPS (tok/s, 左轴)")
    for b, row in zip(b_ab, ablation_rows):
        v = float(row[1])
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v * (0.48 if row[0].startswith(("M4c", "M5")) else 0.44),
            f"{v:.1f}\n{row[3]:.1f}ms\n{row[4]}",
            ha="center",
            va="center",
            fontsize=7.3,
            fontweight="bold",
            color="#FFFFFF",
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([r[0] for r in ablation_rows], fontsize=8.8)
    ax2.set_ylabel("AgentX 输出吞吐 (tok/s)", fontsize=10.5)
    ax2.set_ylim(0, max(tps_ab) * 1.30)

    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    ax2_r.plot(x2, ttft_ab, color="#DC2626", marker="o", markersize=7.2, linewidth=2.2, label="TTFT P50 (s, 右轴)")
    ax2_r.set_ylabel("TTFT P50 (s)  ← 越低越好", fontsize=10.5, color="#DC2626")
    ax2_r.set_ylim(0, max(ttft_ab) * 1.28)
    for idx, (tv, row) in enumerate(zip(ttft_ab, ablation_rows)):
        dy = 9 if idx != 4 else 11
        ax2_r.annotate(
            f"{tv:.2f}s\n(Hit {row[6]})",
            (idx, tv),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center",
            fontsize=7.6,
            fontweight="bold",
            color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.16", fc="#FEF2F2", ec="#FCA5A5", lw=0.65),
        )

    h2_l, l2_l = ax2.get_legend_handles_labels()
    h2_r, l2_r = ax2_r.get_legend_handles_labels()
    ax2.legend(h2_l + h2_r, l2_l + l2_r, loc="upper left", fontsize=8.3)
    ax2.set_title("Shot 2 & 3：HiCache MLA TP-Dedup (TTFT -16.6×) + MTP-3 (+30.4%)", fontsize=11.0, fontweight="bold", pad=8)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return save_outputs(fig, "fig10_daytime_eplb_hicache_ablation.png", out_dir, docs_dir, obsidian_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fullstack-json", default="results/16n_fullstack_20261224.json")
    parser.add_argument("--overnight-json", default="results/overnight_summary_20261223.json")
    parser.add_argument("--daytime-json", default="results/daytime_eplb_hicache_20261223.json")
    parser.add_argument("--prefill-ab-json", default="results/prefill_dp2_ab_14620.json")
    parser.add_argument("--out-dir", default="results/figures")
    parser.add_argument("--docs-dir", default="docs/figures")
    parser.add_argument("--obsidian-dir", default="")
    args = parser.parse_args()

    setup_style()
    fullstack = json.loads(Path(args.fullstack_json).read_text(encoding="utf-8"))
    overnight = json.loads(Path(args.overnight_json).read_text(encoding="utf-8"))
    daytime = json.loads(Path(args.daytime_json).read_text(encoding="utf-8"))
    prefill_ab = json.loads(Path(args.prefill_ab_json).read_text(encoding="utf-8"))

    out_dir = Path(args.out_dir)
    docs_dir = Path(args.docs_dir) if args.docs_dir else None
    obsidian_dir = Path(args.obsidian_dir) if args.obsidian_dir else None

    plot_fig7_peak_and_pd_ratio(fullstack, out_dir, docs_dir, obsidian_dir, overnight=overnight)
    plot_fig8_prefill_dp2_vs_tp16(prefill_ab, out_dir, docs_dir, obsidian_dir)
    plot_fig9_agentx_progression_and_mtp3(fullstack, overnight, out_dir, docs_dir, obsidian_dir)
    plot_fig10_daytime_ablation(daytime, overnight, out_dir, docs_dir, obsidian_dir)


if __name__ == "__main__":
    main()
