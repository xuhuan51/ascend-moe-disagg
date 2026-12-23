"""Generate publication-grade benchmark charts from overnight_summary_20261223.json."""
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


def index_stages(data: dict) -> dict[tuple[str, str], dict]:
    return {(r["job_id"], r["stage"]): r for r in data["stages"]}


def index_health(data: dict) -> dict[str, dict]:
    return {h["job_id"]: h for h in data["health"]}


def get_series(stages: list[dict], job_id: str, prefix: str) -> list[dict]:
    rows = [r for r in stages if r["job_id"] == job_id and r["stage"].startswith(prefix)]
    return sorted(rows, key=lambda r: r["concurrency"])


def save_both(
    fig: plt.Figure,
    name: str,
    out_dir: Path,
    obsidian_dir: Path | None,
    docs_dir: Path | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    p1 = out_dir / name
    fig.savefig(p1, dpi=220, bbox_inches="tight", pad_inches=0.18)
    if obsidian_dir is not None:
        obsidian_dir.mkdir(parents=True, exist_ok=True)
        obs_dst = obsidian_dir / f"20261223_{name}"
        if obs_dst.resolve() != p1.resolve():
            shutil.copy2(p1, obs_dst)
    if docs_dir is not None:
        docs_dir.mkdir(parents=True, exist_ok=True)
        docs_dst = docs_dir / name
        if docs_dst.resolve() != p1.resolve():
            shutil.copy2(p1, docs_dst)
    plt.close(fig)
    print(f"Saved: {p1}")


def plot_fig1_scaling_pareto(
    data: dict,
    out_dir: Path,
    obsidian_dir: Path | None,
    docs_dir: Path | None = None,
) -> None:
    stages = data["stages"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.0))
    fig.suptitle(
        "GLM-5.3 W8A8 on Ascend 910C — 百卡级扩展性与吞吐-延迟帕累托曲线",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )

    series_cfg = [
        ("14300", "8P+2×EP64 (16N / 256D, #14300)", "#1D4ED8", "o", "-", 2.6),
        ("14292", "4P+1×EP64 (8N / 128D, #14292)", "#059669", "s", "-", 2.4),
        ("14296", "4P+2×EP32 (8N / 128D, #14296)", "#7C3AED", "^", "--", 2.0),
        ("14287", "2P+1×EP64 (6N / 96D, #14287)", "#D97706", "D", "-.", 2.0),
        ("14304", "6P+1×EP32 (8N / 128D, #14304)", "#DC2626", "v", ":", 2.0),
        ("14302", "Non-PD EP64 (4N / 64D, #14302)", "#475569", "X", "--", 1.9),
    ]

    # Left: A1_8k1k Output TPS vs Concurrency
    for jid, label, color, marker, ls, lw in series_cfg:
        pts = get_series(stages, jid, "anchor_A1_8k1k_")
        if not pts:
            continue
        xs = [p["concurrency"] for p in pts]
        ys = [p["out_tps"] for p in pts]
        ax1.plot(xs, ys, label=label, color=color, marker=marker, linestyle=ls, linewidth=lw, markersize=6.5)

    # Key annotations on Left
    ann_a1 = [
        ("14300", "anchor_A1_8k1k_c256", "1,654.5 tok/s\n(TPOT 47.3ms)", (-38, 12)),
        ("14300", "anchor_A1_8k1k_c128", "1,264.6\n(97.5%线性度)", (-18, 14)),
        ("14292", "anchor_A1_8k1k_c128", "839.5", (6, 8)),
        ("14287", "anchor_A1_8k1k_c128", "486.3", (6, 4)),
        ("14304", "anchor_A1_8k1k_c128", "442.6\n(2D反压)", (6, -24)),
    ]
    st_map = index_stages(data)
    for jid, st, txt, offset in ann_a1:
        r = st_map[(jid, st)]
        ax1.annotate(
            txt,
            (r["concurrency"], r["out_tps"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="#0F172A",
            arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.8),
        )

    ax1.set_title("A1_8k1k (8K→1K 长输入) 吞吐扩展曲线", fontsize=11.5, fontweight="bold", pad=8)
    ax1.set_xlabel("并发数 (Concurrency)", fontsize=10.5)
    ax1.set_ylabel("输出吞吐 Output Throughput (tok/s)", fontsize=10.5)
    ax1.set_xticks([1, 16, 32, 64, 128, 256])
    ax1.set_ylim(0, 1920)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Right: A3_2k1k Output TPS vs TPOT P50 Pareto
    for jid, label, color, marker, ls, lw in series_cfg:
        pts = get_series(stages, jid, "anchor_A3_2k1k_")
        if not pts:
            continue
        xs = [p["tpot_p50_ms"] for p in pts]
        ys = [p["out_tps"] for p in pts]
        ax2.plot(xs, ys, label=label, color=color, marker=marker, linestyle=ls, linewidth=lw, markersize=7)
        for p in pts:
            if p["concurrency"] in (64, 128, 256, 384):
                dx, dy = 4, 5
                if jid == "14300" and p["concurrency"] == 384:
                    dx, dy = -48, 8
                elif jid == "14296" and p["concurrency"] == 256:
                    dx, dy = 4, -14
                elif jid == "14304" and p["concurrency"] == 256:
                    dx, dy = -22, -16
                ax2.annotate(
                    f"c={p['concurrency']}",
                    (p["tpot_p50_ms"], p["out_tps"]),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=7.8,
                    color=color,
                )

    ax2.axvline(50.0, color="#DC2626", linestyle="--", linewidth=1.3, alpha=0.8)
    ax2.text(50.6, 3450, "50 ms SLA 线", color="#DC2626", fontsize=9, fontweight="bold")
    ax2.annotate(
        "峰值 3,387.1 tok/s\n(c=384 饱和拐点, 335/384)",
        (st_map[("14300", "anchor_A3_2k1k_c384")]["tpot_p50_ms"], st_map[("14300", "anchor_A3_2k1k_c384")]["out_tps"]),
        xytext=(16, -42),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", fc="#EFF6FF", ec="#1D4ED8", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.0),
    )
    ax2.annotate(
        "3,132.8 tok/s\n(c=256, 1.54× vs 4P4D)",
        (st_map[("14300", "anchor_A3_2k1k_c256")]["tpot_p50_ms"], st_map[("14300", "anchor_A3_2k1k_c256")]["out_tps"]),
        xytext=(-128, -42),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#1D4ED8",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#93C5FD", lw=0.75),
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.9),
    )

    ax2.set_title("A3_2k1k (2K→1K 短输入) 吞吐 vs TPOT P50 帕累托前沿", fontsize=11.5, fontweight="bold", pad=8)
    ax2.set_xlabel("TPOT P50 延迟 (ms)  ← 越低越好", fontsize=10.5)
    ax2.set_ylabel("输出吞吐 Output Throughput (tok/s)", fontsize=10.5)
    ax2.set_xlim(40, 86)
    ax2.set_ylim(600, 3720)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_both(fig, "fig1_scaling_pareto.png", out_dir, obsidian_dir, docs_dir)


def plot_fig2_8n_arch(
    data: dict,
    out_dir: Path,
    obsidian_dir: Path | None,
    docs_dir: Path | None = None,
) -> None:
    st = index_stages(data)
    hl = index_health(data)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))
    fig.suptitle(
        "8 机同卡数 (128 Dies) 三架构终极对决：4P+1×EP64 vs 4P+2×EP32 vs 6P+1×EP32",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )

    groups = [
        ("14292", "4P+1×EP64\n(#14292)", "#059669"),
        ("14296", "4P+2×EP32\n(#14296)", "#7C3AED"),
        ("14304", "6P+1×EP32\n(#14304)", "#DC2626"),
    ]

    # Panel 1: Output TPS across key stages
    pts_keys = [
        ("anchor_A1_8k1k_c16", "A1\nc=16"),
        ("anchor_A1_8k1k_c64", "A1\nc=64"),
        ("anchor_A1_8k1k_c128", "A1\nc=128"),
        ("anchor_A3_2k1k_c64", "A3\nc=64"),
        ("anchor_A3_2k1k_c128", "A3\nc=128"),
        ("anchor_A3_2k1k_c256", "A3\nc=256"),
    ]
    x = np.arange(len(pts_keys))
    w = 0.26
    for i, (jid, label, color) in enumerate(groups):
        vals = [st[(jid, k)]["out_tps"] for k, _ in pts_keys]
        bars = axes[0].bar(x + (i - 1) * w, vals, width=w, label=label.replace("\n", " "), color=color, alpha=0.9)
        for b, v in zip(bars, vals):
            if v >= 400:
                axes[0].text(b.get_x() + b.get_width() / 2, v + 28, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[0].set_title("输出吞吐对比 (tok/s)", fontsize=11.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in pts_keys], fontsize=9)
    axes[0].set_ylabel("Output Throughput (tok/s)", fontsize=10)
    axes[0].set_ylim(0, 2320)
    axes[0].legend(loc="upper left", fontsize=8.5)

    # Panel 2: Latency comparison (TTFT P50 on A1 c=128 & TPOT P99 on A3 c=256)
    lat_metrics = [
        ("A1 c=16\nTTFT P50 (s)", lambda j: st[(j, "anchor_A1_8k1k_c16")]["ttft_p50_s"]),
        ("A1 c=128\nTTFT P50 (s)", lambda j: st[(j, "anchor_A1_8k1k_c128")]["ttft_p50_s"]),
        ("A3 c=256\nTPOT P50 (ms)", lambda j: st[(j, "anchor_A3_2k1k_c256")]["tpot_p50_ms"]),
        ("A3 c=256\nTPOT P99 (ms)", lambda j: st[(j, "anchor_A3_2k1k_c256")]["tpot_p99_ms"]),
    ]
    x2 = np.arange(len(lat_metrics))
    for i, (jid, label, color) in enumerate(groups):
        vals = [fn(jid) for _, fn in lat_metrics]
        bars = axes[1].bar(x2 + (i - 1) * w, vals, width=w, color=color, alpha=0.9)
        for b, v in zip(bars, vals):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axes[1].set_title("高并发延迟与尾延迟 (越低越好)", fontsize=11.5, fontweight="bold")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([m[0] for m in lat_metrics], fontsize=9)
    axes[1].set_ylabel("数值 (s / ms)", fontsize=10)
    axes[1].set_ylim(0, 145)

    # Panel 3: KV Peak % & Max Retracted
    x3 = np.arange(len(groups))
    kv_vals = [hl[j]["peak_decode_kv_usage_pct"] for j, _, _ in groups]
    ret_vals = [hl[j]["max_retracted_reqs"] for j, _, _ in groups]
    colors = [c for _, _, c in groups]
    bars_kv = axes[2].bar(x3 - 0.17, kv_vals, width=0.34, color=colors, alpha=0.88, label="Peak KV Usage (%)")
    for b, v in zip(bars_kv, kv_vals):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[2].set_ylim(0, 118)
    axes[2].set_ylabel("Decode KV 峰值利用率 (%)", fontsize=10)
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels([lbl for _, lbl, _ in groups], fontsize=9.5)
    axes[2].set_title("显存压力与请求驱逐 (Retracted)", fontsize=11.5, fontweight="bold")

    ax3_r = axes[2].twinx()
    ax3_r.grid(False)
    bars_ret = ax3_r.bar(x3 + 0.19, ret_vals, width=0.30, color="#F59E0B", edgecolor="#B45309", hatch="//", alpha=0.9, label="Max Retracted Reqs")
    for b, v in zip(bars_ret, ret_vals):
        ax3_r.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#B45309")
    ax3_r.set_ylim(0, 11)
    ax3_r.set_ylabel("最大驱逐请求数 (Max Retracted)", fontsize=10, color="#B45309")
    ax3_r.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_both(fig, "fig2_8n_arch_comparison.png", out_dir, obsidian_dir, docs_dir)


def plot_fig3_mtp_boundary(
    data: dict,
    out_dir: Path,
    obsidian_dir: Path | None,
    docs_dir: Path | None = None,
) -> None:
    st = index_stages(data)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))
    fig.suptitle(
        "国产 910C 上 MTP (EAGLE / NextN) 真实收益边界与高并发反转拐点（4P+1×EP64, BPE非重复语料）",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )

    pts = [
        ("anchor_A1_8k1k_c1", "A1\nc=1"),
        ("anchor_A1_8k1k_c8", "A1\nc=8"),
        ("anchor_A1_8k1k_c64", "A1\nc=64"),
        ("anchor_A1_8k1k_c128", "A1\nc=128"),
        ("anchor_A3_2k1k_c64", "A3\nc=64"),
        ("anchor_A3_2k1k_c128", "A3\nc=128"),
        ("anchor_A3_2k1k_c256", "A3\nc=256"),
    ]
    mtp_groups = [
        ("14292", "无 MTP 基线 (#14292)", "#0F766E"),
        ("14298", "MTP1 (steps=1, draft=2, #14298, len=1.97)", "#2563EB"),
        ("14297", "MTP3 (steps=3, draft=4, #14297, len=3.76)", "#EA580C"),
    ]

    x = np.arange(len(pts))
    w = 0.26

    # Left: Output TPS
    for i, (jid, label, color) in enumerate(mtp_groups):
        vals = [st[(jid, k)]["out_tps"] for k, _ in pts]
        bars = ax1.bar(x + (i - 1) * w, vals, width=w, label=label, color=color, alpha=0.9)
        for idx, (b, v) in enumerate(zip(bars, vals)):
            if idx in (0, 4, 5, 6):
                ax1.text(b.get_x() + b.get_width() / 2, v + 25, f"{v:.0f}" if v >= 100 else f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax1.axvspan(4.5, 6.5, color="#FEE2E2", alpha=0.45, zorder=0)
    ax1.text(5.5, 2120, "高并发反转区 (无MTP反超+83%)", ha="center", fontsize=9, fontweight="bold", color="#B91C1C")
    ax1.annotate(
        "MTP1 甜点\n1,133.2 (+23.6%)",
        (4, st[("14298", "anchor_A3_2k1k_c64")]["out_tps"]),
        xytext=(-42, 34),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#1D4ED8",
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.9),
    )
    ax1.set_title("输出吞吐对比 Output Throughput (tok/s)", fontsize=11.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([p[1] for p in pts], fontsize=9)
    ax1.set_ylabel("Output Throughput (tok/s)", fontsize=10)
    ax1.set_ylim(0, 2320)
    ax1.legend(loc="upper left", fontsize=8.3)

    # Right: TPOT P50
    for i, (jid, label, color) in enumerate(mtp_groups):
        vals = [st[(jid, k)]["tpot_p50_ms"] for k, _ in pts]
        ax2.plot(x, vals, marker="o", linewidth=2.3, markersize=7, color=color, label=label)
        for idx, v in enumerate(vals):
            if idx in (0, 4, 5, 6):
                dy = 7 if (jid != "14297" or idx != 0) else -15
                if jid == "14298" and idx == 5:
                    dy = 8
                elif jid == "14297" and idx == 5:
                    dy = -15
                ax2.annotate(f"{v:.1f}", (idx, v), xytext=(-8, dy), textcoords="offset points", fontsize=8, fontweight="bold", color=color)

    ax2.axhline(50.0, color="#DC2626", linestyle="--", linewidth=1.2, alpha=0.8)
    ax2.text(0.05, 52.5, "50 ms SLA 线", color="#DC2626", fontsize=8.8, fontweight="bold")
    ax2.axvspan(4.5, 6.5, color="#FEE2E2", alpha=0.45, zorder=0)
    ax2.annotate(
        "c=1 TPOT -41.8%\n(45.5 → 26.5 ms)",
        (0, st[("14297", "anchor_A1_8k1k_c1")]["tpot_p50_ms"]),
        xytext=(24, -18),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#EA580C",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec="#EA580C", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#EA580C", lw=0.9),
    )
    ax2.set_title("单 Token 延迟 TPOT P50 (ms)  ← 越低越好", fontsize=11.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([p[1] for p in pts], fontsize=9)
    ax2.set_ylabel("TPOT P50 (ms)", fontsize=10)
    ax2.set_ylim(10, 168)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_both(fig, "fig3_mtp_boundary.png", out_dir, obsidian_dir, docs_dir)


def plot_fig4_agentx_radix_and_nonpd(
    data: dict,
    out_dir: Path,
    obsidian_dir: Path | None,
    docs_dir: Path | None = None,
) -> None:
    st = index_stages(data)
    hl = index_health(data)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))
    fig.suptitle(
        "真实多轮工作流 AgentX 32K 双专项闭环：生产路由 (Radix + Cache-Aware) 与 PD 分离 vs Non-PD",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )

    # Left: H1 RR vs H2 Radix+Cache-Aware (normalized / multi-metric bar)
    h1 = st[("14300", "agentx_replay")]
    h2 = st[("14301", "agentx_replay")]
    h1_hl = hl["14300"]
    h2_hl = hl["14301"]

    metrics_l = [
        ("SLA Goodput\n(×1000 req/s)", h1["sla_goodput_primary"] * 1000, h2["sla_goodput_primary"] * 1000, "4.75× ↑"),
        ("TPOT P99\n(ms, 越低越好)", h1["tpot_p99_ms"], h2["tpot_p99_ms"], "-13.3% ↓"),
        ("KV Xfer Mean\n(×10 s, 越低越好)", h1_hl["prefill_kv_xfer_avg_s"] * 10, h2_hl["prefill_kv_xfer_avg_s"] * 10, "1.18s→0.08s"),
        ("TTFT P50\n(s)", h1["ttft_p50_s"], h2["ttft_p50_s"], "-1.9%"),
        ("TTFT P99\n(s, 亲和偏斜)", h1["ttft_p99_s"], h2["ttft_p99_s"], "需有界溢出"),
    ]
    x1 = np.arange(len(metrics_l))
    w = 0.34
    v1 = [m[1] for m in metrics_l]
    v2 = [m[2] for m in metrics_l]
    b1 = ax1.bar(x1 - w / 2, v1, width=w, label="H1: 16机 RR + Radix Off (#14300, 328/328)", color="#64748B", alpha=0.9)
    b2 = ax1.bar(x1 + w / 2, v2, width=w, label="H2: 16机 Cache-Aware + Radix On (#14301, 329/329)", color="#2563EB", alpha=0.92)
    for idx, (r1, r2, note) in enumerate(zip(b1, b2, [m[3] for m in metrics_l])):
        ax1.text(r1.get_x() + r1.get_width() / 2, r1.get_height() + 1.2, f"{v1[idx]:.1f}", ha="center", va="bottom", fontsize=8)
        ax1.text(r2.get_x() + r2.get_width() / 2, r2.get_height() + 1.2, f"{v2[idx]:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1D4ED8")
        top_y = max(v1[idx], v2[idx]) + 5.8
        badge_fc = "#DCFCE7" if idx in (0, 1, 2) else ("#FEF3C7" if idx == 4 else "#F1F5F9")
        badge_ec = "#16A34A" if idx in (0, 1, 2) else ("#D97706" if idx == 4 else "#94A3B8")
        ax1.text(idx, top_y, note, ha="center", va="bottom", fontsize=8, fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc=badge_fc, ec=badge_ec, lw=0.7))

    ax1.set_title("16 机 (256D) AgentX 32K：实测 Radix 命中率 27.26%", fontsize=11.2, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([m[0] for m in metrics_l], fontsize=8.8)
    ax1.set_ylabel("指标数值（单位见横轴）", fontsize=10)
    ax1.set_ylim(0, 74)
    ax1.legend(loc="upper right", fontsize=8.2)

    # Right: Non-PD vs PD Disaggregation on AgentX 32K
    nonpd = st[("14302", "agentx_replay")]
    pd8 = st[("14303", "agentx_replay")]
    pd16 = st[("14300", "agentx_replay")]

    cats = ["Non-PD 4N EP64\n(#14302, 54/55)", "PD 4P4D EP64\n(#14303, 304/304)", "PD 8P8D 2×EP64\n(#14300, 328/328)"]
    tps_vals = [nonpd["out_tps"], pd8["out_tps"], pd16["out_tps"]]
    p50_vals = [nonpd["tpot_p50_ms"], pd8["tpot_p50_ms"], pd16["tpot_p50_ms"]]
    p99_vals = [nonpd["tpot_p99_ms"], pd8["tpot_p99_ms"], pd16["tpot_p99_ms"]]

    x2 = np.arange(len(cats))
    b_tps = ax2.bar(x2 - 0.22, tps_vals, width=0.38, color=["#DC2626", "#059669", "#1D4ED8"], alpha=0.9, label="Output TPS (tok/s, 左轴)")
    for b, v in zip(b_tps, tps_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 3, f"{v:.1f}\ntok/s", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("AgentX 输出吞吐 (tok/s)", fontsize=10)
    ax2.set_xlim(-0.55, 2.70)
    ax2.set_ylim(0, 155)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=9.2)
    ax2.set_title("AgentX 32K 闭环：Non-PD 混部 vs PD 分离（4.65×吞吐 / 30.5×更低P99）", fontsize=10.8, fontweight="bold")

    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    ax2_r.plot(x2 + 0.16, p99_vals, marker="D", markersize=8, linewidth=2.2, color="#B91C1C", label="TPOT P99 (ms, 右轴对数)")
    ax2_r.plot(x2 + 0.16, p50_vals, marker="o", markersize=7, linewidth=2.0, linestyle="--", color="#D97706", label="TPOT P50 (ms, 右轴对数)")
    ax2_r.set_yscale("log")
    ax2_r.set_ylim(20, 4500)
    ax2_r.set_ylabel("TPOT 延迟 (ms, 对数刻度)", fontsize=10, color="#B91C1C")
    for idx, (v50, v99) in enumerate(zip(p50_vals, p99_vals)):
        ax2_r.annotate(f"P99={v99:.1f}ms", (idx + 0.16, v99), xytext=(6, 5), textcoords="offset points", fontsize=8.2, fontweight="bold", color="#B91C1C")
        ax2_r.annotate(f"P50={v50:.1f}ms", (idx + 0.16, v50), xytext=(6, -13), textcoords="offset points", fontsize=8.0, color="#B45309")

    h_l, l_l = ax2.get_legend_handles_labels()
    h_r, l_r = ax2_r.get_legend_handles_labels()
    ax2.legend(h_l + h_r, l_l + l_r, loc="upper center", fontsize=8.0)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_both(fig, "fig4_agentx_radix_and_nonpd.png", out_dir, obsidian_dir, docs_dir)


def plot_fig5_l4_hardware(
    data: dict,
    out_dir: Path,
    obsidian_dir: Path | None,
    docs_dir: Path | None = None,
) -> None:
    hl = index_health(data)
    order = [
        ("14281", "2P2D EP32\n(#14281)"),
        ("14287", "2P4D EP64\n(#14287)"),
        ("14292", "4P4D 1×EP64\n(#14292)"),
        ("14296", "4P4D 2×EP32\n(#14296)"),
        ("14297", "4P4D MTP3\n(#14297)"),
        ("14298", "4P4D MTP1\n(#14298)"),
        ("14300", "8P8D RR\n(#14300)"),
        ("14301", "8P8D Radix\n(#14301)"),
        ("14302", "Non-PD 4N\n(#14302)"),
        ("14304", "6P2D EP32\n(#14304)"),
    ]

    fig, ax = plt.subplots(figsize=(15.0, 5.8))
    x = np.arange(len(order))
    w = 0.20

    hbm = [hl[j]["hbm_max_pct"] for j, _ in order]
    aic = [hl[j]["aicore_mean_pct"] for j, _ in order]
    aiv = [hl[j]["aivector_mean_pct"] for j, _ in order]
    bw = [hl[j]["hbm_bw_max_pct"] for j, _ in order]

    b1 = ax.bar(x - 1.5 * w, hbm, width=w, label="HBM 峰值占比 (%)", color="#1D4ED8", alpha=0.9)
    b2 = ax.bar(x - 0.5 * w, aic, width=w, label="AICore 均值利用率 (%)", color="#059669", alpha=0.9)
    b3 = ax.bar(x + 0.5 * w, aiv, width=w, label="AIVector 均值利用率 (%)", color="#D97706", alpha=0.9)
    b4 = ax.bar(x + 1.5 * w, bw, width=w, label="HBM 带宽峰值利用率 (%)", color="#7C3AED", alpha=0.9)

    for bars in (b1, b2, b3, b4):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_title(
        "L4 Decode NPU 硬件画像对比（5s 遥测汇总：HBM / AICore / AIVector / HBM BW）",
        fontsize=13.5,
        fontweight="bold",
        pad=10,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=9)
    ax.set_ylabel("利用率 / 占用率 (%)", fontsize=10.5)
    ax.set_ylim(0, 108)
    ax.legend(loc="upper right", ncol=4, fontsize=9)

    fig.tight_layout()
    save_both(fig, "fig5_l4_hardware_profile.png", out_dir, obsidian_dir, docs_dir)


def emit_full_markdown_table(data: dict, out_path: Path) -> None:
    def sort_key(r: dict):
        stage = r["stage"]
        is_agx = 1 if stage.startswith("agentx") else 0
        fam = stage.split("_")[1] if "_" in stage else stage
        return (int(r["job_id"]), is_agx, fam, r.get("concurrency") or 0)

    rows = sorted(data["stages"], key=sort_key)
    lines = [
        "| Job | Group | Topo | Stage | Conc | Strict OK (Trunc) | Out TPS | TPS/Die (All / D) | TTFT P50 / P90 / P99 (s) | TPOT P50 / P90 / P99 (ms) | SLA Goodput (50 / 80ms) | MTP Len |",
        "| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        mtp = f"{r['avg_accept_length']:.2f}" if r.get("avg_accept_length") is not None else "-"
        conc = str(r["concurrency"]) if r.get("concurrency") is not None else "-"
        lines.append(
            f"| `{r['job_id']}` | `{r['group']}` | {r['topo']} | `{r['stage']}` | {conc} "
            f"| {r['strict_ok']}/{r['total_requests']} ({r['truncated']}) "
            f"| **{r['out_tps']:.1f}** "
            f"| {r['tps_per_total_die']:.2f} / {r['tps_per_decode_die']:.2f} "
            f"| {r['ttft_p50_s']:.2f} / {r['ttft_p90_s']:.2f} / {r['ttft_p99_s']:.2f} "
            f"| {r['tpot_p50_ms']:.1f} / {r['tpot_p90_ms']:.1f} / {r['tpot_p99_ms']:.1f} "
            f"| {r['sla_goodput_primary']:.3f} / {r['sla_goodput_aux_80ms']:.3f} ({r['sla_rule']}) "
            f"| {mtp} |"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Emitted {len(rows)} rows to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default="results/overnight_summary_20261223.json")
    parser.add_argument("--out-dir", default="results/figures")
    parser.add_argument("--obsidian-dir", default="")
    parser.add_argument("--docs-dir", default="")
    parser.add_argument("--emit-table", default="")
    args = parser.parse_args()

    setup_style()
    data = json.loads(Path(args.json).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    obs_dir = Path(args.obsidian_dir) if args.obsidian_dir else None
    docs_dir = Path(args.docs_dir) if args.docs_dir else None

    plot_fig1_scaling_pareto(data, out_dir, obs_dir, docs_dir)
    plot_fig2_8n_arch(data, out_dir, obs_dir, docs_dir)
    plot_fig3_mtp_boundary(data, out_dir, obs_dir, docs_dir)
    plot_fig4_agentx_radix_and_nonpd(data, out_dir, obs_dir, docs_dir)
    plot_fig5_l4_hardware(data, out_dir, obs_dir, docs_dir)
    if args.emit_table:
        emit_full_markdown_table(data, Path(args.emit_table))


if __name__ == "__main__":
    main()
