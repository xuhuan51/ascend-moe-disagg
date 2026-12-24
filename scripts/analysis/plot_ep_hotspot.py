"""Plot L3 EP expert hotspot heatmap, 64-rank load skew, and per-layer skew curve."""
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
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default="results/l3_ep_hotspot_profile.json", help="Extracted EP hotspot summary JSON")
    parser.add_argument("--out", default="results/figures/fig6_ep_hotspot.png")
    parser.add_argument("--obsidian-out", default="")
    parser.add_argument("--docs-out", default="")
    args = parser.parse_args()

    setup_style()
    data = json.loads(Path(args.json).read_text(encoding="utf-8"))
    mat = np.array(data["layer_expert_counts"], dtype=np.float64)  # [num_layers, num_experts]
    n_layers, n_experts = mat.shape
    ep_size = int(data.get("ep_size", 64))
    experts_per_rank = n_experts // ep_size

    # Normalize each layer by its mean (>0) to show hotspot ratio (x mean)
    layer_means = np.maximum(mat.mean(axis=1, keepdims=True), 1e-9)
    norm_mat = mat / layer_means  # [L, E], ratio vs uniform

    # Aggregate across all MoE layers per EP rank (trivial mapping: 4 consecutive experts per rank)
    rank_layer_loads = mat.reshape(n_layers, ep_size, experts_per_rank).sum(axis=2)  # [L, 64]
    rank_total = rank_layer_loads.sum(axis=0)  # [64]
    rank_ratio = rank_total / max(rank_total.mean(), 1e-9)

    layer_expert_skew = norm_mat.max(axis=1)  # per-layer max_expert / mean_expert
    layer_rank_means = np.maximum(rank_layer_loads.mean(axis=1), 1e-9)
    layer_rank_skew = rank_layer_loads.max(axis=1) / layer_rank_means

    fig = plt.figure(figsize=(17.5, 6.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.15, 1.0], wspace=0.26)
    fig.suptitle(
        f"GLM-5.3 W8A8 (EP64, 4P+1×EP64 #14310) L3 专家热点与负载偏斜画像 — 总计 {int(mat.sum()):,} 次专家路由",
        fontsize=13.8,
        fontweight="bold",
        y=0.99,
    )

    # Panel 1: Layer x 256 Expert Hotspot Heatmap
    ax1 = fig.add_subplot(gs[0, 0])
    vmax = min(float(np.percentile(norm_mat, 99.5)), 8.0)
    im = ax1.imshow(norm_mat, aspect="auto", cmap="inferno", vmin=0.0, vmax=max(vmax, 3.0), interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
    cbar.set_label("相对均值热度倍率 (× Layer Mean)", fontsize=9.5)
    ax1.set_title(f"{n_layers} MoE 层 × {n_experts} 路由专家热度分布", fontsize=11.2, fontweight="bold", pad=8)
    ax1.set_xlabel("专家编号 (Expert ID 0–255)", fontsize=10)
    ax1.set_ylabel("MoE 层索引 (Layer Index)", fontsize=10)
    ax1.grid(False)

    # Panel 2: 64 EP Rank Load Distribution (colored by 4 Decode nodes)
    ax2 = fig.add_subplot(gs[0, 1])
    node_colors = ["#1D4ED8", "#059669", "#D97706", "#7C3AED"]
    ranks = np.arange(ep_size)
    bar_colors = [node_colors[r // 16] for r in ranks]
    ax2.bar(ranks, rank_ratio, color=bar_colors, width=0.82, alpha=0.9)
    ax2.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.3, label="理想均衡线 (1.0×)")
    max_r = int(np.argmax(rank_ratio))
    min_r = int(np.argmin(rank_ratio))
    ax2.annotate(
        f"最热 Rank {max_r}\n{rank_ratio[max_r]:.2f}× 均值",
        (max_r, rank_ratio[max_r]),
        xytext=(6, 6) if max_r < 48 else (-72, 6),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#B91C1C",
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.9),
    )
    # Legend for 4 nodes
    for ni, nc in enumerate(node_colors):
        ax2.bar([], [], color=nc, label=f"Decode Node {ni} (EP {ni*16}-{ni*16+15})")
    ax2.set_title(
        f"64 EP Rank 全层累计负载分布 (Max/Mean={rank_ratio.max():.2f}×, Max/Min={rank_ratio.max()/max(rank_ratio.min(),1e-9):.2f}×)",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax2.set_xlabel("EP Rank ID (0–63, 每 Rank 含 4 专家)", fontsize=10)
    ax2.set_ylabel("相对均值负载倍率 (× Mean)", fontsize=10)
    ax2.set_xlim(-1, ep_size)
    ax2.set_ylim(0, max(float(rank_ratio.max()) * 1.28, 1.5))
    ax2.legend(loc="upper right", fontsize=7.6, ncol=2)

    # Panel 3: Per-Layer Skew Curve (Expert Max/Mean & Rank Max/Mean)
    ax3 = fig.add_subplot(gs[0, 2])
    layers = np.arange(n_layers)
    ax3.plot(layers, layer_expert_skew, color="#DC2626", linewidth=1.8, label=f"单专家 Max/Mean (均值 {layer_expert_skew.mean():.2f}×)")
    ax3.plot(layers, layer_rank_skew, color="#1D4ED8", linewidth=2.0, label=f"EP Rank Max/Mean (均值 {layer_rank_skew.mean():.2f}×)")
    ax3.axhline(1.0, color="#64748B", linestyle=":", linewidth=1.1)
    peak_l = int(np.argmax(layer_rank_skew))
    ax3.annotate(
        f"最偏斜层 L{peak_l}\nRank {layer_rank_skew[peak_l]:.2f}×",
        (peak_l, layer_rank_skew[peak_l]),
        xytext=(-52, 10) if peak_l > n_layers // 2 else (10, 10),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#1D4ED8",
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.9),
    )
    ax3.set_title("逐层负载偏斜度曲线 (全窗口累计)", fontsize=11.0, fontweight="bold", pad=8)
    ax3.set_xlabel("MoE 层索引 (Layer Index)", fontsize=10)
    ax3.set_ylabel("偏斜倍数 (Max / Mean)", fontsize=10)
    ax3.set_ylim(0, max(float(layer_expert_skew.max()) * 1.15, 4.0))
    ax3.legend(loc="upper right", fontsize=8.3)

    fig.subplots_adjust(left=0.045, right=0.98, top=0.88, bottom=0.10, wspace=0.25)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=220, bbox_inches="tight", pad_inches=0.18)
    if args.obsidian_out:
        obs_p = Path(args.obsidian_out)
        obs_p.parent.mkdir(parents=True, exist_ok=True)
        if obs_p.resolve() != out_p.resolve():
            shutil.copy2(out_p, obs_p)
    if args.docs_out:
        docs_p = Path(args.docs_out)
        docs_p.parent.mkdir(parents=True, exist_ok=True)
        if docs_p.resolve() != out_p.resolve():
            shutil.copy2(out_p, docs_p)
    plt.close(fig)
    print(f"Saved EP hotspot chart: {out_p}")


if __name__ == "__main__":
    main()
