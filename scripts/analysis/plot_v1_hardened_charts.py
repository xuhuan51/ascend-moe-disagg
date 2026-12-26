#!/usr/bin/env python3
"""Generate v1.0 hardened charts (zero 2K/1K in headline panels):
- fig11_fair_pd_vs_nonpd_4n_8n.png
- fig12_16n_topology_sla_goodput.png
- fig13_ep64_operator_attribution_eplb_tax.png
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _style():
    plt.rcParams.update({
        "figure.dpi": 160,
        "savefig.dpi": 180,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
    })


def plot_fig11_fair_pd(out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel A: Same-resource AgentX 32K Throughput
    ax = axes[0]
    groups = ["4 Nodes (64 Dies)", "8 Nodes (128 Dies)"]
    nonpd = [23.0, 34.1]
    pd = [77.4, 107.0]
    x = np.arange(len(groups))
    w = 0.34
    b1 = ax.bar(x - w / 2, nonpd, w, label="Non-PD Colocated", color="#94a3b8")
    b2 = ax.bar(x + w / 2, pd, w, label="PD Disaggregated", color="#2563eb")
    for i, (v1, v2) in enumerate(zip(nonpd, pd)):
        ax.text(x[i] - w / 2, v1 + 2.5, f"{v1:.1f}", ha="center", va="bottom", fontsize=9)
        ax.text(x[i] + w / 2, v2 + 2.5, f"{v2:.1f}\n({v2/v1:.2f}x)", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1d4ed8")
    ax.set_xticks(x, groups)
    ax.set_ylabel("Output Throughput (tok/s)")
    ax.set_title("(a) Identical Hardware: AgentX 32K")
    ax.set_ylim(0, 132)
    ax.legend(frameon=False, loc="upper left")

    # Panel B: Identical 8N (128D) 8K/1K Poisson QPS SLA Goodput
    ax = axes[1]
    qps_labels = ["8K/1K\n0.50 QPS", "8K/1K\n1.00 QPS"]
    gp_nonpd = [0.024, 0.037]
    gp_pd = [0.264, 0.458]
    x = np.arange(len(qps_labels))
    ax.bar(x - w / 2, gp_nonpd, w, label="8N Non-PD 2xEP64", color="#94a3b8")
    ax.bar(x + w / 2, gp_pd, w, label="8N PD 4P4D", color="#059669")
    for i, (v1, v2) in enumerate(zip(gp_nonpd, gp_pd)):
        ax.text(x[i] - w / 2, v1 + 0.012, f"{v1:.3f}\n(<10% SLA)", ha="center", va="bottom", fontsize=8.5, color="#475569")
        ax.text(x[i] + w / 2, v2 + 0.012, f"{v2:.3f}\n(100% SLA, {v2/v1:.1f}x)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#047857")
    ax.set_xticks(x, qps_labels)
    ax.set_ylabel("SLA Goodput (req/s, 8s TTFT / 50ms TPOT)")
    ax.set_title("(b) Identical 8N (128D): 8K/1K Poisson SLA")
    ax.set_ylim(0, 0.58)
    ax.legend(frameon=False, loc="upper left")

    # Panel C: Identical 8N (128D) Saturation Anchors (Zero 2K/1K)
    ax = axes[2]
    wk = ["8K/1K\nc=128", "16K/1K\nc=64", "4K/4K\nc=64"]
    t_nonpd = [678.7, 339.5, 1112.8]
    t_pd = [839.5, 399.4, 1161.9]
    x = np.arange(len(wk))
    ax.bar(x - w / 2, t_nonpd, w, label="8N Non-PD 2xEP64", color="#94a3b8")
    ax.bar(x + w / 2, t_pd, w, label="8N PD 4P4D", color="#2563eb")
    for i, (v1, v2) in enumerate(zip(t_nonpd, t_pd)):
        pct = (v2 / v1 - 1.0) * 100.0
        ax.text(x[i] - w / 2, v1 + 22, f"{v1:.0f}", ha="center", va="bottom", fontsize=8.5)
        ax.text(x[i] + w / 2, v2 + 22, f"{v2:.0f}\n(+{pct:.1f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1d4ed8")
    ax.set_xticks(x, wk)
    ax.set_ylabel("Output Throughput (tok/s)")
    ax.set_title("(c) Identical 8N (128D): Long-Context Anchors")
    ax.set_ylim(0, 1400)
    ax.legend(frameon=False, loc="upper left")

    fig.suptitle("Same-Resource PD Disaggregation vs Non-PD Colocated on Ascend 910C (GLM-5.3 750B)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig12_16n_topology(out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0, 1.15]})
    c_4p = "#64748b"
    c_8p_clean = "#0ea5e9"
    c_12p = "#2563eb"
    c_8p_full = "#059669"

    # Panel A: Controlled Single-Variable Clean 3-Topology Saturation (zero confounders)
    ax = axes[0]
    wls = ["16K/1K\nc=128", "8K/1K\nc=128", "8K/1K\nc=256", "4K/4K\nc=128"]
    v4 = [428.4, 778.4, 901.5, 1483.2]
    v8c = [726.9, 1061.2, 1445.1, 1487.0]
    v12 = [703.4, 1000.8, 1307.7, 1484.3]
    x = np.arange(len(wls))
    w = 0.26
    ax.bar(x - w, v4, w, label="4P12D Clean", color=c_4p)
    ax.bar(x, v8c, w, label="8P8D Clean (#16009)", color=c_8p_clean)
    ax.bar(x + w, v12, w, label="12P4D Clean", color=c_12p)
    for i in range(len(wls)):
        ax.text(x[i] - w, v4[i] + 24, f"{v4[i]:.0f}", ha="center", va="bottom", fontsize=7.6)
        ax.text(x[i], v8c[i] + 24, f"{v8c[i]:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0369a1")
        ax.text(x[i] + w, v12[i] + 24, f"{v12[i]:.0f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x, wls, fontsize=8.5)
    ax.set_ylabel("Saturation Output (tok/s)")
    ax.set_title("(a) Controlled Clean 3-Topology Saturation")
    ax.set_ylim(0, 1820)
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")

    # Panel B: Sustained Steady-State (dispatch >= 3x E2E) vs Short-Burst 8K/1K SLA Goodput
    ax = axes[1]
    labels = ["8P8D Clean\n1.0 QPS Steady\n(N=220)", "8P8D Clean\n1.5 QPS Steady\n(N=330)", "12P4D Clean\n1.5 QPS Burst\n(N=64, #15236)", "12P4D Clean\n1.5 QPS Steady\n(N=330, #16011)"]
    gp_vals = [0.880, 0.853, 1.125, 0.005]
    bar_colors = [c_8p_clean, c_8p_clean, "#93c5fd", "#dc2626"]
    x = np.arange(len(labels))
    ax.bar(x, gp_vals, 0.56, color=bar_colors)
    notes = [
        "0.880\n(82.7% SLA\nTPOT 47.4ms)",
        "0.853\n(52.4% SLA\nTPOT 46.8ms)",
        "1.125*\n(75.0% burst\nTPOT 47.3ms)",
        "0.005\n(0.3% SLA!\nTPOT 57.6ms)",
    ]
    for i, (v, note) in enumerate(zip(gp_vals, notes)):
        col = "#dc2626" if i == 3 else ("#0369a1" if i < 2 else "#475569")
        ax.text(x[i], v + 0.03, note, ha="center", va="bottom", fontsize=7.6, fontweight="bold" if i != 2 else "normal", color=col)
    ax.set_xticks(x, labels, fontsize=7.6)
    ax.set_ylabel("8s/50ms SLA Goodput (req/s)")
    ax.set_title("(b) 8K/1K: Steady-State Exposes 12P4D Cliff")
    ax.set_ylim(0, 1.48)

    # Panel C: Matched Uncensored 4-Arm AgentX 32K (ALL 409/409 Strict OK, 194,545 out tok)
    ax = axes[2]
    topos = ["4P12D\nClean\n(#16010)", "8P8D\nClean\n(#16009)", "12P4D\nClean\n(#16011)", "8P8D\nFull-Stack\n(#15304)"]
    tps = [78.8, 86.4, 87.2, 172.0]
    gp = [0.038, 0.053, 0.051, 0.279]
    x = np.arange(len(topos))
    ax.bar(x, tps, 0.54, color=[c_4p, c_8p_clean, c_12p, c_8p_full])
    for i, (t, g) in enumerate(zip(tps, gp)):
        extra = f"\n(1.99x tps | 5.26x GP)" if i == 3 else ""
        ax.text(
            x[i], t + 4,
            f"{t:.1f} tok/s\nGP: {g:.3f} req/s{extra}",
            ha="center", va="bottom", fontsize=7.8,
            fontweight="bold" if i == 3 else "normal",
            color="#047857" if i == 3 else "#1e293b",
        )
    ax.set_xticks(x, topos, fontsize=8.3)
    ax.set_ylabel("AgentX 32K Output (tok/s)")
    ax.set_title("(c) Matched Uncensored AgentX (All 409/409)")
    ax.set_ylim(0, 232)

    fig.suptitle("16-Node (256-Die) Controlled Audit: Clean 3-Topology Saturation, Steady-State SLA Cliff & Matched 409/409 AgentX", fontsize=12.4, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig13_ep64_attribution(out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.1), gridspec_kw={"width_ratios": [1.38, 1.05]})

    # Panel A: Stacked per-step hardware kernel breakdown (all 64 Dies msprof, 4 arms)
    ax = axes[0]
    configs = [
        "bs=16/DP\nEPLB OFF\n(4 exp/Die)",
        "bs=64/DP\nEPLB OFF\n(4 exp/Die, Bal=0.258)",
        "bs=64/DP\nEPLB RED0\n(4 exp/Die, Bal=0.426)",
        "bs=64/DP\nEPLB RED64\n(5 exp/Die, Bal=0.556)",
    ]
    cats = [
        ("Dense/MLA/Shared Q-MatMul", [15.21, 14.20, 14.65, 13.47], "#1d4ed8"),
        ("Attention (SparseFA+Idx)", [6.37, 13.11, 13.27, 13.04], "#0ea5e9"),
        ("MoE Routed GroupedMatmul", [6.23, 9.67, 9.56, 11.46], "#dc2626"),
        ("DeepEP Dispatch + Combine", [9.94, 9.20, 8.11, 7.68], "#f59e0b"),
        ("TP/DP Collective (HCCL)", [15.14, 7.71, 7.61, 7.12], "#8b5cf6"),
        ("SwiGLU + Quant/Norm + Other", [15.73, 16.68, 17.30, 17.16], "#94a3b8"),
    ]
    x = np.arange(len(configs))
    bottom = np.zeros(len(configs))
    for label, vals, color in cats:
        arr = np.array(vals)
        ax.bar(x, arr, 0.56, bottom=bottom, label=label, color=color)
        for i, v in enumerate(arr):
            if v >= 5.8:
                ax.text(x[i], bottom[i] + v / 2, f"{v:.1f}ms", ha="center", va="center", color="white", fontsize=8.2, fontweight="bold")
        bottom += arr
    for i, tot in enumerate(bottom):
        ax.text(x[i], tot + 1.1, f"Sum: {tot:.2f} ms", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax.set_xticks(x, configs, fontsize=8.6)
    ax.set_ylabel("Kernel Duration per Decode Step (ms)")
    ax.set_title("(a) All-64-Die msprof Silicon Attribution (4 Arms)")
    ax.set_ylim(0, 88)
    ax.legend(frameon=False, fontsize=8.0, loc="upper right", ncol=2)

    # Panel B: Causal Control at bs=64/DP — RED0 (4 exp/Die) vs RED64 (5 exp/Die) Delta vs EPLB OFF
    ax = axes[1]
    items = [
        "DeepEP\nDispatch",
        "DeepEP\nCombine",
        "TP/DP\nHCCL",
        "GroupedMatmul\n(MoE GEMM)",
        "Net\nKernel-Sum",
    ]
    d_red0 = [-0.69, -0.40, -0.10, -0.11, -0.06]
    d_red64 = [-0.71, -0.81, -0.59, +1.79, -0.63]
    x = np.arange(len(items))
    w = 0.36
    ax.axhline(0, color="#334155", linewidth=1.0)
    b0 = ax.bar(x - w / 2, d_red0, w, label="EPLB RED0 (4 exp/Die, perm-only)", color="#059669")
    b1 = ax.bar(x + w / 2, d_red64, w, label="EPLB RED64 (5 exp/Die, +64 red.)", color="#2563eb")
    # Highlight the redundant-expert GroupedMatmul jump in crimson
    b1[3].set_color("#dc2626")
    for i, (v0, v1) in enumerate(zip(d_red0, d_red64)):
        ax.text(x[i] - w / 2, v0 + (0.07 if v0 >= 0 else -0.07), f"{v0:+.2f}",
                ha="center", va="bottom" if v0 >= 0 else "top", fontsize=8.4, fontweight="bold", color="#047857")
        c1 = "#dc2626" if i == 3 else "#1d4ed8"
        ax.text(x[i] + w / 2, v1 + (0.07 if v1 >= 0 else -0.07), f"{v1:+.2f}",
                ha="center", va="bottom" if v1 >= 0 else "top", fontsize=8.4, fontweight="bold", color=c1)
    ax.annotate("Zero GEMM tax\nwhen 4 exp/Die", xy=(3 - w / 2, -0.11), xytext=(2.05, 0.95),
                arrowprops=dict(arrowstyle="->", color="#047857", lw=1.1),
                fontsize=8.0, fontweight="bold", color="#047857", ha="center")
    ax.set_xticks(x, items, fontsize=8.6)
    ax.set_ylabel("Kernel-Sum Delta vs EPLB OFF (ms / step)")
    ax.set_title("(b) bs=64/DP Causal Control: RED0 vs RED64")
    ax.set_ylim(-1.25, 2.35)
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")

    fig.suptitle("P3 All-64-Die EP64 Attribution: RED0 Control Isolates +1.79 ms GroupedMatmul Tax to +64 Redundant Experts", fontsize=11.8, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs-dir", default="docs/figures")
    parser.add_argument("--results-dir", default="results/figures")
    parser.add_argument("--extra-dir", default="")
    args = parser.parse_args()

    _style()
    docs_dir = Path(args.docs_dir)
    results_dir = Path(args.results_dir)
    extra_dir = Path(args.extra_dir) if args.extra_dir else None

    targets = [
        ("fig11_fair_pd_vs_nonpd_4n_8n.png", plot_fig11_fair_pd),
        ("fig12_16n_topology_sla_goodput.png", plot_fig12_16n_topology),
        ("fig13_ep64_operator_attribution_eplb_tax.png", plot_fig13_ep64_attribution),
    ]
    for fname, fn in targets:
        p = docs_dir / fname
        fn(p)
        results_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, results_dir / fname)
        if extra_dir:
            extra_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, extra_dir / fname)
        print("Wrote", p)


if __name__ == "__main__":
    main()
