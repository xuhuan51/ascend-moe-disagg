#!/usr/bin/env python3
"""Analyze Ascend 910C msprof outputs (op_statistic & communication_statistic) across all EP64 dies.

Produces:
  1. Per-category hardware execution breakdown (us & %) averaged across all dies
  2. Cross-rank straggler skew (Min / Mean / P90 / Max / Max-over-Mean) for every key op
  3. Quantitative Amdahl ceiling for EPLB (given routed MoE GroupedMatmul + Combine/SwiGLU fractions)
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

OP_CATEGORIES = [
    ("MoE Routed GEMM (GroupedMatmul)", lambda op: "groupedmatmul" in op.lower()),
    ("DeepEP All2All Dispatch", lambda op: "dispatch" in op.lower()),
    ("DeepEP All2All Combine", lambda op: "combine" in op.lower()),
    ("MoE SwiGLU Activation", lambda op: "swiglu" in op.lower()),
    ("Dense / MLA / Shared Q-MatMul", lambda op: any(k in op.lower() for k in ("quantbatchmatmul", "matmul", "bmm"))),
    ("Attention (MLA / FIA / Indexer)", lambda op: any(k in op.lower() for k in ("flashattention", "indexer", "rope", "split_qk", "attention"))),
    ("TP/DP Collective (HCCL)", lambda op: op.lower().startswith("hcom_") or "allgather" in op.lower() or "reducescatter" in op.lower() or "allreduce" in op.lower()),
    ("Quant / Norm / Routing", lambda op: any(k in op.lower() for k in ("quant", "norm", "gating", "topk"))),
]


def categorize_op(op_type: str) -> str:
    for label, pred in OP_CATEGORIES:
        if pred(op_type):
            return label
    return "Memory / Layout / Other"


def parse_single_die(
    prof_output_dir: Path,
    *,
    moe_layers: int = 75,
    total_layers: int = 78,
) -> dict | None:
    op_files = sorted(prof_output_dir.glob("op_statistic_*.csv"))
    if not op_files:
        return None
    op_times: dict[str, float] = defaultdict(float)
    op_counts: dict[str, int] = defaultdict(int)
    cat_times: dict[str, float] = defaultdict(float)
    device_id = None

    with op_files[-1].open("r", encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            op = (row.get("OP Type") or "").strip()
            if not op:
                continue
            if device_id is None:
                device_id = row.get("Device_id", "")
            tot = float(row.get("Total Time(us)") or 0.0)
            cnt = int(float(row.get("Count") or 0))
            op_times[op] += tot
            op_counts[op] += cnt
            cat_times[categorize_op(op)] += tot

    op_stat_types = set(op_times.keys())
    comm_files = sorted(prof_output_dir.glob("communication_statistic_*.csv"))
    if comm_files:
        with comm_files[-1].open("r", encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                op = (row.get("OP Type") or "").strip()
                if not op or op in op_stat_types:
                    # Avoid double-counting HCCL ops already exported in op_statistic_*.csv
                    continue
                tot = float(row.get("Total Time(us)") or 0.0)
                cnt = int(float(row.get("Count") or 0))
                op_times[op] += tot
                op_counts[op] += cnt
                cat_times[categorize_op(op)] += tot

    total_us = sum(op_times.values())
    if total_us <= 0:
        return None
    # Estimate full decode steps strictly using MoE-layer-only ops (/ moe_layers) first.
    # SparseFlashAttention runs on ALL total_layers (dense + MoE), so dividing it by moe_layers
    # would systematically understate per-step durations by moe_layers / total_layers (-3.85% on 75/78).
    moe_calls = max(
        op_counts.get("MoeLowLatencyDispatchV2", 0),
        op_counts.get("MoeLowLatencyCombineV2", 0),
    )
    attn_calls = op_counts.get("SparseFlashAttention", 0)
    if moe_calls >= max(1, moe_layers // 2):
        est_steps = moe_calls / float(moe_layers)
        est_steps_source = f"deepep_{moe_layers}_moe_layers"
    elif attn_calls >= max(1, total_layers // 2):
        est_steps = attn_calls / float(total_layers)
        est_steps_source = f"attention_{total_layers}_total_layers"
    else:
        est_steps = 1.0
        est_steps_source = "fallback_1"
    return {
        "dir": str(prof_output_dir),
        "device_id": device_id,
        "total_us": total_us,
        "est_steps": est_steps,
        "est_steps_source": est_steps_source,
        "op_times_us": dict(op_times),
        "op_counts": dict(op_counts),
        "cat_times_us": dict(cat_times),
    }


def summarize_window(
    window_dir: Path,
    label: str,
    *,
    moe_layers: int = 75,
    total_layers: int = 78,
    wall_tpot_ms: float | None = None,
) -> dict:
    out_dirs = sorted(p.parent for p in window_dir.rglob("op_statistic_*.csv"))
    dies = []
    for d in out_dirs:
        parsed = parse_single_die(d, moe_layers=moe_layers, total_layers=total_layers)
        if parsed is not None:
            dies.append(parsed)
    if not dies:
        return {"label": label, "dies": 0, "error": f"No op_statistic CSVs under {window_dir}"}

    # Normalize each die's totals per estimated 75-layer step so partial/multi-step captures are comparable
    cat_per_step: dict[str, list[float]] = defaultdict(list)
    op_per_step: dict[str, list[float]] = defaultdict(list)
    total_per_step: list[float] = []

    all_cats = sorted({c for d in dies for c in d["cat_times_us"]})
    all_ops = sorted({o for d in dies for o in d["op_times_us"]})

    for d in dies:
        s = max(d["est_steps"], 1e-6)
        total_per_step.append(d["total_us"] / s)
        for c in all_cats:
            cat_per_step[c].append(d["cat_times_us"].get(c, 0.0) / s)
        for o in all_ops:
            op_per_step[o].append(d["op_times_us"].get(o, 0.0) / s)

    mean_step_us = statistics.mean(total_per_step)
    max_step_us = max(total_per_step)

    def dist_stats(vals: list[float]) -> dict:
        sv = sorted(vals)
        mn = statistics.mean(sv)
        p90 = sv[min(len(sv) - 1, int(len(sv) * 0.90))]
        return {
            "min_ms": round(sv[0] / 1000.0, 3),
            "mean_ms": round(mn / 1000.0, 3),
            "p90_ms": round(p90 / 1000.0, 3),
            "max_ms": round(sv[-1] / 1000.0, 3),
            "max_over_mean": round(sv[-1] / mn, 3) if mn > 0 else 0.0,
            "share_pct": round(mn / mean_step_us * 100.0, 2) if mean_step_us > 0 else 0.0,
        }

    cats = {c: dist_stats(cat_per_step[c]) for c in all_cats}
    cats_sorted = dict(sorted(cats.items(), key=lambda kv: kv[1]["mean_ms"], reverse=True))

    ops = {o: dist_stats(op_per_step[o]) for o in all_ops}
    top_ops = dict(sorted(ops.items(), key=lambda kv: kv[1]["mean_ms"], reverse=True)[:15])

    # Amdahl ceiling for EPLB:
    # Ideal EPLB can eliminate straggler excess on Routed MoE GEMM (GroupedMatmul)
    # and (at most) the straggler-induced portion of MoE SwiGLU + Combine tail wait.
    gemm_share = cats.get("MoE Routed GEMM (GroupedMatmul)", {}).get("share_pct", 0.0) / 100.0
    gemm_skew = cats.get("MoE Routed GEMM (GroupedMatmul)", {}).get("max_over_mean", 1.0)
    swiglu_share = cats.get("MoE SwiGLU Activation", {}).get("share_pct", 0.0) / 100.0
    combine_share = cats.get("DeepEP All2All Combine", {}).get("share_pct", 0.0) / 100.0
    dispatch_share = cats.get("DeepEP All2All Dispatch", {}).get("share_pct", 0.0) / 100.0

    # Conservative ceiling: perfectly eliminating GroupedMatmul rank skew (Max -> Mean)
    gemm_straggler_frac = gemm_share * max(0.0, 1.0 - 1.0 / max(gemm_skew, 1.0))
    # Upper-bound ceiling: eliminating ALL rank skew on GroupedMatmul + SwiGLU + Combine
    comb_skew = cats.get("DeepEP All2All Combine", {}).get("max_over_mean", 1.0)
    swiglu_skew = cats.get("MoE SwiGLU Activation", {}).get("max_over_mean", 1.0)
    upper_straggler_frac = (
        gemm_straggler_frac
        + swiglu_share * max(0.0, 1.0 - 1.0 / max(swiglu_skew, 1.0))
        + combine_share * max(0.0, 1.0 - 1.0 / max(comb_skew, 1.0))
    )

    amdahl = {
        "routed_gemm_share_pct": round(gemm_share * 100.0, 2),
        "routed_gemm_max_over_mean": gemm_skew,
        "deepep_comm_total_share_pct": round((dispatch_share + combine_share) * 100.0, 2),
        "swiglu_share_pct": round(swiglu_share * 100.0, 2),
        "conservative_eplb_ceiling_pct": round((1.0 / max(1.0 - gemm_straggler_frac, 1e-6) - 1.0) * 100.0, 2),
        "upper_bound_eplb_ceiling_pct": round((1.0 / max(1.0 - upper_straggler_frac, 1e-6) - 1.0) * 100.0, 2),
    }

    step_sources = sorted({d["est_steps_source"] for d in dies})
    mean_step_ms = round(mean_step_us / 1000.0, 3)
    res = {
        "label": label,
        "dies": len(dies),
        "moe_layers": moe_layers,
        "total_layers": total_layers,
        "est_steps_median": round(statistics.median(d["est_steps"] for d in dies), 2),
        "est_steps_source": step_sources[0] if len(step_sources) == 1 else ",".join(step_sources),
        "step_kernel_sum_mean_ms": mean_step_ms,
        "step_kernel_sum_max_ms": round(max_step_us / 1000.0, 3),
        "categories": cats_sorted,
        "top_ops": top_ops,
        "amdahl_eplb_model": amdahl,
    }
    if wall_tpot_ms is not None and wall_tpot_ms > 0:
        res["wall_tpot_ms"] = round(wall_tpot_ms, 3)
        res["kernel_sum_over_wall_ratio"] = round(mean_step_ms / wall_tpot_ms, 3)
    return res


def render_markdown(results: list[dict]) -> str:
    lines = [
        "# Ascend 910C GLM-5.3 EP64 Operator-Level Decode Attribution & EPLB Amdahl Ceiling",
        "",
        "> **Methodological Notes**:",
        "> 1. Step normalization divides `MoeLowLatencyDispatchV2`/`CombineV2` counts by `moe_layers` (75) and falls back to `SparseFlashAttention / total_layers` (78).",
        "> 2. `kernel-sum` aggregates kernel execution durations across all NPU streams (`SGLANG_NPU_USE_MULTI_STREAM=1`), so it may exceed wall-clock TPOT when streams overlap and does not capture host launch/sync bubbles.",
        "> 3. Cross-rank `Max/Mean` from aggregated `op_statistic.csv` reflects `max_r sum_l T_{l,r}` rather than per-layer barrier sum `sum_l max_r T_{l,r}`, so it represents a Jensen lower bound on per-layer straggler skew (per-layer tail wait partially manifests inside `DeepEP All2All Combine`).",
        "",
    ]
    for r in results:
        lines.append(f"## {r['label']} (`{r['dies']}` Dies, median `{r.get('est_steps_median', 0)}` full steps, kernel-sum `{r.get('step_kernel_sum_mean_ms', 0):.2f} ms`/step)")
        lines.append("")
        if r.get("dies", 0) == 0:
            lines.append(f"> {r.get('error', 'No data')}")
            lines.append("")
            continue
        lines.append("| Operator Category | Mean (ms/step) | Share (%) | Min / P90 / Max (ms) | Cross-Rank Max/Mean |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for cat, st in r["categories"].items():
            lines.append(
                f"| {cat} | **{st['mean_ms']:.2f}** | **{st['share_pct']:.1f}%** | "
                f"{st['min_ms']:.2f} / {st['p90_ms']:.2f} / {st['max_ms']:.2f} | `{st['max_over_mean']:.2f}x` |"
            )
        lines.append("")
        am = r["amdahl_eplb_model"]
        lines.append(
            f"- **EPLB Amdahl Ceiling**: Routed `GroupedMatmul` share = **`{am['routed_gemm_share_pct']}%`** "
            f"(`Max/Mean = {am['routed_gemm_max_over_mean']}x`), DeepEP Dispatch+Combine = **`{am['deepep_comm_total_share_pct']}%`**, "
            f"MoE SwiGLU = **`{am['swiglu_share_pct']}%`** → "
            f"Conservative EPLB ceiling = **`+{am['conservative_eplb_ceiling_pct']}%`**, "
            f"Upper-bound (GEMM+SwiGLU+Combine skew eliminated) = **`+{am['upper_bound_eplb_ceiling_pct']}%`**."
        )
        lines.append("")
        lines.append("<details><summary>Top 15 Hardware Kernels (per 75-MoE-layer step)</summary>")
        lines.append("")
        lines.append("| Kernel (`OP Type`) | Mean (ms/step) | Share (%) | Min / Max (ms) | Max/Mean |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for op, st in r["top_ops"].items():
            lines.append(
                f"| `{op}` | {st['mean_ms']:.2f} | {st['share_pct']:.1f}% | "
                f"{st['min_ms']:.2f} / {st['max_ms']:.2f} | `{st['max_over_mean']:.2f}x` |"
            )
        lines.append("")
        lines.append("</details>")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze EP64 Ascend msprof operator breakdowns")
    parser.add_argument("--window", action="append", required=True, help="label=path/to/profiler_window_dir")
    parser.add_argument("--moe-layers", type=int, default=75, help="Number of MoE layers per decode step (default: 75)")
    parser.add_argument("--total-layers", type=int, default=78, help="Total decoder layers per decode step (default: 78)")
    parser.add_argument("--wall-tpot", action="append", default=[], help="Optional label=wall_tpot_ms for kernel-sum vs wall-clock reconciliation")
    parser.add_argument("--out-md", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    wall_map: dict[str, float] = {}
    for wspec in args.wall_tpot:
        if "=" in wspec:
            wl, wv = wspec.split("=", 1)
            wall_map[wl.strip()] = float(wv.strip())

    results = []
    for spec in args.window:
        if "=" not in spec:
            raise ValueError(f"Expected label=dir, got {spec!r}")
        label, path_s = spec.split("=", 1)
        lbl = label.strip()
        results.append(
            summarize_window(
                Path(path_s),
                lbl,
                moe_layers=args.moe_layers,
                total_layers=args.total_layers,
                wall_tpot_ms=wall_map.get(lbl),
            )
        )

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    Path(args.out_md).write_text(render_markdown(results) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_md} and {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
