#!/usr/bin/env python3
"""Offline aggregator for A/B/C/D 910C 2P2D runs -> Markdown comparison table."""
import argparse
import json
import re
from pathlib import Path


def parse_decode_log(run_dir: Path) -> dict:
    logs = list(run_dir.glob("*/logs/decode-node0.log"))
    graph_true = 0
    graph_false = 0
    retracted_max = 0
    tps_vals = []
    running_vals = []
    pat = re.compile(
        r"Decode batch, #running-req: (\d+),.*#retracted-req: (\d+), npu graph: (True|False), gen throughput \(token/s\): ([0-9.]+)"
    )
    for lp in logs:
        for line in lp.read_text(errors="ignore").splitlines():
            m = pat.search(line)
            if not m:
                continue
            running_vals.append(int(m.group(1)))
            retracted_max = max(retracted_max, int(m.group(2)))
            if m.group(3) == "True":
                graph_true += 1
            else:
                graph_false += 1
            tps_vals.append(float(m.group(4)))
    total = graph_true + graph_false
    return {
        "decode_batches_logged": total,
        "npu_graph_hit_rate": round(graph_true / total, 4) if total else None,
        "max_retracted_reqs": retracted_max,
        "peak_decode_tps": max(tps_vals) if tps_vals else None,
        "max_running_reqs": max(running_vals) if running_vals else None,
    }


def parse_hw_metrics(run_dir: Path) -> dict:
    files = list((run_dir / "bench").glob("hardware_metrics_*.jsonl"))
    aicore, hbm, hbm_bw = [], [], []
    for f in files:
        for line in f.read_text(errors="ignore").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            s = row.get("summary", {})
            if "aicore_pct_mean" in s:
                aicore.append(s["aicore_pct_mean"])
            if "hbm_pct_mean" in s:
                hbm.append(s["hbm_pct_mean"])
            if "hbm_bw_pct_mean" in s:
                hbm_bw.append(s["hbm_bw_pct_mean"])
    return {
        "hw_files": len(files),
        "aicore_mean_pct": round(sum(aicore) / len(aicore), 1) if aicore else None,
        "hbm_mean_pct": round(sum(hbm) / len(hbm), 1) if hbm else None,
        "hbm_bw_mean_pct": round(sum(hbm_bw) / len(hbm_bw), 1) if hbm_bw else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True, help="Run directories to compare")
    parser.add_argument("--out-md", required=True, help="Output Markdown summary table path")
    args = parser.parse_args()

    lines = [
        "# GLM-5.3 W8A8 910C 2P2D Experiment Summary",
        "",
        "| Run | Stage | OK/Total | TTFT P50 (s) | TPOT P50 (ms) | Out TPS | Goodput (req/s) | NPU Graph Hit | Peak Decode TPS | Max Retracted |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in args.runs:
        rd = Path(r)
        dec = parse_decode_log(rd)
        for sf in sorted((rd / "bench").rglob("summary.json")):
            data = json.loads(sf.read_text(encoding="utf-8"))
            st = data.get("stats", {})
            stage = sf.parent.name
            ttft = f"{st['ttft_p50_s']:.2f}" if st.get("ttft_p50_s") is not None else "-"
            tpot = f"{st['tpot_p50_ms']:.1f}" if st.get("tpot_p50_ms") is not None else "-"
            tps = f"{st['output_tok_per_s']:.2f}" if st.get("output_tok_per_s") is not None else "-"
            gp = f"{st['goodput_2s_100ms_req_per_s']:.3f}" if st.get("goodput_2s_100ms_req_per_s") is not None else "-"
            gh = f"{dec['npu_graph_hit_rate']*100:.0f}%" if dec["npu_graph_hit_rate"] is not None else "-"
            ptps = f"{dec['peak_decode_tps']:.1f}" if dec["peak_decode_tps"] is not None else "-"
            lines.append(
                f"| `{rd.name}` | `{stage}` | {st.get('success_count',0)}/{st.get('total_requests',0)} | {ttft} | {tpot} | {tps} | {gp} | {gh} | {ptps} | {dec['max_retracted_reqs']} |"
            )

    out_path = Path(args.out_md)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote comparison table to {out_path}")


if __name__ == "__main__":
    main()
