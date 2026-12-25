#!/usr/bin/env python3
"""
AWS-style 3-Layer Benchmark Aggregator & Strict Credibility Auditor for 910C MoE PD & Non-PD Runs.

Outputs:
  1. Stage-level Performance & Per-Die Efficiency Table (Markdown + optional CSV/JSON):
     - Strict OK / HTTP OK / Truncated count (guards against HTTP 200 mid-decode truncation)
     - Output Throughput (tok/s), Per-Total-Die (tok/s/die), Per-Decode-Die (tok/s/d-die), Req/s
     - TTFT Mean / P50 / P90 / P99 (s)
     - TPOT Mean / P50 / P90 / P99 (ms)
     - Stage-aware SLA Goodput (A3_2k1k: TTFT<=2s & TPOT<=50ms/80ms; A1_8k1k/AgentX: TTFT<=8s & TPOT<=50ms/80ms)
     - MTP avg_accept_length (when speculative decoding metadata is present)
  2. 3-Layer System & Framework Health Table:
     - Inference/KV Layer: KV Transfer Mean & 5s-window-avg P95 (plus Prometheus histogram P95 if available),
       Decode Transfer Mean, KVTransferError count, OOM/SDMA error count
     - Framework Layer: NPU Graph Hit %, Peak Running Reqs (summed across decode groups), Peak Queue Reqs,
       Peak KV Usage %, Max Retracted Reqs, Decode Log MTP avg_accept_length
     - Hardware Layer: Decode HBM % (mean/max), AICore % (mean/max), AIVector % (mean/max), HBM BW % (mean/max)
"""
import argparse
import csv
import json
import math
import re
from pathlib import Path


def percentile(values: list, p: float):
    if not values:
        return None
    s = sorted(values)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def mean_val(values: list):
    return (sum(values) / len(values)) if values else None


def fmt(val, digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{val:.{digits}f}{suffix}"


def _prom_histogram_quantile(buckets: dict, q: float):
    """Compute linear-interpolated Prometheus histogram quantile from cumulative {le: count} dict."""
    if not buckets:
        return None
    finite = sorted((float(k), v) for k, v in buckets.items() if k != "+Inf")
    total = buckets.get("+Inf")
    if total is None and finite:
        total = finite[-1][1]
    if not total or total <= 0 or not finite:
        return None
    target = q * total
    prev_le = 0.0
    prev_cnt = 0.0
    for le, cnt in finite:
        if cnt >= target:
            denom = cnt - prev_cnt
            if denom <= 0:
                return le
            frac = (target - prev_cnt) / denom
            return prev_le + (le - prev_le) * frac
        prev_le = le
        prev_cnt = cnt
    return finite[-1][0]


def _extract_prom_stage_buckets(raw: str, stage_name: str) -> dict:
    """Aggregate Prometheus _bucket counts across all rank series for a given stage."""
    out = {}
    pat = re.compile(
        r'^sglang:per_stage_req_latency_seconds_bucket\{([^}]*)\}\s+([0-9eE.+-]+)$'
    )
    stage_token = f'stage="{stage_name}"'
    le_pat = re.compile(r'le="([^"]+)"')
    for line in raw.splitlines():
        if stage_token not in line or not line.startswith("sglang:per_stage_req_latency_seconds_bucket"):
            continue
        m = pat.match(line.strip())
        if not m:
            continue
        labels, val_s = m.group(1), m.group(2)
        lm = le_pat.search(labels)
        if not lm:
            continue
        le = lm.group(1)
        try:
            val = float(val_s)
        except ValueError:
            continue
        out[le] = out.get(le, 0.0) + val
    return out


def load_topology(run_dir: Path) -> dict:
    cfg_path = run_dir / "meta" / "config.json"
    cfg = {}
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}

    is_nonpd = (
        str(cfg.get("pd_role", "")).lower() == "nonpd"
        or "non-pd" in str(cfg.get("topology", "")).lower()
        or "nonpd" in str(cfg.get("group", "")).lower()
        or ((run_dir / "nonpd").exists() and not (run_dir / "p1").exists())
    )

    if "decode_nodes" in cfg and isinstance(cfg["decode_nodes"], list):
        d_nodes = len(cfg["decode_nodes"])
    elif "d1_node" in cfg and "d2_node" in cfg:
        d_nodes = 2
    elif "d0_node" in cfg and "d1_node" in cfg:
        d_nodes = 2
    elif is_nonpd:
        logs_n = len(list((run_dir / "nonpd" / "logs").glob("nonpd-node*.log"))) if (run_dir / "nonpd" / "logs").exists() else 0
        d_nodes = logs_n if logs_n > 0 else 4
    else:
        d_nodes = 2

    if is_nonpd:
        p_nodes = 0
        total_nodes = d_nodes
    else:
        if "prefill_nodes" in cfg and isinstance(cfg["prefill_nodes"], list):
            p_nodes = len(cfg["prefill_nodes"])
        elif "p1_node" in cfg and "p2_node" in cfg:
            p_nodes = 2
        else:
            p_dirs = [p for p in run_dir.glob("p[0-9]*") if p.is_dir()]
            p_nodes = len(p_dirs) if p_dirs else 1
        total_nodes = p_nodes + d_nodes

    # Ascend 910C A3 node = 8 cards x 2 dies = 16 dies/node
    dies_per_node = 16
    decode_dies = d_nodes * dies_per_node
    total_dies = total_nodes * dies_per_node

    group = cfg.get("group") or run_dir.name
    job_id = str(cfg.get("job_id") or "")
    ep = cfg.get("decode_ep") or (16 if "ep16" in group.lower() else decode_dies)
    dp = cfg.get("decode_dp") or (1 if "dpa_off" in group.lower() else d_nodes)
    dpa = cfg.get("dpa")
    if is_nonpd:
        topo_label = "Non-PD"
    else:
        topo_label = f"{p_nodes}P{d_nodes}D"

    return {
        "group": group,
        "job_id": job_id,
        "topo": topo_label,
        "is_nonpd": is_nonpd,
        "p_nodes": p_nodes,
        "d_nodes": d_nodes,
        "total_nodes": total_nodes,
        "decode_dies": decode_dies,
        "total_dies": total_dies,
        "ep": ep,
        "dp": dp,
        "dpa": dpa,
    }


def parse_decode_log(run_dir: Path) -> dict:
    all_logs = sorted(run_dir.glob("*/logs/*.log"))
    graph_true = 0
    graph_false = 0
    retracted_max = 0
    tps_vals = []
    running_vals = []
    accept_len_vals = []
    accept_rate_vals = []
    avg_spec_vals = []
    kv_err_count = 0
    oom_count = 0

    pat = re.compile(
        r"Decode batch(?:\s+\[\d+\])?,\s*#running-req:\s*(\d+),.*?"
        r"(?:#retracted-req:\s*(\d+),.*?)?"
        r"(?:npu graph|cuda graph):\s*(True|False),\s*"
        r"gen throughput \(token/s\):\s*([0-9.]+)"
    )
    accept_pat = re.compile(r"accept len:\s*([0-9.]+),\s*accept rate:\s*([0-9.]+)")
    avg_spec_pat = re.compile(r"avg_spec_accept_length=([0-9.]+)")

    for lp in all_logs:
        text = lp.read_text(errors="ignore")
        is_decode_or_nonpd = lp.name.startswith("decode") or lp.name.startswith("nonpd")
        for line in text.splitlines():
            if "KVTransferError" in line:
                kv_err_count += 1
            low = line.lower()
            if "hybm_data_op_sdma" in line or "out of memory" in low or "halmemalloc failed" in low:
                oom_count += 1

            if not is_decode_or_nonpd:
                continue

            m_avg = avg_spec_pat.search(line)
            if m_avg:
                avg_spec_vals.append(float(m_avg.group(1)))

            m = pat.search(line)
            if not m:
                continue
            running_vals.append(int(m.group(1)))
            if m.group(2) is not None:
                retracted_max = max(retracted_max, int(m.group(2)))
            if m.group(3) == "True":
                graph_true += 1
            else:
                graph_false += 1
            tps_vals.append(float(m.group(4)))

            m_acc = accept_pat.search(line)
            if m_acc:
                accept_len_vals.append(float(m_acc.group(1)))
                accept_rate_vals.append(float(m_acc.group(2)))

    total = graph_true + graph_false
    avg_accept = mean_val(accept_len_vals) if accept_len_vals else mean_val(avg_spec_vals)
    avg_acc_rate = mean_val(accept_rate_vals)
    return {
        "decode_batches_logged": total,
        "npu_graph_hit_rate": round(graph_true / total, 4) if total else None,
        "max_retracted_reqs": retracted_max,
        "peak_decode_tps": max(tps_vals) if tps_vals else None,
        "max_running_reqs_per_group": max(running_vals) if running_vals else None,
        "decode_log_avg_accept_length": round(avg_accept, 3) if avg_accept is not None else None,
        "decode_log_avg_accept_rate": round(avg_acc_rate, 3) if avg_acc_rate is not None else None,
        "kv_transfer_errors": kv_err_count,
        "oom_or_sdma_errors": oom_count,
    }


def parse_engine_timeseries(run_dir: Path) -> dict:
    ts_path = run_dir / "bench" / "engine_metrics" / "metrics_timeseries.jsonl"
    if not ts_path.exists():
        return {}

    first_stages = {}
    last_stages = {}
    prev_p_stage = {}
    p_win_avgs = []
    peak_queue = 0.0
    peak_running = 0.0
    peak_token_usage = 0.0
    seen_p_eps = set()
    seen_d_eps = set()

    for line in ts_path.read_text(errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        eps = row.get("endpoints", {})
        ts_running = 0.0
        ts_queue = 0.0
        for ep_name, ep_data in eps.items():
            if not isinstance(ep_data, dict) or "error" in ep_data:
                continue
            gauges = ep_data.get("gauges", {})
            ts_queue += float(gauges.get("sglang:num_queue_reqs", 0.0) or 0.0)

            is_p = ep_name.startswith("p")
            is_d = ep_name.startswith("decode") or ep_name.startswith("nonpd")
            if is_p:
                seen_p_eps.add(ep_name)
            if is_d:
                seen_d_eps.add(ep_name)
                ts_running += float(gauges.get("sglang:num_running_reqs", 0.0) or 0.0)
                peak_token_usage = max(peak_token_usage, float(gauges.get("sglang:token_usage", 0.0) or 0.0))

            stages = ep_data.get("stages", {})
            if ep_name not in first_stages and stages:
                first_stages[ep_name] = stages
            if stages:
                last_stages[ep_name] = stages

            if is_p:
                cur_xfer = stages.get("prefill_transfer_kv_cache", {})
                if cur_xfer:
                    c_cnt = float(cur_xfer.get("count", 0.0) or 0.0)
                    c_sum = float(cur_xfer.get("sum", 0.0) or 0.0)
                    if ep_name in prev_p_stage:
                        p_cnt, p_sum = prev_p_stage[ep_name]
                        dc = c_cnt - p_cnt
                        ds = c_sum - p_sum
                        if dc > 0 and ds >= 0:
                            p_win_avgs.append(ds / dc)
                    prev_p_stage[ep_name] = (c_cnt, c_sum)

        peak_queue = max(peak_queue, ts_queue)
        peak_running = max(peak_running, ts_running)

    def avg_stage_s(ep_names, stage_key):
        dc, ds = 0.0, 0.0
        for ep in ep_names:
            f_st = first_stages.get(ep, {}).get(stage_key, {})
            l_st = last_stages.get(ep, {}).get(stage_key, {})
            dc += max(0.0, float(l_st.get("count", 0.0)) - float(f_st.get("count", 0.0)))
            ds += max(0.0, float(l_st.get("sum", 0.0)) - float(f_st.get("sum", 0.0)))
        return (ds / dc) if dc > 0 else None

    p_eps = sorted(seen_p_eps) if seen_p_eps else ["p1", "p2"]
    d_eps = sorted(seen_d_eps) if seen_d_eps else ["decode"]
    win_p95 = percentile(p_win_avgs, 95)

    # Check if Prometheus histogram _bucket snapshots exist for a replay stage
    hist_p95 = None
    agentx_dir = run_dir / "bench" / "agentx_replay"
    if agentx_dir.exists():
        delta_buckets = {}
        for ap in sorted(agentx_dir.glob("p*-after.prom")):
            ep_key = ap.name.replace("-after.prom", "")
            bp = agentx_dir / f"{ep_key}-before.prom"
            after_b = _extract_prom_stage_buckets(ap.read_text(errors="ignore"), "prefill_transfer_kv_cache")
            before_b = _extract_prom_stage_buckets(bp.read_text(errors="ignore"), "prefill_transfer_kv_cache") if bp.exists() else {}
            for le, v in after_b.items():
                delta_buckets[le] = delta_buckets.get(le, 0.0) + max(0.0, v - before_b.get(le, 0.0))
        hist_p95 = _prom_histogram_quantile(delta_buckets, 0.95)

    return {
        "prefill_kv_xfer_avg_s": avg_stage_s(p_eps, "prefill_transfer_kv_cache"),
        "prefill_kv_xfer_5s_win_p95_s": round(win_p95, 3) if win_p95 is not None else None,
        "prefill_kv_xfer_hist_p95_s": round(hist_p95, 3) if hist_p95 is not None else None,
        "decode_kv_xfer_avg_s": avg_stage_s(d_eps, "decode_transferred"),
        "peak_queue_reqs": int(round(peak_queue)),
        "peak_decode_running_reqs": int(round(peak_running)),
        "peak_decode_kv_usage_pct": round(peak_token_usage * 100.0, 1) if peak_token_usage > 0 else None,
    }


def parse_hw_metrics(run_dir: Path) -> dict:
    files = list((run_dir / "bench").glob("hardware_metrics_*.jsonl"))
    aicore_m, aicore_x = [], []
    aivector_m, aivector_x = [], []
    hbm_m, hbm_x = [], []
    bw_m, bw_x = [], []
    for f in files:
        for line in f.read_text(errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            s = row.get("summary", {})
            if "aicore_pct_mean" in s:
                aicore_m.append(float(s["aicore_pct_mean"]))
            if "aicore_pct_max" in s:
                aicore_x.append(float(s["aicore_pct_max"]))
            if "aivector_pct_mean" in s:
                aivector_m.append(float(s["aivector_pct_mean"]))
            if "aivector_pct_max" in s:
                aivector_x.append(float(s["aivector_pct_max"]))
            if "hbm_pct_mean" in s:
                hbm_m.append(float(s["hbm_pct_mean"]))
            if "hbm_pct_max" in s:
                hbm_x.append(float(s["hbm_pct_max"]))
            if "hbm_bw_pct_mean" in s:
                bw_m.append(float(s["hbm_bw_pct_mean"]))
            if "hbm_bw_pct_max" in s:
                bw_x.append(float(s["hbm_bw_pct_max"]))
    return {
        "hw_files": len(files),
        "hbm_mean_pct": round(mean_val(hbm_m), 1) if hbm_m else None,
        "hbm_max_pct": round(max(hbm_x), 1) if hbm_x else None,
        "aicore_mean_pct": round(mean_val(aicore_m), 1) if aicore_m else None,
        "aicore_max_pct": round(max(aicore_x), 1) if aicore_x else None,
        "aivector_mean_pct": round(mean_val(aivector_m), 1) if aivector_m else None,
        "aivector_max_pct": round(max(aivector_x), 1) if aivector_x else None,
        "hbm_bw_mean_pct": round(mean_val(bw_m), 1) if bw_m else None,
        "hbm_bw_max_pct": round(max(bw_x), 1) if bw_x else None,
    }


def audit_stage(sf: Path, topo: dict) -> dict:
    data = json.loads(sf.read_text(encoding="utf-8"))
    st = data.get("stats", {})
    stage_dir = sf.parent
    stage = stage_dir.name

    # Load raw request rows for strict credibility audit (AWS Table 1 check)
    raw_rows = []
    for cand in ("requests_raw.jsonl", "responses.jsonl"):
        rp = stage_dir / cand
        if rp.exists():
            for line in rp.read_text(errors="ignore").splitlines():
                if line.strip():
                    try:
                        raw_rows.append(json.loads(line))
                    except Exception:
                        pass
            break
    if not raw_rows and isinstance(data.get("rows"), list):
        raw_rows = data["rows"]

    wall_s = float(st.get("wall_seconds") or 0.0)
    target_reqs = int(data.get("target_requests") or data.get("num_requests") or 0)
    observed_reqs = len(raw_rows) if raw_rows else int(st.get("completed_requests") or st.get("total_requests") or 0)
    total_reqs = max(target_reqs, observed_reqs) if target_reqs > 0 else observed_reqs
    censored = bool(data.get("censored") or data.get("hard_timed_out") or (target_reqs > 0 and observed_reqs < target_reqs))
    http_ok_rows = [r for r in raw_rows if r.get("ok")]

    # Strict OK: HTTP ok AND non-empty AND output_tokens_actual >= expected - 1 (1 token EOS/tokenizer tolerance)
    strict_ok_rows = []
    truncated_count = 0
    empty_output_count = 0
    for r in http_ok_rows:
        exp_out = r.get("output_tokens_expected")
        act_out = int(r.get("output_tokens_actual") or 0)
        if stage != "smoke" and act_out <= 0:
            empty_output_count += 1
            truncated_count += 1
        elif exp_out is not None and stage != "smoke" and act_out < max(1, int(exp_out) - 1):
            truncated_count += 1
        else:
            strict_ok_rows.append(r)

    # Stage-aware SLA thresholds (legacy primary column) + unified fixed SLA columns (2s/50ms & 8s/50ms):
    is_a3 = stage.startswith("anchor_A3_") or stage.startswith("rate_A3_") or "_2k1k" in stage
    ttft_sla_s = 2.0 if is_a3 else 8.0
    sla_rule = f"{int(ttft_sla_s)}s/50ms"

    spec_len_vals = []
    spec_rate_vals = []

    if raw_rows:
        strict_ok_source = "raw_rows"
        http_ok = len(http_ok_rows)
        strict_ok = len(strict_ok_rows)
        # Never fall back to http_ok_rows when strict_ok_rows is empty:
        # 0 strict-OK requests must yield 0% SLA pass rate, 0 goodput, 0 out_tps, and None latencies.
        src = strict_ok_rows
        ttfts = [float(r["ttft_s"]) for r in src if r.get("ttft_s") is not None]
        tpots_ms = [float(r["tpot_s"]) * 1000.0 for r in src if r.get("tpot_s") is not None]
        total_out = sum(int(r.get("output_tokens_actual") or 0) for r in src)
        out_tps = (total_out / wall_s) if wall_s > 0 else 0.0
        req_s = (len(src) / wall_s) if wall_s > 0 else 0.0

        def _count_sla(ttft_limit_s: float, tpot_limit_s: float) -> int:
            return sum(
                1
                for r in src
                if (r.get("ttft_s") is not None and float(r["ttft_s"]) <= ttft_limit_s)
                and (r.get("tpot_s") is not None and float(r["tpot_s"]) <= tpot_limit_s)
            )

        sla_ok = _count_sla(ttft_sla_s, 0.050)
        sla_ok_80 = _count_sla(ttft_sla_s, 0.080)
        sla_ok_2s_50 = _count_sla(2.0, 0.050)
        sla_ok_8s_50 = _count_sla(8.0, 0.050)
        sla_ok_2s_80 = _count_sla(2.0, 0.080)
        sla_ok_8s_80 = _count_sla(8.0, 0.080)
        sla_goodput = (sla_ok / wall_s) if wall_s > 0 else 0.0
        sla_goodput_80 = (sla_ok_80 / wall_s) if wall_s > 0 else 0.0
        sla_goodput_2s_50 = (sla_ok_2s_50 / wall_s) if wall_s > 0 else 0.0
        sla_goodput_8s_50 = (sla_ok_8s_50 / wall_s) if wall_s > 0 else 0.0
        sla_goodput_2s_80 = (sla_ok_2s_80 / wall_s) if wall_s > 0 else 0.0
        sla_goodput_8s_80 = (sla_ok_8s_80 / wall_s) if wall_s > 0 else 0.0
        sla_pass_rate_2s_50 = (sla_ok_2s_50 / total_reqs) if total_reqs > 0 else 0.0
        sla_pass_rate_8s_50 = (sla_ok_8s_50 / total_reqs) if total_reqs > 0 else 0.0
        for r in src:
            meta = r.get("meta_info") if isinstance(r.get("meta_info"), dict) else {}
            sal = r.get("spec_accept_length", meta.get("spec_accept_length"))
            sar = r.get("spec_accept_rate", meta.get("spec_accept_rate"))
            if sal is not None:
                spec_len_vals.append(float(sal))
            if sar is not None:
                spec_rate_vals.append(float(sar))

        ttft_mean = mean_val(ttfts)
        ttft_p50 = percentile(ttfts, 50)
        ttft_p90 = percentile(ttfts, 90)
        ttft_p99 = percentile(ttfts, 99)

        tpot_mean = mean_val(tpots_ms)
        tpot_p50 = percentile(tpots_ms, 50)
        tpot_p90 = percentile(tpots_ms, 90)
        tpot_p99 = percentile(tpots_ms, 99)
    else:
        http_ok = int(st.get("success_count") or 0)
        # Never fabricate strict_ok = http_ok when raw per-request rows are absent.
        if st.get("strict_ok_count") is not None:
            strict_ok_source = "summary_stats"
            strict_ok = int(st["strict_ok_count"])
            truncated_count = int(st.get("truncated_count") or 0)
            empty_output_count = int(st.get("empty_output_count") or 0)
        else:
            strict_ok_source = "unverified_missing_raw"
            strict_ok = None
            truncated_count = None
            empty_output_count = None
        ttfts = []
        tpots_ms = []
        out_tps = float(st.get("output_tok_per_s") or 0.0)
        req_s = float(st.get("req_per_s") or 0.0)
        sla_goodput = None
        sla_goodput_80 = None
        sla_goodput_2s_50 = st.get("goodput_2s_50ms_req_per_s")
        sla_goodput_8s_50 = st.get("goodput_8s_50ms_req_per_s")
        sla_goodput_2s_80 = st.get("goodput_2s_80ms_req_per_s")
        sla_goodput_8s_80 = st.get("goodput_8s_80ms_req_per_s")
        sla_pass_rate_2s_50 = st.get("sla_pass_rate_2s_50ms")
        sla_pass_rate_8s_50 = st.get("sla_pass_rate_8s_50ms")

        ttft_mean = None
        ttft_p50 = st.get("ttft_p50_s")
        ttft_p90 = st.get("ttft_p95_s")
        ttft_p99 = st.get("ttft_p99_s")

        tpot_mean = None
        tpot_p50 = st.get("tpot_p50_ms")
        tpot_p90 = st.get("tpot_p95_ms")
        tpot_p99 = st.get("tpot_p99_ms")

    avg_acc_len = mean_val(spec_len_vals)
    avg_acc_rate = mean_val(spec_rate_vals)

    target_qps = data.get("target_qps")
    eff_arr_qps = data.get("effective_arrival_qps", st.get("effective_arrival_qps"))
    if eff_arr_qps is None and data.get("mode") == "rate_sweep" and target_qps:
        eff_arr_qps = float(target_qps)
    if raw_rows:
        steady_gp_8s_50 = (float(eff_arr_qps) * float(sla_pass_rate_8s_50)) if (eff_arr_qps is not None and sla_pass_rate_8s_50 is not None) else None
        steady_gp_2s_50 = (float(eff_arr_qps) * float(sla_pass_rate_2s_50)) if (eff_arr_qps is not None and sla_pass_rate_2s_50 is not None) else None
        in_tok_actual_vals = [int(r["prompt_tokens_actual"]) for r in strict_ok_rows if r.get("prompt_tokens_actual") is not None]
        mean_in_actual = mean_val(in_tok_actual_vals)
    else:
        steady_gp_8s_50 = data.get("steady_goodput_8s_50ms_req_per_s", st.get("steady_goodput_8s_50ms_req_per_s"))
        if steady_gp_8s_50 is None and eff_arr_qps is not None and sla_pass_rate_8s_50 is not None:
            steady_gp_8s_50 = float(eff_arr_qps) * float(sla_pass_rate_8s_50)
        steady_gp_2s_50 = data.get("steady_goodput_2s_50ms_req_per_s", st.get("steady_goodput_2s_50ms_req_per_s"))
        if steady_gp_2s_50 is None and eff_arr_qps is not None and sla_pass_rate_2s_50 is not None:
            steady_gp_2s_50 = float(eff_arr_qps) * float(sla_pass_rate_2s_50)
        mean_in_actual = (float(st["total_input_tokens"]) / float(http_ok)) if (st.get("total_input_tokens") and http_ok > 0) else None

    return {
        "run": stage_dir.parent.parent.name,
        "group": topo["group"],
        "topo": topo["topo"],
        "job_id": topo["job_id"],
        "total_dies": topo["total_dies"],
        "decode_dies": topo["decode_dies"],
        "stage": stage,
        "mode": data.get("mode", "concurrency"),
        "corpus_mode": data.get("corpus_mode"),
        "concurrency": data.get("concurrency"),
        "target_qps": target_qps,
        "achieved_qps": data.get("achieved_qps"),
        "effective_arrival_qps": round(float(eff_arr_qps), 4) if eff_arr_qps is not None else None,
        "dispatch_window_s": data.get("dispatch_window_s", st.get("dispatch_window_s")),
        "drain_dominated": data.get("drain_dominated", st.get("drain_dominated")),
        "steady_state_qualified": data.get("steady_state_qualified", st.get("steady_state_qualified")),
        "input_tokens": data.get("input_tokens"),
        "mean_input_tokens_actual": round(mean_in_actual, 1) if mean_in_actual is not None else None,
        "output_tokens": data.get("output_tokens"),
        "strict_ok": strict_ok,
        "strict_ok_source": strict_ok_source,
        "http_ok": http_ok,
        "truncated": truncated_count,
        "empty_output": empty_output_count,
        "completed_requests": observed_reqs,
        "total_requests": total_reqs,
        "censored": censored,
        "wall_s": round(wall_s, 1),
        "out_tps": round(out_tps, 2),
        "tps_per_total_die": round(out_tps / topo["total_dies"], 3) if topo["total_dies"] else None,
        "tps_per_decode_die": round(out_tps / topo["decode_dies"], 3) if topo["decode_dies"] else None,
        "req_per_s": round(req_s, 3),
        "sla_rule": sla_rule,
        "sla_goodput_primary": round(sla_goodput, 3) if sla_goodput is not None else None,
        "sla_goodput_aux_80ms": round(sla_goodput_80, 3) if sla_goodput_80 is not None else None,
        "sla_goodput_2s_50ms": round(sla_goodput_2s_50, 3) if sla_goodput_2s_50 is not None else None,
        "sla_goodput_8s_50ms": round(sla_goodput_8s_50, 3) if sla_goodput_8s_50 is not None else None,
        "steady_goodput_2s_50ms": round(float(steady_gp_2s_50), 3) if steady_gp_2s_50 is not None else None,
        "steady_goodput_8s_50ms": round(float(steady_gp_8s_50), 3) if steady_gp_8s_50 is not None else None,
        "sla_goodput_2s_80ms": round(sla_goodput_2s_80, 3) if sla_goodput_2s_80 is not None else None,
        "sla_goodput_8s_80ms": round(sla_goodput_8s_80, 3) if sla_goodput_8s_80 is not None else None,
        "sla_pass_rate_2s_50ms": round(sla_pass_rate_2s_50, 4) if sla_pass_rate_2s_50 is not None else None,
        "sla_pass_rate_8s_50ms": round(sla_pass_rate_8s_50, 4) if sla_pass_rate_8s_50 is not None else None,
        "avg_accept_length": round(avg_acc_len, 3) if avg_acc_len is not None else None,
        "avg_accept_rate": round(avg_acc_rate, 3) if avg_acc_rate is not None else None,
        "ttft_mean_s": round(ttft_mean, 2) if ttft_mean is not None else None,
        "ttft_p50_s": round(ttft_p50, 2) if ttft_p50 is not None else None,
        "ttft_p90_s": round(ttft_p90, 2) if ttft_p90 is not None else None,
        "ttft_p99_s": round(ttft_p99, 2) if ttft_p99 is not None else None,
        "tpot_mean_ms": round(tpot_mean, 1) if tpot_mean is not None else None,
        "tpot_p50_ms": round(tpot_p50, 1) if tpot_p50 is not None else None,
        "tpot_p90_ms": round(tpot_p90, 1) if tpot_p90 is not None else None,
        "tpot_p99_ms": round(tpot_p99, 1) if tpot_p99 is not None else None,
    }


def main():
    parser = argparse.ArgumentParser(description="AWS-style 3-layer benchmark aggregator for 910C MoE PD & Non-PD runs")
    parser.add_argument("--runs", nargs="+", required=True, help="Run directories to compare")
    parser.add_argument("--out-md", required=True, help="Output Markdown report path")
    parser.add_argument("--out-csv", default="", help="Optional CSV output path for stage metrics")
    parser.add_argument("--out-json", default="", help="Optional JSON bundle output path")
    parser.add_argument("--include-smoke", action="store_true", help="Include smoke stage in main table")
    args = parser.parse_args()

    stage_rows = []
    health_rows = []

    for r in args.runs:
        rd = Path(r)
        topo = load_topology(rd)
        dec = parse_decode_log(rd)
        eng = parse_engine_timeseries(rd)
        hw = parse_hw_metrics(rd)
        health_rows.append({"run": rd.name, **topo, **dec, **eng, **hw})

        for sf in sorted((rd / "bench").rglob("summary.json")):
            if sf.parent.name == "smoke" and not args.include_smoke:
                continue
            stage_rows.append(audit_stage(sf, topo))

    lines = [
        "# GLM-5.3 W8A8 910C Disaggregated & Non-PD Benchmark Report",
        "",
        "## 1. Stage Performance & Per-Die Efficiency (Strict Credibility Audited)",
        "",
        "> **Strict OK** 校验每条请求的 `output_tokens_actual >= expected - 1`（排除 HTTP 200 中途截断假成功，注意仅校验输出完整性，不代表语义正确性）；**TPS/Die** 分别按整群总卡数和 Decode 卡数归一化；**SLA Goodput** 同时在 JSON/CSV 固化统一门槛（`2s/50ms`、`8s/50ms`、`2s/80ms`、`8s/80ms`）避免跨规模混用阈值；**MTP 指标定义**：`spec_accept_length = completion_tokens / verify_ct`，`spec_accept_rate = accepted_drafts / proposed_drafts`（`accept_len ≈ 1 + (draft-1) × accept_rate`）。",
        "",
        "| Group (Topo/Job) | Stage | Strict OK (Trunc) | Out TPS | TPS/Die (Total) | TPS/Die (Decode) | Req/s | TTFT Mean/P50/P90/P99 (s) | TPOT Mean/P50/P90/P99 (ms) | SLA Goodput (50ms / 80ms) | MTP Accept Len |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for row in stage_rows:
        g_lbl = f"`{row['group']}` ({row['topo']} #{row['job_id']})"
        if row["strict_ok"] is None:
            ok_lbl = f"unverified (http={row['http_ok']}/{row['total_requests']})"
        else:
            ok_lbl = f"{row['strict_ok']}/{row['total_requests']}"
            if row["truncated"] and row["truncated"] > 0:
                ok_lbl += f" (**trunc={row['truncated']}**)"
        if row.get("censored"):
            ok_lbl += " (**CENSORED**)"
        ttft_lbl = f"{fmt(row['ttft_mean_s'],2)} / {fmt(row['ttft_p50_s'],2)} / {fmt(row['ttft_p90_s'],2)} / {fmt(row['ttft_p99_s'],2)}"
        tpot_lbl = f"{fmt(row['tpot_mean_ms'],1)} / {fmt(row['tpot_p50_ms'],1)} / {fmt(row['tpot_p90_ms'],1)} / {fmt(row['tpot_p99_ms'],1)}"
        sla_lbl = f"{fmt(row['sla_goodput_primary'],3)} / {fmt(row['sla_goodput_aux_80ms'],3)} ({row['sla_rule']})"
        mtp_lbl = fmt(row["avg_accept_length"], 2)
        lines.append(
            f"| {g_lbl} | `{row['stage']}` | {ok_lbl} | **{fmt(row['out_tps'],1)}** | {fmt(row['tps_per_total_die'],2)} | {fmt(row['tps_per_decode_die'],2)} | {fmt(row['req_per_s'],3)} | {ttft_lbl} | {tpot_lbl} | {sla_lbl} | {mtp_lbl} |"
        )

    lines.extend([
        "",
        "## 2. Three-Layer Health & Resource Telemetry (KV Transfer / Framework / NPU Hardware)",
        "",
        "> **KV Xfer P50/P95 口径说明**：`5s-win P95` 为 `metrics_timeseries.jsonl` 5s 采样窗口平均延迟的 P95（`prefill_kv_xfer_5s_win_p95_s`）；若存在 `agentx_replay/*-after.prom` 则同步给出 Prometheus `_bucket` 直方图 P95。",
        "",
        "| Group (Topo/Job) | KV Xfer P Mean (5s-window-avg P95) / D Mean (s) | KVTransferErr | OOM/SDMA Err | NPU Graph Hit | Peak Run (Sum) / Queue | Peak KV % | Max Retracted | Log MTP Accept Len | Decode HBM % (mean/max) | AICore % (mean/max) | AIVector % (mean/max) | HBM BW % (mean/max) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for h in health_rows:
        g_lbl = f"`{h['group']}` ({h['topo']} #{h['job_id']})"
        p_mean = fmt(h.get("prefill_kv_xfer_avg_s"), 2)
        p_w95 = fmt(h.get("prefill_kv_xfer_5s_win_p95_s"), 2)
        d_mean = fmt(h.get("decode_kv_xfer_avg_s"), 2)
        kv_lbl = f"{p_mean} ({p_w95}) / {d_mean}"
        if h.get("prefill_kv_xfer_hist_p95_s") is not None:
            kv_lbl += f" [hist95={fmt(h['prefill_kv_xfer_hist_p95_s'], 2)}]"
        gh = f"{h['npu_graph_hit_rate']*100:.0f}%" if h.get("npu_graph_hit_rate") is not None else "-"
        peak_run = h.get("peak_decode_running_reqs")
        if not peak_run:
            peak_run = h.get("max_running_reqs_per_group")
        rq = f"{peak_run if peak_run is not None else '-'} / {h.get('peak_queue_reqs', '-')}"
        hbm_lbl = f"{fmt(h.get('hbm_mean_pct'),1)} / {fmt(h.get('hbm_max_pct'),1)}"
        aic_lbl = f"{fmt(h.get('aicore_mean_pct'),1)} / {fmt(h.get('aicore_max_pct'),1)}"
        aiv_lbl = f"{fmt(h.get('aivector_mean_pct'),1)} / {fmt(h.get('aivector_max_pct'),1)}"
        bw_lbl = f"{fmt(h.get('hbm_bw_mean_pct'),1)} / {fmt(h.get('hbm_bw_max_pct'),1)}"
        mtp_log_lbl = fmt(h.get("decode_log_avg_accept_length"), 2)
        lines.append(
            f"| {g_lbl} | {kv_lbl} | {h.get('kv_transfer_errors',0)} | {h.get('oom_or_sdma_errors',0)} | {gh} | {rq} | {fmt(h.get('peak_decode_kv_usage_pct'),1,'%')} | {h.get('max_retracted_reqs',0)} | {mtp_log_lbl} | {hbm_lbl} | {aic_lbl} | {aiv_lbl} | {bw_lbl} |"
        )

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote Markdown report to {out_md}")

    if args.out_csv and stage_rows:
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(stage_rows[0].keys()))
            writer.writeheader()
            writer.writerows(stage_rows)
        print(f"Wrote CSV table to {out_csv}")

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps({"stages": stage_rows, "health": health_rows}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote JSON bundle to {out_json}")


if __name__ == "__main__":
    main()
