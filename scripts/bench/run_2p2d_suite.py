#!/usr/bin/env python3
"""
Unified streaming benchmark & monitoring driver for GLM-5.3 W8A8 910C 2P2D.
"""
import argparse
import concurrent.futures
import json
import math
import threading
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_get(url: str, timeout: float = 20.0) -> str:
    req = urllib.request.Request(url)
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def read_json(url: str, timeout: float = 20.0):
    return json.loads(http_get(url, timeout=timeout))


def parse_transfer_metrics(raw: str) -> dict:
    totals = defaultdict(lambda: {"count": 0.0, "sum": 0.0})
    gauges = {}
    for line in raw.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(None, 1)
        if len(parts) != 2:
            continue
        metric_part, val_str = parts
        try:
            val = float(val_str)
        except ValueError:
            continue
        if line.startswith("sglang:per_stage_req_latency_seconds_"):
            for stage in (
                "prefill_transfer_kv_cache",
                "prefill_waiting",
                "prefill_forward",
                "decode_transferred",
                "decode_prealloc",
                "decode_waiting",
                "decode_forward",
            ):
                if f'stage="{stage}"' in line:
                    suffix = metric_part.split("{", 1)[0].rsplit("_", 1)[-1]
                    if suffix in ("count", "sum"):
                        totals[stage][suffix] += val
                    break
        elif any(
            line.startswith(p)
            for p in (
                "sglang:num_running_reqs",
                "sglang:num_queue_reqs",
                "sglang:gen_throughput",
                "sglang:token_usage",
                "sglang:num_decode_transfer_queue_reqs",
                "sglang:num_prefill_inflight_queue_reqs",
            )
        ):
            name = metric_part.split("{", 1)[0]
            gauges[name] = gauges.get(name, 0.0) + val
    return {"stages": {k: dict(v) for k, v in totals.items()}, "gauges": gauges}


def percentile(values, p: float):
    if not values:
        return None
    s = sorted(values)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


class MetricsPoller:
    def __init__(self, endpoints: dict, out_dir: Path, interval: float = 5.0):
        self.endpoints = endpoints
        self.out_dir = out_dir
        self.interval = interval
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._stop = threading.Event()
        self._thread = None
        self.samples = 0
        self.errors = 0

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=15)

    def _run(self):
        out_path = self.out_dir / "metrics_timeseries.jsonl"
        with out_path.open("a", encoding="utf-8") as fh:
            while not self._stop.is_set():
                ts = time.time()
                row = {"ts": ts, "endpoints": {}}
                for name, url in self.endpoints.items():
                    try:
                        raw = http_get(url + "/metrics", timeout=8.0)
                        row["endpoints"][name] = parse_transfer_metrics(raw)
                    except Exception as exc:
                        self.errors += 1
                        row["endpoints"][name] = {"error": repr(exc)}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                self.samples += 1
                self._stop.wait(self.interval)


USE_STREAM = True


def send_non_streaming_generate(
    router_url: str,
    prompt_text: str,
    max_new_tokens: int,
    request_id: str,
    ignore_eos: bool = True,
    timeout: float = 1800.0,
) -> dict:
    body = {
        "text": prompt_text,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": max_new_tokens,
            "ignore_eos": ignore_eos,
        },
        "stream": False,
    }
    req = urllib.request.Request(
        router_url.rstrip("/") + "/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Request-Id": request_id},
    )
    t_start = time.monotonic()
    with OPENER.open(req, timeout=timeout) as resp:
        http_status = getattr(resp, "status", 200)
        payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    t_end = time.monotonic()
    meta = payload.get("meta_info", {})
    full_text = payload.get("text", "")
    prompt_tokens = meta.get("prompt_tokens")
    completion_tokens = meta.get("completion_tokens") or 0
    if not full_text.strip() or completion_tokens <= 0:
        raise RuntimeError(f"empty_output status={http_status} meta={meta}")
    e2e = t_end - t_start
    return {
        "request_id": request_id,
        "http": http_status,
        "prompt_tokens_actual": prompt_tokens,
        "output_tokens_actual": completion_tokens,
        "finish_reason": meta.get("finish_reason"),
        "ttft_s": None,
        "tpot_s": (e2e / completion_tokens) if completion_tokens > 0 else None,
        "e2e_s": e2e,
        "chunk_count": 1,
        "chunk_itl_p50_s": None,
        "chunk_itl_p95_s": None,
        "stream_mode": False,
        "text_preview": full_text[:200],
    }


def send_streaming_generate(
    router_url: str,
    prompt_text: str,
    max_new_tokens: int,
    request_id: str,
    ignore_eos: bool = True,
    timeout: float = 1800.0,
) -> dict:
    if not USE_STREAM:
        return send_non_streaming_generate(router_url, prompt_text, max_new_tokens, request_id, ignore_eos=ignore_eos, timeout=timeout)
    body = {
        "text": prompt_text,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": max_new_tokens,
            "ignore_eos": ignore_eos,
        },
        "stream": True,
    }
    req = urllib.request.Request(
        router_url.rstrip("/") + "/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Request-Id": request_id},
    )
    t_start = time.monotonic()
    t_first_token = None
    t_last_token = None
    chunk_times = []
    last_payload = None
    full_text = ""

    with OPENER.open(req, timeout=timeout) as resp:
        http_status = getattr(resp, "status", 200)
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            now = time.monotonic()
            try:
                payload = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            last_payload = payload
            text = payload.get("text", "")
            meta = payload.get("meta_info", {})
            comp_tokens = meta.get("completion_tokens", 0) or 0
            if t_first_token is None and (text or comp_tokens > 0):
                t_first_token = now
            if text or comp_tokens > 0:
                t_last_token = now
                chunk_times.append(now - t_start)
                full_text = text

    t_end = time.monotonic()
    meta = (last_payload or {}).get("meta_info", {})
    prompt_tokens = meta.get("prompt_tokens")
    completion_tokens = meta.get("completion_tokens") or 0
    finish_reason = meta.get("finish_reason")

    ttft = (t_first_token - t_start) if t_first_token is not None else None
    e2e = t_end - t_start
    tpot = None
    if t_first_token is not None and t_last_token is not None and completion_tokens > 1:
        tpot = (t_last_token - t_first_token) / (completion_tokens - 1)
    chunk_itls = [chunk_times[i] - chunk_times[i - 1] for i in range(1, len(chunk_times))]

    if not full_text.strip() or completion_tokens <= 0:
        raise RuntimeError(f"empty_output status={http_status} meta={meta}")

    return {
        "request_id": request_id,
        "http": http_status,
        "prompt_tokens_actual": prompt_tokens,
        "output_tokens_actual": completion_tokens,
        "finish_reason": finish_reason,
        "ttft_s": ttft,
        "tpot_s": tpot,
        "e2e_s": e2e,
        "chunk_count": len(chunk_times),
        "chunk_itl_p50_s": percentile(chunk_itls, 50),
        "chunk_itl_p95_s": percentile(chunk_itls, 95),
        "text_preview": full_text[:200],
    }


def summarize_rows(rows: list, wall_s: float) -> dict:
    ok = [r for r in rows if r.get("ok")]
    err = [r for r in rows if not r.get("ok")]
    ttfts = [r["ttft_s"] for r in ok if r.get("ttft_s") is not None]
    tpots = [r["tpot_s"] for r in ok if r.get("tpot_s") is not None]
    e2es = [r["e2e_s"] for r in ok if r.get("e2e_s") is not None]
    total_out = sum(int(r.get("output_tokens_actual") or 0) for r in ok)
    total_in = sum(int(r.get("prompt_tokens_actual") or 0) for r in ok)
    good_2s_100ms = sum(
        1
        for r in ok
        if (r.get("ttft_s") is not None and r["ttft_s"] <= 2.0)
        and (r.get("tpot_s") is not None and r["tpot_s"] <= 0.100)
    )
    return {
        "total_requests": len(rows),
        "success_count": len(ok),
        "error_count": len(err),
        "success_rate": (len(ok) / len(rows)) if rows else 0.0,
        "wall_seconds": wall_s,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "output_tok_per_s": (total_out / wall_s) if wall_s > 0 else 0.0,
        "req_per_s": (len(ok) / wall_s) if wall_s > 0 else 0.0,
        "goodput_2s_100ms_req_per_s": (good_2s_100ms / wall_s) if wall_s > 0 else 0.0,
        "ttft_p50_s": percentile(ttfts, 50),
        "ttft_p95_s": percentile(ttfts, 95),
        "ttft_p99_s": percentile(ttfts, 99),
        "tpot_p50_ms": (percentile(tpots, 50) * 1000.0) if tpots else None,
        "tpot_p95_ms": (percentile(tpots, 95) * 1000.0) if tpots else None,
        "tpot_p99_ms": (percentile(tpots, 99) * 1000.0) if tpots else None,
        "e2e_p50_s": percentile(e2es, 50),
        "e2e_p95_s": percentile(e2es, 95),
        "errors_sample": [e.get("error") for e in err[:5]],
    }


def make_prompt(target_tokens: int, seed_idx: int) -> str:
    prefix = f"req{seed_idx:04d}"
    pad = max(1, target_tokens - 3)
    return prefix + (" hello" * pad)


def run_smoke(router_url: str, endpoints: dict, out_dir: Path) -> dict:
    smoke_dir = out_dir / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    global USE_STREAM
    for w_idx in range(2):
        try:
            r = send_non_streaming_generate(router_url, "One plus one equals", 8, f"warmup-ns-{w_idx+1}", ignore_eos=False, timeout=1200.0)
            print(f"[WARMUP-NS] warmup-ns-{w_idx+1} ok e2e={r['e2e_s']:.2f}s out={r['output_tokens_actual']}", flush=True)
        except Exception as exc:
            print(f"[WARMUP-NS] warmup-ns-{w_idx+1} warn: {exc!r}", flush=True)
    try:
        r = send_streaming_generate(router_url, "One plus one equals", 8, "probe-stream", ignore_eos=False, timeout=300.0)
        print(f"[PROBE-STREAM] ok ttft={r['ttft_s']} e2e={r['e2e_s']:.2f}s", flush=True)
    except Exception as exc:
        USE_STREAM = False
        print(f"[PROBE-STREAM] failed ({exc!r}), falling back to stream=False", flush=True)

    before = {k: http_get(v + "/metrics", timeout=15.0) for k, v in endpoints.items()}
    prompts = [
        ("smoke-1", "请用两句话解释什么是专家并行（Expert Parallelism）。", 16),
        ("smoke-2", "Write a short Python function to compute Fibonacci numbers.", 16),
        ("smoke-3", "列出分布式大模型推理中 Prefill 与 Decode 分离的两个核心收益。", 16),
    ]
    rows = []
    t0 = time.monotonic()
    for rid, text, max_tok in prompts:
        try:
            row = send_streaming_generate(router_url, text, max_tok, rid, ignore_eos=False, timeout=1200.0)
            row["ok"] = True
        except Exception as exc:
            row = {"request_id": rid, "ok": False, "error": repr(exc)}
        rows.append(row)
    wall = time.monotonic() - t0
    after = {k: http_get(v + "/metrics", timeout=15.0) for k, v in endpoints.items()}
    for k in endpoints:
        (smoke_dir / f"{k}-before.prom").write_text(before[k], encoding="utf-8")
        (smoke_dir / f"{k}-after.prom").write_text(after[k], encoding="utf-8")
    summary = {
        "stage": "smoke",
        "stats": summarize_rows(rows, wall),
        "metrics_before": {k: parse_transfer_metrics(v) for k, v in before.items()},
        "metrics_after": {k: parse_transfer_metrics(v) for k, v in after.items()},
        "rows": rows,
    }
    (smoke_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SMOKE] ok={summary['stats']['success_count']}/{len(rows)} wall={wall:.1f}s ttft_p50={summary['stats']['ttft_p50_s']} tpot_p50_ms={summary['stats']['tpot_p50_ms']}", flush=True)
    if summary["stats"]["success_count"] < 1:
        raise RuntimeError(f"Smoke failed: {summary['stats']}")
    return summary


def run_anchor_point(router_url: str, name: str, in_tok: int, out_tok: int, concurrency: int, num_reqs: int, out_dir: Path) -> dict:
    point_dir = out_dir / f"anchor_{name}_c{concurrency}"
    point_dir.mkdir(parents=True, exist_ok=True)
    raw_path = point_dir / "requests_raw.jsonl"

    def worker(i: int):
        rid = f"{name}-c{concurrency}-{i:03d}"
        prompt = make_prompt(in_tok, i)
        try:
            row = send_streaming_generate(router_url, prompt, out_tok, rid, ignore_eos=True, timeout=1800.0)
            row["ok"] = True
            row["input_tokens_expected"] = in_tok
            row["output_tokens_expected"] = out_tok
            return row
        except Exception as exc:
            return {"request_id": rid, "ok": False, "error": repr(exc), "input_tokens_expected": in_tok, "output_tokens_expected": out_tok}

    rows = []
    t0 = time.monotonic()
    with raw_path.open("w", encoding="utf-8") as fh, concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(worker, i) for i in range(num_reqs)]
        for fut in concurrent.futures.as_completed(futs):
            row = fut.result()
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
    wall = time.monotonic() - t0
    stats = summarize_rows(rows, wall)
    summary = {"stage": f"anchor_{name}", "input_tokens": in_tok, "output_tokens": out_tok, "concurrency": concurrency, "num_requests": num_reqs, "stats": stats}
    (point_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[ANCHOR {name} c={concurrency}] ok={stats['success_count']}/{num_reqs} wall={wall:.1f}s out_tps={stats['output_tok_per_s']:.1f} ttft_p50={stats['ttft_p50_s']} tpot_p50_ms={stats['tpot_p50_ms']}", flush=True)
    return summary


def run_agentx_replay(router_url: str, workload_path: Path, endpoints: dict, out_dir: Path, max_workers: int = 16, max_requests: int = 0, max_duration_s: float = 0.0) -> dict:
    replay_dir = out_dir / "agentx_replay"
    replay_dir.mkdir(parents=True, exist_ok=True)
    with workload_path.open("r", encoding="utf-8") as fh:
        header = json.loads(next(fh))
        records = [json.loads(line) for line in fh if line.strip()]
    if max_requests > 0:
        records = records[:max_requests]

    by_id = {r["request_id"]: r for r in records}
    before = {k: http_get(v + "/metrics", timeout=15.0) for k, v in endpoints.items()}
    for k, raw in before.items():
        (replay_dir / f"{k}-before.prom").write_text(raw, encoding="utf-8")

    started = {rid: threading.Event() for rid in by_id}
    completed = {rid: threading.Event() for rid in by_id}
    pending = dict(by_id)
    futures = {}
    rows = []
    t0 = time.monotonic()
    raw_path = replay_dir / "responses.jsonl"

    def run_one(record: dict):
        rid = record["request_id"]
        started[rid].set()
        in_tok = int(record["input_length"])
        out_tok = int(record["output_length"])
        prompt = " hello" * in_tok
        try:
            row = send_streaming_generate(router_url, prompt, out_tok, rid, ignore_eos=True, timeout=1800.0)
            row["ok"] = True
            row["play_id"] = record["play_id"]
            row["source_play_ordinal"] = record["source_play_ordinal"]
            row["input_tokens_expected"] = in_tok
            row["output_tokens_expected"] = out_tok
            row["scheduled_ms"] = float(record.get("not_before_ms", 0.0))
            return row
        except Exception as exc:
            return {"request_id": rid, "play_id": record["play_id"], "source_play_ordinal": record["source_play_ordinal"], "ok": False, "error": repr(exc), "input_tokens_expected": in_tok, "output_tokens_expected": out_tok, "scheduled_ms": float(record.get("not_before_ms", 0.0))}
        finally:
            completed[rid].set()

    with raw_path.open("w", encoding="utf-8") as fh, concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        while pending or futures:
            elapsed_s = time.monotonic() - t0
            if max_duration_s > 0 and elapsed_s >= max_duration_s:
                pending.clear()
            elapsed_ms = elapsed_s * 1000.0
            submitted = False
            for rid, rec in list(pending.items()):
                if float(rec.get("not_before_ms", 0.0)) > elapsed_ms:
                    continue
                deps_ok = True
                for dep in rec.get("dependencies", []):
                    parent = dep["request_id"]
                    if parent not in by_id:
                        continue
                    ev = started[parent] if dep.get("trigger") == "dispatch" else completed[parent]
                    if not ev.is_set():
                        deps_ok = False
                        break
                if not deps_ok:
                    continue
                futures[ex.submit(run_one, rec)] = rid
                del pending[rid]
                submitted = True

            for fut in list(futures):
                if not fut.done():
                    continue
                futures.pop(fut)
                row = fut.result()
                row["finished_ms"] = (time.monotonic() - t0) * 1000.0
                rows.append(row)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                if len(rows) % 10 == 0 or (not pending and not futures):
                    ok_cnt = sum(1 for r in rows if r.get("ok"))
                    print(f"[AGENTX] done={len(rows)}/{len(records)} ok={ok_cnt} elapsed={time.monotonic()-t0:.1f}s", flush=True)
            if pending and not submitted:
                time.sleep(0.05)

    wall = time.monotonic() - t0
    after = {k: http_get(v + "/metrics", timeout=15.0) for k, v in endpoints.items()}
    for k, raw in after.items():
        (replay_dir / f"{k}-after.prom").write_text(raw, encoding="utf-8")
    summary = {"stage": "agentx_replay", "workload_header": header, "target_requests": len(records), "stats": summarize_rows(rows, wall), "metrics_before": {k: parse_transfer_metrics(v) for k, v in before.items()}, "metrics_after": {k: parse_transfer_metrics(v) for k, v in after.items()}}
    (replay_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[AGENTX DONE] ok={summary['stats']['success_count']}/{len(rows)} wall={wall:.1f}s out_tps={summary['stats']['output_tok_per_s']:.1f} ttft_p50={summary['stats']['ttft_p50_s']} tpot_p50_ms={summary['stats']['tpot_p50_ms']}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--router", required=True)
    parser.add_argument("--p1", required=True)
    parser.add_argument("--p2", required=True)
    parser.add_argument("--decode", required=True)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--group", default="C_ep32_dpa_on")
    parser.add_argument("--skip-agentx", action="store_true")
    parser.add_argument("--agentx-max-duration-s", type=float, default=7200.0)
    parser.add_argument("--anchors-spec", default="", help="Comma-separated name:in:out:conc:nreq")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    endpoints = {"p1": args.p1, "p2": args.p2, "decode": args.decode}

    workers = read_json(args.router.rstrip("/") + "/workers")["workers"]
    (out_dir / "workers.json").write_text(json.dumps(workers, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    healthy = [w for w in workers if w.get("is_healthy")]
    p_cnt = sum(w.get("worker_type") == "prefill" for w in healthy)
    d_cnt = sum(w.get("worker_type") == "decode" for w in healthy)
    print(f"[INIT] group={args.group} healthy prefill={p_cnt} decode={d_cnt}", flush=True)
    if p_cnt < 2 or d_cnt < 1:
        raise RuntimeError(f"Expected >=2 healthy prefill and >=1 healthy decode, got p={p_cnt} d={d_cnt}")

    poller = MetricsPoller(endpoints, out_dir / "engine_metrics", interval=5.0)
    poller.start()
    all_summaries = {"group": args.group, "workers_count": {"prefill": p_cnt, "decode": d_cnt}, "stages": []}
    try:
        all_summaries["stages"].append(run_smoke(args.router, endpoints, out_dir))
        if args.anchors_spec.strip():
            anchors = []
            for item in args.anchors_spec.replace(";", ",").replace("|", ",").split(","):
                item = item.strip()
                if not item:
                    continue
                nm, it, ot, cc, nr = item.split(":")
                anchors.append((nm, int(it), int(ot), int(cc), int(nr)))
        else:
            anchors = [
                ("A1_8k1k", 8192, 1024, 1, 3),
                ("A1_8k1k", 8192, 1024, 4, 8),
                ("A1_8k1k", 8192, 1024, 8, 16),
                ("A2_2560_4k", 2560, 4096, 1, 3),
                ("A2_2560_4k", 2560, 4096, 4, 8),
                ("A2_2560_4k", 2560, 4096, 8, 16),
            ]
        for name, in_tok, out_tok, conc, nreq in anchors:
            all_summaries["stages"].append(run_anchor_point(args.router, name, in_tok, out_tok, conc, nreq, out_dir))
        if not args.skip_agentx:
            all_summaries["stages"].append(run_agentx_replay(args.router, Path(args.workload), endpoints, out_dir, max_workers=16, max_duration_s=args.agentx_max_duration_s))
    finally:
        poller.stop()
        all_summaries["poller"] = {"samples": poller.samples, "errors": poller.errors}
        (out_dir / "suite_summary.json").write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
