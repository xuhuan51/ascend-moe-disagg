#!/usr/bin/env python3
"""P3 Steady-State EP64 Decode Operator-Level Profiler Driver.

Synchronizes N concurrent streaming requests so that >=90% are actively
decoding simultaneously (zero prefill overlap), triggers SGLang's Ascend
torch_npu.profiler via /start_profile for `num_steps` pure-Decode steps,
and waits for msprof post-processing to materialize `op_statistic_*.csv`
across all Decode dies.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

REALISTIC_SEEDS = [
    "In a distributed Mixture-of-Experts serving cluster with expert parallelism across sixty-four accelerator dies, "
    "token routing exhibits pronounced layer-wise skew that interacts with All-to-All dispatch and combine barriers. "
    "Analyze the roofline limits of grouped matrix multiplication, vector SwiGLU activation, and KV cache bandwidth "
    "when decoding long reasoning chains under strict inter-token latency budgets. ",
    "Consider a multi-stage disaggregated inference pipeline separating compute-bound prefill nodes from memory-bound "
    "decode groups over high-bandwidth RDMA and SDMA interconnects. Explain how host-memory prefix caching, bounded "
    "cache-aware routing, and static graph capture prevent queue amplification and tail latency degradation across "
    "heterogeneous prompt lengths. ",
    "When designing a fault-tolerant collective communication schedule for dynamic expert load balancing, explain why "
    "batched peer-to-peer send and receive operations across multiple nodes can deadlock under cyclic buffer dependencies "
    "and how chunked synchronization with pre-warmed communicators eliminates head-of-line blocking. ",
]


def post_json(url: str, payload: dict, timeout: float = 60.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with OPENER.open(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"raw": raw}


def build_prompt(idx: int, target_tokens: int) -> str:
    seed = REALISTIC_SEEDS[idx % len(REALISTIC_SEEDS)]
    # ~1.35 tokens per word; repeat with unique prefix so radix cache never hits.
    words_needed = max(16, int(target_tokens * 0.72))
    seed_words = seed.split()
    chunks = [f"[p3-req-{idx}-{target_tokens}]"]
    while len(chunks) < words_needed:
        chunks.extend(seed_words)
    return " ".join(chunks[:words_needed])


def stream_one(
    router_url: str,
    req_idx: int,
    in_tok: int,
    out_tok: int,
    first_token_cb,
    timeout: float = 600.0,
) -> dict:
    body = {
        "text": build_prompt(req_idx, in_tok),
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": out_tok,
            "ignore_eos": True,
        },
        "stream": True,
    }
    req = urllib.request.Request(
        router_url.rstrip("/") + "/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    ttft = None
    chunks = 0
    meta = {}
    err = None
    notified = False
    try:
        with OPENER.open(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if "error" in obj:
                    err = str(obj["error"])
                    break
                if ttft is None and (obj.get("text") or obj.get("meta_info")):
                    ttft = time.monotonic() - t0
                    if not notified:
                        notified = True
                        first_token_cb()
                chunks += 1
                if isinstance(obj.get("meta_info"), dict):
                    meta = obj["meta_info"]
    except Exception as exc:
        err = repr(exc)
    finally:
        if not notified:
            first_token_cb()
    e2e = time.monotonic() - t0
    comp = int(meta.get("completion_tokens") or 0)
    tpot_ms = ((e2e - ttft) * 1000.0 / max(comp - 1, 1)) if (ttft is not None and comp > 1) else None
    return {
        "idx": req_idx,
        "ok": err is None and comp >= out_tok - 1,
        "error": err,
        "ttft_s": round(ttft, 4) if ttft is not None else None,
        "e2e_s": round(e2e, 4),
        "tpot_ms": round(tpot_ms, 3) if tpot_ms is not None else None,
        "prompt_tokens": meta.get("prompt_tokens"),
        "completion_tokens": comp,
    }


def wait_for_profile_files(profiler_dir: Path, prev_count: int, expected_new: int, timeout_s: float = 240.0) -> list[str]:
    deadline = time.monotonic() + timeout_s
    last_found: list[str] = []
    while time.monotonic() < deadline:
        if profiler_dir.exists():
            found = sorted(str(p) for p in profiler_dir.rglob("op_statistic_*.csv"))
            last_found = found
            if len(found) >= prev_count + expected_new:
                return found
        time.sleep(5.0)
    return last_found


def run_window(
    router_url: str,
    decode_url: str,
    name: str,
    in_tok: int,
    out_tok: int,
    concurrency: int,
    num_steps: int,
    activities: list[str],
    profiler_dir: Path,
    container_profiler_root: str,
    expected_dies: int,
) -> dict:
    print(f"[P3-WINDOW {name}] launching c={concurrency} in={in_tok} out={out_tok} steps={num_steps}", flush=True)
    win_host_dir = profiler_dir / name
    win_host_dir.mkdir(parents=True, exist_ok=True)
    win_container_dir = f"{container_profiler_root.rstrip('/')}/{name}"
    prev_csvs = list(win_host_dir.rglob("op_statistic_*.csv"))

    ready_target = max(1, int(concurrency * 0.90))
    ready_count = 0
    ready_lock = threading.Lock()
    ready_event = threading.Event()

    def on_first_token():
        nonlocal ready_count
        with ready_lock:
            ready_count += 1
            if ready_count >= ready_target:
                ready_event.set()

    prof_meta: dict = {
        "name": name,
        "in_tok": in_tok,
        "out_tok": out_tok,
        "concurrency": concurrency,
        "num_steps": num_steps,
        "output_dir": str(win_host_dir),
    }

    def trigger_profiler():
        got_ready = ready_event.wait(timeout=180.0)
        prof_meta["steady_decode_reached"] = got_ready
        prof_meta["ready_count_at_trigger"] = ready_count
        time.sleep(0.8)  # settle into steady ACLGraph decode
        prof_meta["start_wall_epoch"] = time.time()
        try:
            res = post_json(
                decode_url.rstrip("/") + "/start_profile",
                {
                    "num_steps": num_steps,
                    "activities": activities,
                    "output_dir": win_container_dir,
                },
                timeout=60.0,
            )
            prof_meta["start_profile_resp"] = res
            print(f"[P3-WINDOW {name}] /start_profile resp={res}", flush=True)
        except Exception as exc:
            # Fallback without output_dir if server rejects it
            prof_meta["start_profile_error_with_dir"] = repr(exc)
            try:
                res = post_json(
                    decode_url.rstrip("/") + "/start_profile",
                    {"num_steps": num_steps, "activities": activities},
                    timeout=60.0,
                )
                prof_meta["start_profile_resp"] = res
                print(f"[P3-WINDOW {name}] /start_profile fallback resp={res}", flush=True)
            except Exception as exc2:
                prof_meta["start_profile_error"] = repr(exc2)
                print(f"[P3-WINDOW {name}] /start_profile FAILED: {exc2!r}", flush=True)

    t0 = time.monotonic()
    prof_thread = threading.Thread(target=trigger_profiler, daemon=True)
    prof_thread.start()

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [
            ex.submit(stream_one, router_url, i, in_tok, out_tok, on_first_token)
            for i in range(concurrency)
        ]
        for fut in concurrent.futures.as_completed(futs):
            rows.append(fut.result())

    prof_thread.join(timeout=30.0)
    wall = time.monotonic() - t0
    prof_meta["end_wall_epoch"] = time.time()
    prof_meta["wall_s"] = round(wall, 3)

    ok_rows = [r for r in rows if r["ok"]]
    tpots = sorted(r["tpot_ms"] for r in ok_rows if r["tpot_ms"] is not None)
    ttfts = sorted(r["ttft_s"] for r in ok_rows if r["ttft_s"] is not None)
    prof_meta["ok"] = len(ok_rows)
    prof_meta["total"] = len(rows)
    prof_meta["ttft_p50_s"] = ttfts[len(ttfts) // 2] if ttfts else None
    prof_meta["tpot_p50_ms"] = tpots[len(tpots) // 2] if tpots else None
    prof_meta["tpot_p95_ms"] = tpots[min(len(tpots) - 1, int(len(tpots) * 0.95))] if tpots else None
    prof_meta["out_tps"] = round(sum(r["completion_tokens"] for r in ok_rows) / max(wall, 1e-6), 2)

    print(
        f"[P3-WINDOW {name}] done ok={len(ok_rows)}/{len(rows)} wall={wall:.1f}s "
        f"out_tps={prof_meta['out_tps']} tpot_p50={prof_meta['tpot_p50_ms']}ms; waiting for msprof CSVs...",
        flush=True,
    )
    # Wait for msprof post-processing on both window subdir and fallback root dir
    found_sub = wait_for_profile_files(win_host_dir, len(prev_csvs), expected_dies, timeout_s=180.0)
    if not found_sub:
        found_sub = sorted(str(p) for p in profiler_dir.rglob("op_statistic_*.csv"))
    prof_meta["op_statistic_csv_count"] = len(found_sub)
    print(f"[P3-WINDOW {name}] materialized op_statistic CSVs: {len(found_sub)}", flush=True)
    return prof_meta


def run_eplb_warmup(router_url: str, concurrency: int, in_tok: int, out_tok: int) -> dict:
    print(f"[P3-EPLB-WARMUP] c={concurrency} in={in_tok} out={out_tok}", flush=True)
    t0 = time.monotonic()
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(stream_one, router_url, 10000 + i, in_tok, out_tok, lambda: None) for i in range(concurrency)]
        for fut in concurrent.futures.as_completed(futs):
            rows.append(fut.result())
    wall = time.monotonic() - t0
    ok_n = sum(1 for r in rows if r["ok"])
    print(f"[P3-EPLB-WARMUP] done ok={ok_n}/{len(rows)} wall={wall:.1f}s", flush=True)
    return {"ok": ok_n, "total": len(rows), "wall_s": round(wall, 3)}


def main() -> int:
    parser = argparse.ArgumentParser(description="P3 EP64 Steady-State Decode Profiler Driver")
    parser.add_argument("--router", required=True)
    parser.add_argument("--decode", required=True)
    parser.add_argument("--profiler-dir", required=True, help="Host path to decode/profiler")
    parser.add_argument("--container-profiler-dir", required=True, help="Container path matching SGLANG_TORCH_PROFILER_DIR")
    parser.add_argument("--windows", default="c64_bs16:1024:160:64;c256_bs64:512:256:256")
    parser.add_argument("--num-steps", type=int, default=4)
    parser.add_argument("--activities", default="GPU", help="Comma-separated activities, e.g. GPU or CPU,GPU")
    parser.add_argument("--expected-dies", type=int, default=64)
    parser.add_argument("--eplb-warmup-reqs", type=int, default=0, help="If >0, run warmup batch to trigger EPLB rebalance first")
    parser.add_argument("--eplb-warmup-tokens", type=int, default=384)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    profiler_dir = Path(args.profiler_dir)
    profiler_dir.mkdir(parents=True, exist_ok=True)

    # Quick 2-request warmup so ACLGraph & SDMA channels are hot
    print("[P3-INIT] running 2-req smoke warmup...", flush=True)
    for i in range(2):
        r = stream_one(args.router, 9000 + i, 256, 16, lambda: None)
        print(f"[P3-INIT] smoke-{i} ok={r['ok']} e2e={r['e2e_s']}s err={r['error']}", flush=True)

    report: dict = {
        "router": args.router,
        "decode": args.decode,
        "profiler_dir": str(profiler_dir),
        "num_steps": args.num_steps,
        "expected_dies": args.expected_dies,
        "windows": [],
    }

    if args.eplb_warmup_reqs > 0:
        report["eplb_warmup"] = run_eplb_warmup(args.router, args.eplb_warmup_reqs, 512, args.eplb_warmup_tokens)
        time.sleep(10.0)  # let any async rebalance settle cleanly

    activities = [a.strip() for a in args.activities.split(",") if a.strip()] or ["GPU"]
    for raw_item in args.windows.replace(";", ",").split(","):
        item = raw_item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 4:
            raise ValueError(f"Expected name:in_tok:out_tok:conc, got {item!r}")
        name, it, ot, cc = parts[0].strip(), int(parts[1]), int(parts[2]), int(parts[3])
        report["windows"].append(
            run_window(
                args.router,
                args.decode,
                name,
                it,
                ot,
                cc,
                args.num_steps,
                activities,
                profiler_dir,
                args.container_profiler_dir,
                args.expected_dies,
            )
        )
        time.sleep(5.0)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[P3-DONE] wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
