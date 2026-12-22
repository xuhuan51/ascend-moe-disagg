#!/usr/bin/env python3
"""Independent short-window EP expert distribution probe (L3).

Runs AFTER clean throughput benchmarks so it never perturbs main latency/throughput.
Calls SGLang /start_expert_distribution_record -> replays N AgentX requests ->
/dump_expert_distribution_record -> /stop_expert_distribution_record.
"""
import argparse
import concurrent.futures
import json
import time
import urllib.request
from pathlib import Path

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post_json(url: str, payload: dict, timeout: float = 30.0) -> dict:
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


def send_req(router: str, text: str, max_tokens: int, rid: str) -> dict:
    body = {
        "text": text,
        "sampling_params": {"temperature": 0, "max_new_tokens": max_tokens, "ignore_eos": True},
        "stream": False,
    }
    t0 = time.monotonic()
    res = post_json(router.rstrip("/") + "/generate", body, timeout=600.0)
    return {"rid": rid, "e2e_s": round(time.monotonic() - t0, 3), "meta": res.get("meta_info", {})}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--router", required=True)
    parser.add_argument("--decode", required=True, help="Decode master endpoint e.g. http://10.218.4.39:24964")
    parser.add_argument("--workload", required=True, help="AgentX jsonl path")
    parser.add_argument("--num-requests", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--out", required=True, help="Output json report path")
    args = parser.parse_args()

    decode_base = args.decode.rstrip("/")
    report = {"decode": decode_base, "router": args.router, "started_at": time.time()}

    try:
        report["start_resp"] = post_json(decode_base + "/start_expert_distribution_record", {})
    except Exception as exc:
        report["start_error"] = repr(exc)

    prompts = []
    for line in Path(args.workload).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        in_tok = int(item.get("input_tokens") or item.get("prompt_tokens") or 4096)
        in_tok = max(2560, min(in_tok, 16384))
        text = ("Ascend 910C GLM-5.3 MoE EP32 expert routing balance workload sample. " * (in_tok // 14 + 1))[: in_tok * 4]
        prompts.append((item.get("request_id", f"ep-{len(prompts)}"), text))
        if len(prompts) >= args.num_requests:
            break

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(send_req, args.router, txt, args.max_tokens, rid) for rid, txt in prompts]
        for fut in concurrent.futures.as_completed(futs):
            try:
                rows.append(fut.result())
            except Exception as exc:
                rows.append({"error": repr(exc)})
    report["requests"] = rows

    try:
        report["dump_resp"] = post_json(decode_base + "/dump_expert_distribution_record", {})
    except Exception as exc:
        report["dump_error"] = repr(exc)
    try:
        report["stop_resp"] = post_json(decode_base + "/stop_expert_distribution_record", {})
    except Exception as exc:
        report["stop_error"] = repr(exc)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[EP-PROBE] done, requests={len(rows)}, saved={out_path}")


if __name__ == "__main__":
    main()
