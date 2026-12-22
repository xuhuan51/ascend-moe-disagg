#!/usr/bin/env python3
"""Independent short-window Decode profiler probe (L4) using SGLang /start_profile."""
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--router", required=True)
    parser.add_argument("--decode", required=True)
    parser.add_argument("--num-steps", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    decode_base = args.decode.rstrip("/")
    prompt = "Ascend 910C GLM-5.3 MoE Decode ACLGraph trace calibration prompt. " * 260
    report = {"decode": decode_base, "num_steps": args.num_steps, "concurrency": args.concurrency}

    try:
        report["start_profile"] = post_json(
            decode_base + "/start_profile",
            {"num_steps": args.num_steps, "activities": ["CPU", "GPU"]},
            timeout=60.0,
        )
    except Exception as exc:
        report["start_profile_error"] = repr(exc)

    def fire(i: int):
        body = {
            "text": f"[trace-{i}] " + prompt,
            "sampling_params": {"temperature": 0, "max_new_tokens": 32, "ignore_eos": True},
            "stream": False,
        }
        t0 = time.monotonic()
        res = post_json(args.router.rstrip("/") + "/generate", body, timeout=300.0)
        return {"i": i, "e2e_s": round(time.monotonic() - t0, 3), "meta": res.get("meta_info", {})}

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        for fut in concurrent.futures.as_completed([ex.submit(fire, i) for i in range(args.concurrency)]):
            try:
                rows.append(fut.result())
            except Exception as exc:
                rows.append({"error": repr(exc)})
    report["requests"] = rows

    try:
        report["stop_profile"] = post_json(decode_base + "/stop_profile", {}, timeout=120.0)
    except Exception as exc:
        report["stop_profile_error"] = repr(exc)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[TRACE-PROBE] done, saved={out_path}")


if __name__ == "__main__":
    main()
