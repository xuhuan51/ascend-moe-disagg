#!/usr/bin/env python3
"""Lightweight 5s NPU hardware telemetry collector (L4) using npu-smi."""
import argparse
import json
import re
import signal
import socket
import subprocess
import time
from pathlib import Path

STOP = False


def _handle_stop(signum, frame):
    global STOP
    STOP = True


def sample_die(card_id: int, chip_id: int) -> dict:
    try:
        out = subprocess.check_output(
            ["npu-smi", "info", "-t", "usages", "-i", str(card_id), "-c", str(chip_id)],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        )
    except Exception as exc:
        return {"card": card_id, "chip": chip_id, "error": repr(exc)}

    metrics = {"card": card_id, "chip": chip_id}
    patterns = {
        "hbm_pct": r"HBM Usage Rate\(%\)\s*:\s*(\d+)",
        "aicore_pct": r"Aicore Usage Rate\(%\)\s*:\s*(\d+)",
        "aivector_pct": r"Aivector Usage Rate\(%\)\s*:\s*(\d+)",
        "hbm_bw_pct": r"HBM Bandwidth Usage Rate\(%\)\s*:\s*(\d+)",
        "ctrlcpu_pct": r"Ctrlcpu Usage Rate\(%\)\s*:\s*(\d+)",
    }
    for k, pat in patterns.items():
        m = re.search(pat, out)
        if m:
            metrics[k] = int(m.group(1))
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="Output jsonl file path")
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--cards", type=int, default=8, help="Number of NPU cards (default 8 on 910C)")
    parser.add_argument("--chips-per-card", type=int, default=2, help="Dies per card (default 2 on 910C)")
    parser.add_argument("--stop-file", default="", help="Optional stop marker file")
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    host = socket.gethostname()

    with out_path.open("a", encoding="utf-8") as fh:
        while not STOP:
            if args.stop_file and Path(args.stop_file).exists():
                break
            t0 = time.monotonic()
            dies = [
                sample_die(card, chip)
                for card in range(args.cards)
                for chip in range(args.chips_per_card)
            ]
            valid = [d for d in dies if "aicore_pct" in d]
            summary = {}
            if valid:
                for key in ("hbm_pct", "aicore_pct", "aivector_pct", "hbm_bw_pct"):
                    vals = [d[key] for d in valid if key in d]
                    if vals:
                        summary[f"{key}_mean"] = round(sum(vals) / len(vals), 2)
                        summary[f"{key}_max"] = max(vals)
            row = {"ts": time.time(), "host": host, "summary": summary, "dies": dies}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            elapsed = time.monotonic() - t0
            sleep_s = max(0.5, args.interval - elapsed)
            end = time.monotonic() + sleep_s
            while not STOP and time.monotonic() < end:
                time.sleep(0.5)


if __name__ == "__main__":
    main()
