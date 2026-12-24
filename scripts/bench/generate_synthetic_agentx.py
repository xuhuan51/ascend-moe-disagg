#!/usr/bin/env python3
"""
Standalone synthetic AgentX 32K multi-turn DAG trace generator.

Produces a reproducible JSONL workload matching the `dynamo.agentic_mooncake`
schema consumed by `scripts/bench/run_2p2d_suite.py`, enabling independent
reproduction without access to external cluster NFS traces.
"""
import argparse
import json
import random
from pathlib import Path


def generate_synthetic_agentx(
    out_path: Path,
    plays: int = 5,
    turns_per_play: int = 80,
    max_context: int = 32764,
    seed: int = 42,
) -> dict:
    rng = random.Random(seed)
    records = []
    play_ids = [f"synth-play-{i:02d}" for i in range(plays)]

    min_in = min(256, max(64, (max_context // 8) // 64 * 64 or 64))
    max_in = max(min_in, ((max_context - max(64, min(512, max_context // 4))) // 64) * 64)
    compact_lo = max(min_in, min(4096, (max_in // 4) // 64 * 64 or min_in))
    compact_hi = max(compact_lo, min(12288, (max_in // 2) // 64 * 64 or compact_lo))

    for p_idx, play_id in enumerate(play_ids):
        ctx_len = min(max_in, rng.choice([512, 640, 768, 1024]))
        clock_ms = float(p_idx * 400)
        prev_rid = None
        outer_idx = 0

        for turn in range(turns_per_play):
            is_inner = (prev_rid is not None) and (turn % 4 != 0)
            if is_inner:
                rid = f"synth:{play_id}:request:outer:{outer_idx}:inner:{turn}"
            else:
                outer_idx += 1
                rid = f"synth:{play_id}:request:outer:{outer_idx}"

            # Realistic multi-turn growth with occasional context compaction
            if turn > 0:
                if ctx_len >= max_in - min(1024, max(64, max_in // 8)):
                    ctx_len = rng.randint(compact_lo, compact_hi)
                else:
                    delta = rng.choice([256, 384, 512, 768, 1024, 1536])
                    ctx_len = min(max_in, ctx_len + min(delta, max(64, max_in // 4)))

            # Align input_length to 64-token page granularity like AgentX 32K
            input_len = max(min_in, min(max_in, (ctx_len // 64) * 64))
            avail_out = max(16, max_context - input_len)
            if turn == turns_per_play - 1 and p_idx == 0:
                out_len = min(avail_out, 2048)
            else:
                out_len = min(avail_out, rng.choice([64, 128, 192, 256, 384, 512, 768]))

            deps = []
            if prev_rid is not None:
                deps.append({"request_id": prev_rid, "trigger": "complete"})

            records.append(
                {
                    "request_id": rid,
                    "play_id": play_id,
                    "source_play_ordinal": turn,
                    "input_length": int(input_len),
                    "output_length": int(out_len),
                    "not_before_ms": round(clock_ms, 1),
                    "dependencies": deps,
                }
            )
            clock_ms += rng.uniform(50.0, 250.0)
            prev_rid = rid

    header = {
        "schema": "dynamo.agentic_mooncake",
        "dataset": "synthetic-agentx-32k",
        "seed": seed,
        "plays": plays,
        "turns_per_play": turns_per_play,
        "max_context": max_context,
        "num_requests": len(records),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(header, ensure_ascii=False) + "\n")
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return header


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic AgentX 32K DAG trace")
    parser.add_argument("--out", required=True, help="Output JSONL trace path")
    parser.add_argument("--plays", type=int, default=5)
    parser.add_argument("--turns-per-play", type=int, default=80)
    parser.add_argument("--max-context", type=int, default=32764)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    hdr = generate_synthetic_agentx(
        Path(args.out),
        plays=args.plays,
        turns_per_play=args.turns_per_play,
        max_context=args.max_context,
        seed=args.seed,
    )
    print(f"Generated {hdr['num_requests']} synthetic AgentX requests at {args.out}")


if __name__ == "__main__":
    main()
