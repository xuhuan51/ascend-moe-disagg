#!/usr/bin/env python3
"""
Unified streaming benchmark & monitoring driver for GLM-5.3 W8A8 910C 2P2D.
"""
import argparse
import array
import concurrent.futures
import hashlib
import json
import math
import os
import random
import sys
import threading
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# Calibrated against /models/GLM-5.3-w8a8/tokenizer.json (BPE):
# - Every entry in CALIBRATED_STARTERS is 1 token without a leading space.
# - Every entry in CALIBRATED_WORDS is 1 token with a single leading space (' ' + word).
# Thus " ".join([starter] + words) has exact token length == len(words) + 1 (excluding optional BOS).
CALIBRATED_STARTERS = (
    "the", "data", "model", "layer", "cache", "index", "token", "batch",
    "queue", "state", "graph", "value", "score", "weight", "block", "stream",
    "worker", "server", "client", "router", "decode", "matrix", "vector", "tensor",
    "kernel", "memory", "device", "thread", "buffer", "offset", "stride", "bucket",
)

CALIBRATED_WORDS = tuple(dict.fromkeys((
    "the", "data", "model", "layer", "cache", "index", "token", "batch", "queue", "state", "graph", "value", "score", "weight",
    "block", "stream", "worker", "server", "client", "router", "decode", "matrix", "vector", "tensor", "kernel", "memory",
    "device", "thread", "buffer", "offset", "stride", "bucket", "metric", "config", "schema", "parser", "branch", "merged",
    "commit", "result", "output", "target", "source", "window", "header", "footer", "packet", "socket", "portal", "module",
    "import", "return", "assert", "except", "format", "string", "number", "object", "record", "filter", "sorted", "reduce",
    "mapped", "update", "delete", "insert", "select", "create", "verify", "status", "health", "signal", "active", "locked",
    "shared", "unique", "global", "static", "public", "nested", "simple", "linear", "scaled", "normal", "custom", "manual",
    "bridge", "switch", "layout", "region", "margin", "border", "column", "domain", "anchor", "replay", "prompt", "sample",
    "budget", "quota", "cluster", "policy", "prefix", "suffix", "parent", "child", "launch", "python", "script", "runner",
    "expert", "hidden", "layers", "blocks", "stages", "tokens", "chunks", "frames", "cycles", "checks", "counts", "errors",
    "ratios", "values", "labels", "fields", "tables", "charts", "points", "curves", "bounds", "limits", "guards", "timers",
    "events", "queues", "stacks", "graphs", "arrays", "tuples", "lists", "dicts", "float", "bytes", "chars", "lines",
    "files", "paths", "names", "types", "modes", "flags", "ports", "hosts", "nodes", "ranks", "tasks", "steps", "items",
    "pairs", "edges", "links", "roots", "trees", "loops", "calls", "hooks", "locks", "pipes", "pools", "loads", "reads",
    "writes", "tests", "suite", "smoke", "probe", "trace", "debug", "audit", "build", "clean", "check", "patch", "apply",
    "clone", "fetch", "merge", "reset", "stage", "delta", "epoch", "phase", "round", "turns", "plays", "shots", "seeds",
    "drift", "noise", "scale", "speed", "power", "depth", "width", "shape", "order", "level", "grade", "class", "group",
    "units", "parts", "piece", "slice", "chunk", "split", "range", "span", "step", "jump", "wait", "sleep", "retry", "abort",
    "raise", "catch", "match", "parse", "store", "flush", "drain", "close", "start", "enter", "leave", "yield", "await",
    "async", "final", "const", "local", "outer", "inner", "upper", "lower", "first", "third", "fifth", "sixth", "seven",
    "eight", "ninth", "tenth", "alpha", "beta", "gamma", "prime", "shift", "align", "prune", "query", "count", "total",
    "clear", "valid", "ready", "empty", "solid", "dense", "sparse", "fast", "quick", "quiet", "exact", "fresh", "sharp",
    "broad", "short", "brief", "smart", "plain", "basic", "core", "main", "base", "head", "tail", "body", "side", "edge",
    "node", "link", "path", "tree", "list", "dict", "hash",
)))
_WORD_TO_IDX = {w: i for i, w in enumerate(CALIBRATED_WORDS)}
_STARTER_INDICES = [_WORD_TO_IDX[w] for w in CALIBRATED_STARTERS]


def _seed_int(key: str) -> int:
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")


def _gen_word_indices(seed_key: str, count: int, with_starter: bool = False) -> array.array:
    arr = array.array("H")
    if count <= 0:
        return arr
    rng = random.Random(_seed_int(seed_key))
    n_words = len(CALIBRATED_WORDS)
    if with_starter:
        arr.append(_STARTER_INDICES[rng.randrange(len(_STARTER_INDICES))])
        rem = count - 1
    else:
        rem = count
    if rem > 0:
        arr.fromlist(rng.choices(range(n_words), k=rem))
    return arr


def _render_word_indices(indices: array.array) -> str:
    if not indices:
        return CALIBRATED_STARTERS[0]
    return " ".join(CALIBRATED_WORDS[i] for i in indices)


REALISTIC_PASSAGES = (
    (
        "In disaggregated large language model serving, separating prefill and decode pools prevents compute-bound "
        "prompt ingestion from stalling memory-bandwidth-bound token generation. When deploying a sparse Mixture-of-Experts "
        "architecture across multi-node accelerators, experts are sharded across ranks while attention layers can use data "
        "parallelism to scale batch capacity. Effective KV cache transfer over high-bandwidth interconnects requires strict "
        "HBM headroom budgeting so dynamic communication buffers never collide with static KV pools."
    ),
    (
        "Consider a ring-based distributed consensus protocol with bounded clock drift and asynchronous message delivery. "
        "Each replica maintains a monotonically increasing epoch counter, a replicated write-ahead log, and a watermark "
        "tracking committed entries. To minimize tail latency under bursty workloads, leaders batch append requests while "
        "enforcing backpressure whenever in-flight replication queues exceed the configured memory limit."
    ),
    (
        "def merge_k_sorted_streams(streams):\n"
        "    import heapq\n"
        "    heap = []\n"
        "    for idx, iterator in enumerate(streams):\n"
        "        first = next(iterator, None)\n"
        "        if first is not None:\n"
        "            heapq.heappush(heap, (first, idx, iterator))\n"
        "    while heap:\n"
        "        val, idx, iterator = heapq.heappop(heap)\n"
        "        yield val\n"
        "        nxt = next(iterator, None)\n"
        "        if nxt is not None:\n"
        "            heapq.heappush(heap, (nxt, idx, iterator))\n"
    ),
    (
        "In numerical linear algebra, preconditioned conjugate gradient accelerates convergence for symmetric positive "
        "definite sparse systems by clustering eigenvalues around unity. Given matrix A, right-hand side b, and incomplete "
        "Cholesky preconditioner M, each iteration performs one sparse matrix-vector product, two inner products, and one "
        "triangular solve. Rounding errors can erode orthogonality of search directions, motivating periodic residual refresh."
    ),
    (
        "Modern operating systems combine slab allocators with NUMA-aware page placement to reduce cross-socket memory "
        "traffic. When accelerator runtimes pin host memory for direct DMA transfers, duplicate pinned allocations across "
        "tensor-parallel ranks can exhaust host page tables and trigger severe OS reclaim stalls. Deduplicating shared host "
        "buffers onto rank zero and broadcasting over intra-node interconnects eliminates PCIe contention and stabilizes latency."
    ),
    (
        "Speculative decoding pairs a lightweight draft head with periodic parallel verification by the target model. "
        "Its end-to-end speedup depends on the mean acceptance length, the ratio between draft overhead and target forward "
        "time, and the active decode batch size. Under high concurrency where the target model transitions from memory-bound "
        "to compute-bound, extra verification tokens increase arithmetic cost and can shift the crossover point."
    ),
    (
        "In compiler optimization, loop tiling partitions multidimensional iteration spaces into cache-resident blocks "
        "so inner-loop operands remain in on-chip SRAM. Combined with double buffering, asynchronous DMA loads for tile k+1 "
        "overlap with matrix multiply-accumulate instructions on tile k, hiding external HBM latency and pushing utilization "
        "closer to hardware roofline limits."
    ),
    (
        "Distributed observability pipelines separate fast control-plane counters from detailed offline trace capture. "
        "Request-level logs record time to first token, inter-token latency, completion counts, and finish reasons, while "
        "five-second hardware telemetry tracks compute utilization, memory bandwidth, and KV cache occupancy so capacity "
        "bottlenecks can be localized without perturbing steady-state serving."
    ),
    (
        "High-throughput RDMA transports rely on registered memory regions and queue pairs to bypass kernel TCP stacks. "
        "When multiple worker processes share a single physical NIC port, incast congestion during all-to-all dispatch can "
        "trigger PFC pause frames and head-of-line blocking unless traffic classes, ECN marking thresholds, and message "
        "chunk sizes are tuned jointly with collective communication buffer limits."
    ),
    (
        "Log-structured merge trees convert random key-value updates into sequential append-only writes backed by immutable "
        "sorted string tables. Background compaction reclaims obsolete tombstones and bounds read amplification, but sudden "
        "compaction bursts compete with foreground query latency for NVMe IOPS and PCIe bandwidth unless rate-limited."
    ),
    (
        "In W8A8 integer quantization for Mixture-of-Experts layers, per-channel weight scales are paired with dynamic "
        "per-token activation scales to preserve outlier precision across gated linear units. Choosing block-aligned "
        "matrix layouts minimizes on-chip transpose overhead and keeps vector quantization units overlapped with cube cores."
    ),
    (
        "Cost-based relational query optimizers estimate join cardinality using multi-column histograms and hyperloglog "
        "sketches. Skewed join keys frequently violate independence assumptions, causing hash tables to spill to temporary "
        "disk partitions; adaptive runtime re-optimization mitigates this by switching to broadcast joins mid-flight."
    ),
    (
        "class TokenBucketLimiter:\n"
        "    def __init__(self, rate_per_s: float, burst: float):\n"
        "        self.rate = rate_per_s\n"
        "        self.capacity = burst\n"
        "        self.tokens = burst\n"
        "    def allow(self, dt_s: float, cost: float = 1.0) -> bool:\n"
        "        self.tokens = min(self.capacity, self.tokens + dt_s * self.rate)\n"
        "        if self.tokens >= cost:\n"
        "            self.tokens -= cost\n"
        "            return True\n"
        "        return False\n"
    ),
    (
        "Modern TLS 1.3 handshakes achieve single round-trip session establishment by combining ephemeral Diffie-Hellman "
        "key shares with authenticated encryption cipher suites. Hardware AES-GCM offload reduces CPU overhead at high "
        "connection churn, while session ticket rotation preserves forward secrecy across stateless reverse proxies."
    ),
    (
        "Zero-copy serialization formats lay out nested structs in deterministic little-endian byte buffers so readers "
        "traverse fields via relative offsets without allocating intermediate heap objects. Enforcing alignment invariants "
        "and bounds checks at buffer boundaries prevents out-of-bounds reads when parsing untrusted network frames."
    ),
    (
        "Cluster job schedulers balance gang-scheduling locality against queue fairness by scoring candidate node sets on "
        "network switch topology, thermal headroom, and historical hardware fault counters. Proactive health probes that "
        "quarantine degraded accelerators before gang allocation prevent silent stragglers across multi-node collectives."
    ),
)

DEFAULT_REALISTIC_TOKENS_PER_WORD = 1.53


def load_optional_tokenizer(tokenizer_path: str):
    if not tokenizer_path:
        return None
    p = Path(tokenizer_path)
    tok_json = p / "tokenizer.json" if p.is_dir() else p
    try:
        from tokenizers import Tokenizer  # type: ignore

        if tok_json.is_file():
            return Tokenizer.from_file(str(tok_json))
    except Exception:
        pass
    try:
        from transformers import AutoTokenizer  # type: ignore

        return AutoTokenizer.from_pretrained(str(p), trust_remote_code=True, local_files_only=True)
    except Exception as exc:
        print(f"[WARN] Could not load tokenizer from {tokenizer_path!r}: {exc!r}; falling back to calibrated word ratio.", flush=True)
        return None


def _encode_token_ids(tokenizer, text: str) -> list:
    if hasattr(tokenizer, "encode"):
        enc = tokenizer.encode(text)
        if hasattr(enc, "ids"):
            return list(enc.ids)
        return list(enc)
    return []


def _decode_token_ids(tokenizer, ids: list) -> str:
    if hasattr(tokenizer, "decode"):
        return tokenizer.decode(ids)
    return ""

REALISTIC_PROMPTS = (
    "Analyze the architectural bottlenecks in the context above and write a detailed, step-by-step engineering design covering trade-offs, failure modes, and verification metrics:\n",
    "Based on the technical notes above, explain the underlying algorithmic principles, derive complexity bounds, and provide a clean Python implementation with edge-case handling:\n",
    "Synthesize the system mechanisms described above into a structured troubleshooting guide with root-cause hypotheses, diagnostic commands, and quantitative acceptance criteria:\n",
    "Compare alternative designs implied by the material above, evaluate memory versus latency trade-offs under varying batch sizes, and recommend a concrete production configuration:\n",
)


def load_corpus_dir_passages(corpus_dir: str, max_passages: int = 512) -> list:
    if not corpus_dir:
        return []
    root = Path(corpus_dir)
    if not root.exists():
        return []
    passages = []
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".md", ".csv", ".jsonl"})
    for fp in files:
        if len(passages) >= max_passages:
            break
        try:
            text = fp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if fp.suffix.lower() == ".jsonl":
            for line in text.splitlines():
                if len(passages) >= max_passages:
                    break
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if isinstance(obj, dict):
                    cand = obj.get("text") or obj.get("prompt") or obj.get("question") or ""
                    if isinstance(cand, str) and len(cand.split()) >= 20:
                        passages.append(cand.strip())
        else:
            for block in text.split("\n\n"):
                if len(passages) >= max_passages:
                    break
                blk = " ".join(block.split())
                if len(blk.split()) >= 20:
                    passages.append(blk)
    return passages


def build_realistic_prompt(
    target_tokens: int,
    seed_idx: int,
    stage_name: str = "anchor",
    extra_passages=None,
    tokenizer=None,
    tokens_per_word: float = DEFAULT_REALISTIC_TOKENS_PER_WORD,
) -> str:
    n = max(1, int(target_tokens))
    rng = random.Random(_seed_int(f"realistic:{stage_name}:{n}:{seed_idx}"))
    pool = list(extra_passages) if extra_passages else list(REALISTIC_PASSAGES)
    if not pool:
        pool = list(REALISTIC_PASSAGES)
    # Empirically calibrated for GLM-5.3 BPE on technical English/code prose (~1.53 tokens/word).
    # When a tokenizer is supplied, over-generate slightly and trim to exact target_tokens.
    ratio = max(0.5, float(tokens_per_word))
    target_words = max(8, int(round((n / ratio) * (1.15 if tokenizer is not None else 1.0))))
    instruction = REALISTIC_PROMPTS[seed_idx % len(REALISTIC_PROMPTS)]
    parts = [f"[Case {stage_name}-{seed_idx}] Context:\n"]
    word_count = len(parts[0].split()) + len(instruction.split())
    order = list(range(len(pool)))
    rng.shuffle(order)
    cursor = 0
    section = 1
    while word_count < target_words:
        passage = pool[order[cursor % len(order)]]
        cursor += 1
        if cursor % len(order) == 0:
            rng.shuffle(order)
        chunk = f"Section {section} (id={seed_idx}.{section}): {passage}"
        c_words = chunk.split()
        rem = target_words - word_count
        if len(c_words) > rem:
            parts.append(" ".join(c_words[:rem]))
            word_count += rem
            break
        parts.append(chunk)
        word_count += len(c_words)
        section += 1
    parts.append("\n" + instruction)
    prompt = "\n".join(parts)
    if tokenizer is not None:
        ids = _encode_token_ids(tokenizer, prompt)
        while len(ids) < n:
            passage = pool[order[cursor % len(pool)]]
            cursor += 1
            if cursor % len(order) == 0:
                rng.shuffle(order)
            parts.insert(-1, f"Section {section} (id={seed_idx}.{section}): {passage}")
            section += 1
            prompt = "\n".join(parts)
            ids = _encode_token_ids(tokenizer, prompt)
        if len(ids) > n:
            prompt = _decode_token_ids(tokenizer, ids[:n])
    return prompt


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


def _extract_server_error(payload) -> str:
    if not isinstance(payload, dict):
        return ""
    if payload.get("error"):
        err = payload["error"]
        if isinstance(err, dict):
            return str(err.get("message") or err)
        return str(err)
    if payload.get("object") == "error":
        return str(payload.get("message") or payload.get("detail") or payload)
    if payload.get("detail") and "text" not in payload and "meta_info" not in payload:
        return str(payload["detail"])
    return ""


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
        raw_body = resp.read().decode("utf-8", errors="replace")
        payload = json.loads(raw_body)
    t_end = time.monotonic()
    srv_err = _extract_server_error(payload)
    if srv_err:
        raise RuntimeError(f"server_error status={http_status} detail={srv_err}")
    meta = payload.get("meta_info", {})
    full_text = payload.get("text", "")
    prompt_tokens = meta.get("prompt_tokens")
    completion_tokens = meta.get("completion_tokens") or 0
    if not full_text.strip() or completion_tokens <= 0:
        raise RuntimeError(f"empty_output status={http_status} meta={meta}")
    e2e = t_end - t_start
    row = {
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
    if meta.get("spec_accept_length") is not None:
        row["spec_accept_length"] = meta.get("spec_accept_length")
    if meta.get("spec_accept_rate") is not None:
        row["spec_accept_rate"] = meta.get("spec_accept_rate")
    return row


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
    server_err = ""
    non_data_lines = []

    with OPENER.open(req, timeout=timeout) as resp:
        http_status = getattr(resp, "status", 200)
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            if not line.startswith("data:"):
                if not line.startswith(":") and not line.startswith("event:"):
                    non_data_lines.append(line)
                    try:
                        maybe_err = _extract_server_error(json.loads(line))
                        if maybe_err:
                            server_err = maybe_err
                    except json.JSONDecodeError:
                        pass
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            now = time.monotonic()
            try:
                payload = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            maybe_err = _extract_server_error(payload)
            if maybe_err:
                server_err = maybe_err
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
        if server_err:
            raise RuntimeError(f"server_error status={http_status} detail={server_err}")
        if non_data_lines:
            raw_joined = " ".join(non_data_lines)
            try:
                maybe_err = _extract_server_error(json.loads(raw_joined))
            except json.JSONDecodeError:
                maybe_err = ""
            raise RuntimeError(f"server_error status={http_status} detail={maybe_err or raw_joined[:300]}")
        raise RuntimeError(f"empty_output status={http_status} meta={meta}")

    row = {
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
    if meta.get("spec_accept_length") is not None:
        row["spec_accept_length"] = meta.get("spec_accept_length")
    if meta.get("spec_accept_rate") is not None:
        row["spec_accept_rate"] = meta.get("spec_accept_rate")
    return row


def summarize_rows(rows: list, wall_s: float, *, is_smoke: bool = False, target_requests: int = 0) -> dict:
    ok = [r for r in rows if r.get("ok")]
    err = [r for r in rows if not r.get("ok")]
    strict_ok = []
    truncated_count = 0
    empty_output_count = 0
    for r in ok:
        exp_out = r.get("output_tokens_expected")
        act_out = int(r.get("output_tokens_actual") or 0)
        if not is_smoke and act_out <= 0:
            empty_output_count += 1
            truncated_count += 1
        elif not is_smoke and exp_out is not None and act_out < max(1, int(exp_out) - 1):
            truncated_count += 1
        else:
            strict_ok.append(r)

    denom_reqs = max(len(rows), int(target_requests or 0))
    ttfts = [r["ttft_s"] for r in strict_ok if r.get("ttft_s") is not None]
    tpots = [r["tpot_s"] for r in strict_ok if r.get("tpot_s") is not None]
    e2es = [r["e2e_s"] for r in strict_ok if r.get("e2e_s") is not None]
    total_out = sum(int(r.get("output_tokens_actual") or 0) for r in strict_ok)
    total_in = sum(int(r.get("prompt_tokens_actual") or 0) for r in strict_ok)

    def _count_sla(ttft_max_s: float, tpot_max_s: float) -> int:
        return sum(
            1
            for r in strict_ok
            if (r.get("ttft_s") is not None and r["ttft_s"] <= ttft_max_s)
            and (r.get("tpot_s") is not None and r["tpot_s"] <= tpot_max_s)
        )

    good_2s_100ms = _count_sla(2.0, 0.100)
    good_2s_50ms = _count_sla(2.0, 0.050)
    good_8s_50ms = _count_sla(8.0, 0.050)
    good_2s_80ms = _count_sla(2.0, 0.080)
    good_8s_80ms = _count_sla(8.0, 0.080)
    return {
        "total_requests": denom_reqs,
        "completed_requests": len(rows),
        "success_count": len(ok),
        "strict_ok_count": len(strict_ok),
        "truncated_count": truncated_count,
        "empty_output_count": empty_output_count,
        "error_count": len(err),
        "success_rate": (len(ok) / denom_reqs) if denom_reqs else 0.0,
        "strict_ok_rate": (len(strict_ok) / denom_reqs) if denom_reqs else 0.0,
        "wall_seconds": wall_s,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "output_tok_per_s": (total_out / wall_s) if wall_s > 0 else 0.0,
        "req_per_s": (len(strict_ok) / wall_s) if wall_s > 0 else 0.0,
        "goodput_2s_100ms_req_per_s": (good_2s_100ms / wall_s) if wall_s > 0 else 0.0,
        "goodput_2s_50ms_req_per_s": (good_2s_50ms / wall_s) if wall_s > 0 else 0.0,
        "goodput_8s_50ms_req_per_s": (good_8s_50ms / wall_s) if wall_s > 0 else 0.0,
        "goodput_2s_80ms_req_per_s": (good_2s_80ms / wall_s) if wall_s > 0 else 0.0,
        "goodput_8s_80ms_req_per_s": (good_8s_80ms / wall_s) if wall_s > 0 else 0.0,
        "sla_pass_rate_2s_50ms": (good_2s_50ms / denom_reqs) if denom_reqs else 0.0,
        "sla_pass_rate_8s_50ms": (good_8s_50ms / denom_reqs) if denom_reqs else 0.0,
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


def make_prompt(
    target_tokens: int,
    seed_idx: int,
    stage_name: str = "anchor",
    corpus_mode: str = "calibrated",
    corpus_passages=None,
    tokenizer=None,
    tokens_per_word: float = DEFAULT_REALISTIC_TOKENS_PER_WORD,
) -> str:
    if corpus_mode in ("realistic", "dir"):
        return build_realistic_prompt(
            target_tokens,
            seed_idx,
            stage_name=stage_name,
            extra_passages=corpus_passages,
            tokenizer=tokenizer,
            tokens_per_word=tokens_per_word,
        )
    n = max(1, int(target_tokens))
    indices = _gen_word_indices(f"anchor:{stage_name}:{n}:{seed_idx}", n, with_starter=True)
    return _render_word_indices(indices)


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
        "stats": summarize_rows(rows, wall, is_smoke=True),
        "metrics_before": {k: parse_transfer_metrics(v) for k, v in before.items()},
        "metrics_after": {k: parse_transfer_metrics(v) for k, v in after.items()},
        "rows": rows,
    }
    (smoke_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SMOKE] ok={summary['stats']['success_count']}/{len(rows)} wall={wall:.1f}s ttft_p50={summary['stats']['ttft_p50_s']} tpot_p50_ms={summary['stats']['tpot_p50_ms']}", flush=True)
    if summary["stats"]["success_count"] < 1:
        raise RuntimeError(f"Smoke failed: {summary['stats']}")
    return summary


def run_anchor_point(
    router_url: str,
    name: str,
    in_tok: int,
    out_tok: int,
    concurrency: int,
    num_reqs: int,
    out_dir: Path,
    corpus_mode: str = "calibrated",
    corpus_passages=None,
    tokenizer=None,
    tokens_per_word: float = DEFAULT_REALISTIC_TOKENS_PER_WORD,
) -> dict:
    point_dir = out_dir / f"anchor_{name}_c{concurrency}"
    point_dir.mkdir(parents=True, exist_ok=True)
    raw_path = point_dir / "requests_raw.jsonl"

    def worker(i: int):
        rid = f"{name}-c{concurrency}-{i:03d}"
        prompt = make_prompt(
            in_tok,
            i,
            stage_name=f"{name}-c{concurrency}",
            corpus_mode=corpus_mode,
            corpus_passages=corpus_passages,
            tokenizer=tokenizer,
            tokens_per_word=tokens_per_word,
        )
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
    stats = summarize_rows(rows, wall, target_requests=num_reqs)
    summary = {"stage": f"anchor_{name}", "input_tokens": in_tok, "output_tokens": out_tok, "concurrency": concurrency, "num_requests": num_reqs, "corpus_mode": corpus_mode, "stats": stats}
    (point_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[ANCHOR {name} c={concurrency}] ok={stats['success_count']}/{num_reqs} wall={wall:.1f}s out_tps={stats['output_tok_per_s']:.1f} ttft_p50={stats['ttft_p50_s']} tpot_p50_ms={stats['tpot_p50_ms']}", flush=True)
    return summary


def run_rate_sweep_point(
    router_url: str,
    name: str,
    in_tok: int,
    out_tok: int,
    qps: float,
    num_reqs: int,
    out_dir: Path,
    arrival_pattern: str = "poisson",
    arrival_seed: int = 42,
    max_concurrency: int = 0,
    corpus_mode: str = "calibrated",
    corpus_passages=None,
    tokenizer=None,
    tokens_per_word: float = DEFAULT_REALISTIC_TOKENS_PER_WORD,
) -> dict:
    if qps <= 0:
        raise ValueError(f"qps must be > 0, got {qps}")
    qps_tag = f"{qps:g}".replace(".", "p")
    stage_name = f"rate_{name}_qps{qps_tag}"
    point_dir = out_dir / stage_name
    point_dir.mkdir(parents=True, exist_ok=True)
    raw_path = point_dir / "requests_raw.jsonl"

    rng = random.Random(_seed_int(f"rate:{stage_name}:{arrival_seed}:{arrival_pattern}"))
    offsets_s = [0.0]
    for _ in range(1, num_reqs):
        delta = rng.expovariate(qps) if arrival_pattern == "poisson" else (1.0 / qps)
        offsets_s.append(offsets_s[-1] + delta)

    eff_conc = max_concurrency if max_concurrency > 0 else min(max(1, num_reqs), max(64, int(math.ceil(qps * 60.0)) + 16))
    t0 = time.monotonic()

    def worker(i: int, scheduled_offset_s: float):
        rid = f"{name}-qps{qps_tag}-{i:04d}"
        prompt = make_prompt(
            in_tok,
            i,
            stage_name=stage_name,
            corpus_mode=corpus_mode,
            corpus_passages=corpus_passages,
            tokenizer=tokenizer,
            tokens_per_word=tokens_per_word,
        )
        actual_send_offset_s = time.monotonic() - t0
        try:
            row = send_streaming_generate(router_url, prompt, out_tok, rid, ignore_eos=True, timeout=1800.0)
            row["ok"] = True
            row["input_tokens_expected"] = in_tok
            row["output_tokens_expected"] = out_tok
            row["scheduled_offset_s"] = round(scheduled_offset_s, 4)
            row["actual_send_offset_s"] = round(actual_send_offset_s, 4)
            row["queue_wait_s"] = round(max(0.0, actual_send_offset_s - scheduled_offset_s), 4)
            return row
        except Exception as exc:
            return {
                "request_id": rid,
                "ok": False,
                "error": repr(exc),
                "input_tokens_expected": in_tok,
                "output_tokens_expected": out_tok,
                "scheduled_offset_s": round(scheduled_offset_s, 4),
                "actual_send_offset_s": round(actual_send_offset_s, 4),
                "queue_wait_s": round(max(0.0, actual_send_offset_s - scheduled_offset_s), 4),
            }

    rows = []
    futs = []
    with raw_path.open("w", encoding="utf-8") as fh, concurrent.futures.ThreadPoolExecutor(max_workers=eff_conc) as ex:
        for i, sched_s in enumerate(offsets_s):
            remain = (t0 + sched_s) - time.monotonic()
            if remain > 0:
                time.sleep(remain)
            futs.append(ex.submit(worker, i, sched_s))
        for fut in concurrent.futures.as_completed(futs):
            row = fut.result()
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()

    wall = time.monotonic() - t0
    stats = summarize_rows(rows, wall, target_requests=num_reqs)
    achieved_qps = (stats["strict_ok_count"] / wall) if wall > 0 else 0.0
    send_offsets = [float(r["actual_send_offset_s"]) for r in rows if r.get("actual_send_offset_s") is not None]
    if len(send_offsets) >= 2:
        dispatch_window_s = max(offsets_s[-1], max(send_offsets) - min(send_offsets))
        effective_arrival_qps = ((len(send_offsets) - 1) / dispatch_window_s) if dispatch_window_s > 0 else qps
    else:
        dispatch_window_s = wall
        effective_arrival_qps = qps
    e2e_p50 = stats.get("e2e_p50_s") or 0.0
    drain_dominated = bool(e2e_p50 > 0.0 and dispatch_window_s < e2e_p50)
    steady_state_qualified = bool(e2e_p50 > 0.0 and dispatch_window_s >= 3.0 * e2e_p50)
    steady_goodput_8s_50ms = effective_arrival_qps * stats["sla_pass_rate_8s_50ms"]
    steady_goodput_2s_50ms = effective_arrival_qps * stats["sla_pass_rate_2s_50ms"]
    stats["dispatch_window_s"] = round(dispatch_window_s, 3)
    stats["effective_arrival_qps"] = round(effective_arrival_qps, 4)
    stats["drain_dominated"] = drain_dominated
    stats["steady_state_qualified"] = steady_state_qualified
    stats["steady_goodput_8s_50ms_req_per_s"] = round(steady_goodput_8s_50ms, 4)
    stats["steady_goodput_2s_50ms_req_per_s"] = round(steady_goodput_2s_50ms, 4)
    stats["sustained_sla_8s_50ms_90pct"] = stats["sla_pass_rate_8s_50ms"] >= 0.90
    stats["sustained_sla_2s_50ms_90pct"] = stats["sla_pass_rate_2s_50ms"] >= 0.90
    summary = {
        "stage": stage_name,
        "mode": "rate_sweep",
        "workload_name": name,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "target_qps": qps,
        "achieved_qps": round(achieved_qps, 4),
        "dispatch_window_s": round(dispatch_window_s, 3),
        "effective_arrival_qps": round(effective_arrival_qps, 4),
        "drain_dominated": drain_dominated,
        "steady_state_qualified": steady_state_qualified,
        "steady_goodput_8s_50ms_req_per_s": round(steady_goodput_8s_50ms, 4),
        "steady_goodput_2s_50ms_req_per_s": round(steady_goodput_2s_50ms, 4),
        "arrival_pattern": arrival_pattern,
        "concurrency": eff_conc,
        "num_requests": num_reqs,
        "corpus_mode": corpus_mode,
        "stats": stats,
    }
    (point_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    drain_note = " [WARN: drain-dominated burst]" if drain_dominated else ""
    print(
        f"[RATE {name} qps={qps:g} ({arrival_pattern})] ok={stats['success_count']}/{num_reqs} "
        f"wall={wall:.1f}s dispatch={dispatch_window_s:.1f}s out_tps={stats['output_tok_per_s']:.1f} "
        f"sla_2s50={stats['sla_pass_rate_2s_50ms']*100:.1f}% sla_8s50={stats['sla_pass_rate_8s_50ms']*100:.1f}% "
        f"steady_gp_8s50={steady_goodput_8s_50ms:.3f} req/s "
        f"ttft_p50={stats['ttft_p50_s']} tpot_p50_ms={stats['tpot_p50_ms']}{drain_note}",
        flush=True,
    )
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
    prompt_cache = {}
    resolving = set()

    def build_prompt_indices(rid: str) -> array.array:
        if rid in prompt_cache:
            return prompt_cache[rid]
        rec = by_id[rid]
        in_tok = max(1, int(rec["input_length"]))
        play_id = str(rec.get("play_id", "default"))
        if rid in resolving:
            arr = _gen_word_indices(f"agentx-turn:{play_id}:{rid}", in_tok, with_starter=True)
            prompt_cache[rid] = arr
            return arr
        resolving.add(rid)
        best_parent = None
        best_parent_len = -1
        for dep in rec.get("dependencies", []):
            pid = dep.get("request_id")
            if pid in by_id and str(by_id[pid].get("play_id", "")) == play_id:
                plen = int(by_id[pid].get("input_length", 0))
                if plen > best_parent_len:
                    best_parent_len = plen
                    best_parent = pid
        if best_parent is not None:
            p_arr = build_prompt_indices(best_parent)
            shared_len = min(in_tok, len(p_arr))
            arr = array.array("H", p_arr[:shared_len])
            if in_tok > shared_len:
                suffix = _gen_word_indices(f"agentx-turn:{play_id}:{rid}", in_tok - shared_len, with_starter=False)
                arr.extend(suffix)
        else:
            arr = _gen_word_indices(f"agentx-root:{play_id}:{rid}", in_tok, with_starter=True)
        resolving.remove(rid)
        prompt_cache[rid] = arr
        return arr

    for rec in records:
        build_prompt_indices(rec["request_id"])

    before = {}
    for k, v in endpoints.items():
        try:
            raw = http_get(v + "/metrics", timeout=15.0)
            before[k] = raw
            (replay_dir / f"{k}-before.prom").write_text(raw, encoding="utf-8")
        except Exception as exc:
            print(f"[AGENTX WARN] failed before metrics for {k}: {exc!r}", flush=True)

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
        prompt = _render_word_indices(prompt_cache[rid])
        try:
            row = send_streaming_generate(router_url, prompt, out_tok, rid, ignore_eos=True, timeout=600.0)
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

    hard_timed_out = False
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
    try:
        with raw_path.open("w", encoding="utf-8") as fh:
            while pending or futures:
                elapsed_s = time.monotonic() - t0
                if max_duration_s > 0 and elapsed_s >= max_duration_s:
                    pending.clear()
                if max_duration_s > 0 and elapsed_s >= max_duration_s + 120.0:
                    hard_timed_out = True
                    print(f"[AGENTX WARN] hard drain timeout ({elapsed_s:.1f}s >= {max_duration_s + 120.0:.1f}s); marking {len(futures)} in-flight requests timed out", flush=True)
                    for fut, rid in list(futures.items()):
                        if fut.done():
                            row = fut.result()
                            row["finished_ms"] = elapsed_s * 1000.0
                        else:
                            fut.cancel()
                            rec = by_id[rid]
                            row = {
                                "request_id": rid,
                                "play_id": rec["play_id"],
                                "source_play_ordinal": rec["source_play_ordinal"],
                                "ok": False,
                                "error": f"TimeoutError('agentx hard drain timeout after {elapsed_s:.1f}s')",
                                "input_tokens_expected": int(rec["input_length"]),
                                "output_tokens_expected": int(rec["output_length"]),
                                "scheduled_ms": float(rec.get("not_before_ms", 0.0)),
                                "finished_ms": elapsed_s * 1000.0,
                            }
                        rows.append(row)
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fh.flush()
                        futures.pop(fut, None)
                    break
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
                if futures and not pending:
                    time.sleep(0.1)
                elif pending and not submitted:
                    time.sleep(0.05)
    finally:
        ex.shutdown(wait=not hard_timed_out)

    wall = time.monotonic() - t0
    after = {}
    for k, v in endpoints.items():
        try:
            raw = http_get(v + "/metrics", timeout=15.0)
            after[k] = raw
            (replay_dir / f"{k}-after.prom").write_text(raw, encoding="utf-8")
        except Exception as exc:
            print(f"[AGENTX WARN] failed after metrics for {k}: {exc!r}", flush=True)
    censored = bool(hard_timed_out or len(rows) < len(records))
    summary = {
        "stage": "agentx_replay",
        "workload_header": header,
        "target_requests": len(records),
        "completed_requests": len(rows),
        "hard_timed_out": hard_timed_out,
        "censored": censored,
        "stats": summarize_rows(rows, wall, target_requests=len(records)),
        "metrics_before": {k: parse_transfer_metrics(v) for k, v in before.items()},
        "metrics_after": {k: parse_transfer_metrics(v) for k, v in after.items()},
    }
    (replay_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[AGENTX DONE] ok={summary['stats']['success_count']}/{len(rows)} wall={wall:.1f}s out_tps={summary['stats']['output_tok_per_s']:.1f} ttft_p50={summary['stats']['ttft_p50_s']} tpot_p50_ms={summary['stats']['tpot_p50_ms']}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--router", required=True)
    parser.add_argument("--p1", default="")
    parser.add_argument("--p2", default="")
    parser.add_argument("--decode", required=True)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--group", default="C_ep32_dpa_on")
    parser.add_argument("--non-pd", action="store_true", help="Single/unified Non-PD server mode (bypass /workers check)")
    parser.add_argument("--skip-agentx", action="store_true")
    parser.add_argument("--skip-anchors", action="store_true")
    parser.add_argument("--agentx-max-duration-s", type=float, default=7200.0)
    parser.add_argument("--agentx-max-workers", type=int, default=16)
    parser.add_argument("--anchors-spec", default="", help="Semicolon- or comma-separated name:in:out:conc:nreq")
    parser.add_argument("--rate-spec", default="", help="Semicolon- or comma-separated name:in:out:qps:nreq[:max_conc]")
    parser.add_argument("--arrival-pattern", choices=("poisson", "constant"), default="poisson")
    parser.add_argument("--arrival-seed", type=int, default=42)
    parser.add_argument("--corpus-mode", choices=("calibrated", "realistic", "dir"), default="calibrated")
    parser.add_argument("--corpus-dir", default="", help="Optional directory of text/jsonl files when --corpus-mode=dir")
    parser.add_argument("--tokenizer-path", default="", help="Optional model/tokenizer.json path for exact token-length trimming in realistic/dir corpus mode")
    parser.add_argument("--realistic-tokens-per-word", type=float, default=DEFAULT_REALISTIC_TOKENS_PER_WORD, help="Fallback BPE tokens-per-word ratio for realistic/dir mode when --tokenizer-path is unset")
    parser.add_argument("--extra-endpoints", default="", help="Comma-separated name=url for extra metrics polling")
    args = parser.parse_args()
    corpus_passages = load_corpus_dir_passages(args.corpus_dir) if args.corpus_mode == "dir" else None
    tokenizer = load_optional_tokenizer(args.tokenizer_path) if args.tokenizer_path else None

    if not args.non_pd and (not args.p1.strip() or not args.p2.strip()):
        parser.error("--p1 and --p2 are required unless --non-pd is set")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.non_pd:
        endpoints = {"nonpd": args.decode}
    else:
        endpoints = {"p1": args.p1, "p2": args.p2, "decode": args.decode}
    for pair in args.extra_endpoints.split(","):
        pair = pair.strip()
        if "=" in pair:
            ek, ev = pair.split("=", 1)
            if ek.strip() and ev.strip():
                endpoints[ek.strip()] = ev.strip()

    if args.non_pd:
        model_info = read_json(args.decode.rstrip("/") + "/model_info")
        (out_dir / "model_info.json").write_text(json.dumps(model_info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        p_cnt, d_cnt = 0, 1
        workers_count = {"prefill": 0, "decode": 1, "nonpd": True}
        print(f"[INIT] group={args.group} mode=non-pd endpoint={args.decode} model={model_info.get('served_model_name')}", flush=True)
    else:
        workers = read_json(args.router.rstrip("/") + "/workers")["workers"]
        (out_dir / "workers.json").write_text(json.dumps(workers, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        healthy = [w for w in workers if w.get("is_healthy")]
        p_cnt = sum(w.get("worker_type") == "prefill" for w in healthy)
        d_cnt = sum(w.get("worker_type") == "decode" for w in healthy)
        workers_count = {"prefill": p_cnt, "decode": d_cnt}
        print(f"[INIT] group={args.group} healthy prefill={p_cnt} decode={d_cnt}", flush=True)
        if p_cnt < 2 or d_cnt < 1:
            raise RuntimeError(f"Expected >=2 healthy prefill and >=1 healthy decode, got p={p_cnt} d={d_cnt}")

    poller = MetricsPoller(endpoints, out_dir / "engine_metrics", interval=5.0)
    poller.start()
    all_summaries = {"group": args.group, "workers_count": workers_count, "stages": []}
    try:
        all_summaries["stages"].append(run_smoke(args.router, endpoints, out_dir))
        if not args.skip_anchors:
            if args.anchors_spec.strip():
                anchors = []
                for item in args.anchors_spec.replace(";", ",").replace("|", ",").split(","):
                    item = item.strip()
                    if not item:
                        continue
                    parts = item.split(":")
                    if len(parts) != 5:
                        raise ValueError(
                            f"Invalid anchor item {item!r} in --anchors-spec={args.anchors_spec!r}; "
                            "expected name:in_tok:out_tok:concurrency:num_reqs"
                        )
                    nm, it, ot, cc, nr = parts
                    anchors.append((nm.strip(), int(it), int(ot), int(cc), int(nr)))
                if not anchors:
                    raise ValueError(f"No valid anchor items parsed from --anchors-spec={args.anchors_spec!r}")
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
                all_summaries["stages"].append(
                    run_anchor_point(
                        args.router,
                        name,
                        in_tok,
                        out_tok,
                        conc,
                        nreq,
                        out_dir,
                        corpus_mode=args.corpus_mode,
                        corpus_passages=corpus_passages,
                        tokenizer=tokenizer,
                        tokens_per_word=args.realistic_tokens_per_word,
                    )
                )
        if args.rate_spec.strip():
            rates = []
            for item in args.rate_spec.replace(";", ",").replace("|", ",").split(","):
                item = item.strip()
                if not item:
                    continue
                parts = item.split(":")
                if len(parts) not in (5, 6, 7):
                    raise ValueError(
                        f"Invalid rate item {item!r} in --rate-spec={args.rate_spec!r}; "
                        "expected name:in_tok:out_tok:qps:num_reqs[:max_conc|poisson|constant]"
                    )
                nm, it, ot, qps_s, nr = parts[:5]
                mc = 0
                pat = args.arrival_pattern
                for extra in parts[5:]:
                    ex_s = extra.strip().lower()
                    if ex_s in ("poisson", "constant"):
                        pat = ex_s
                    elif ex_s:
                        mc = int(ex_s)
                rates.append((nm.strip(), int(it), int(ot), float(qps_s), int(nr), mc, pat))
            for name, in_tok, out_tok, qps_val, nreq, mc, pat in rates:
                all_summaries["stages"].append(
                    run_rate_sweep_point(
                        args.router,
                        name,
                        in_tok,
                        out_tok,
                        qps_val,
                        nreq,
                        out_dir,
                        arrival_pattern=pat,
                        arrival_seed=args.arrival_seed,
                        max_concurrency=mc,
                        corpus_mode=args.corpus_mode,
                        corpus_passages=corpus_passages,
                        tokenizer=tokenizer,
                        tokens_per_word=args.realistic_tokens_per_word,
                    )
                )
        if not args.skip_agentx:
            all_summaries["stages"].append(run_agentx_replay(args.router, Path(args.workload), endpoints, out_dir, max_workers=args.agentx_max_workers, max_duration_s=args.agentx_max_duration_s))
    finally:
        poller.stop()
        all_summaries["poller"] = {"samples": poller.samples, "errors": poller.errors}
        (out_dir / "suite_summary.json").write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if any(s.get("hard_timed_out") for s in all_summaries.get("stages", []) if isinstance(s, dict)):
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)


if __name__ == "__main__":
    main()
