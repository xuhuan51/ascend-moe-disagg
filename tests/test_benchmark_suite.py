#!/usr/bin/env python3
"""
Independent black-box unit & regression test suite for 910C GLM-5.3 overnight scripts.

Verifies SPEC.md §2.3 contracts:
  1. scripts/bench/run_2p2d_suite.py
  2. scripts/analysis/summarize_runs.py
  3. scripts/slurm/*.sbatch & scripts/gate/{run_prefill_multi_node,run_decode_group_node}.py
"""
import ast
import csv
import http.server
import importlib.util
import json
import re
import socketserver
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SUITE_PATH = REPO_ROOT / "scripts" / "bench" / "run_2p2d_suite.py"
SUMMARIZE_PATH = REPO_ROOT / "scripts" / "analysis" / "summarize_runs.py"
PREFILL_GATE_PATH = REPO_ROOT / "scripts" / "gate" / "run_prefill_multi_node.py"
DECODE_GATE_PATH = REPO_ROOT / "scripts" / "gate" / "run_decode_group_node.py"

REQUIRED_SBATCH_FILES = [
    "launch_4p4d_ep64.sbatch",
    "launch_4p4d_2x_ep32.sbatch",
    "launch_16n_pd.sbatch",
    "launch_nonpd_4n_ep64.sbatch",
    "launch_6p2d_ep32.sbatch",
]


def load_suite_module():
    spec = importlib.util.spec_from_file_location("run_2p2d_suite_under_test", SUITE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def common_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def assert_non_repetitive(testcase: unittest.TestCase, text: str, label: str = "prompt"):
    testcase.assertGreater(len(text.strip()), 80, f"{label} unexpectedly short")
    testcase.assertNotIn(" hello" * 10, text, f"{label} still uses synthetic ' hello' padding")
    words = text.split()
    testcase.assertGreaterEqual(len(words), 30, f"{label} has too few words: {len(words)}")
    unique_words = set(words)
    testcase.assertGreaterEqual(
        len(unique_words),
        min(20, max(10, len(words) // 4)),
        f"{label} lacks lexical diversity (unique={len(unique_words)} total={len(words)})",
    )
    most_common_freq = max(words.count(w) for w in list(unique_words)[:50])
    testcase.assertLess(
        most_common_freq / len(words),
        0.25,
        f"{label} dominated by a single repeated token ({most_common_freq}/{len(words)})",
    )


class MockSGLangState:
    def __init__(self, fail_workers: bool = False, fail_metrics_after_generate: bool = False):
        self.lock = threading.Lock()
        self.fail_workers = fail_workers
        self.fail_metrics_after_generate = fail_metrics_after_generate
        self.generate_count = 0
        self.paths_seen = []
        self.requests = []  # list of (request_id, payload)
        self.metrics_counter = 0


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def start_mock_server(state: MockSGLangState):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            with state.lock:
                state.paths_seen.append(path)
                gen_seen = state.generate_count
                state.metrics_counter += 1
                mc = state.metrics_counter

            if path == "/workers":
                if state.fail_workers:
                    self.send_response(404)
                    self.end_headers()
                    self.wfile.write(b'{"error":"not found"}')
                    return
                body = json.dumps({
                    "workers": [
                        {"url": "http://127.0.0.1:1", "worker_type": "prefill", "is_healthy": True},
                        {"url": "http://127.0.0.1:2", "worker_type": "prefill", "is_healthy": True},
                        {"url": "http://127.0.0.1:3", "worker_type": "decode", "is_healthy": True},
                    ]
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/model_info":
                body = json.dumps({"served_model_name": "glm53-mock"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/metrics":
                if state.fail_metrics_after_generate and gen_seen > 0:
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(b"metrics endpoint shutdown")
                    return
                prom = (
                    f'sglang:num_running_reqs{{tp_rank="0"}} 4\n'
                    f'sglang:num_queue_reqs{{tp_rank="0"}} 0\n'
                    f'sglang:token_usage{{tp_rank="0"}} 0.25\n'
                    f'sglang:per_stage_req_latency_seconds_count{{stage="prefill_transfer_kv_cache"}} {mc}\n'
                    f'sglang:per_stage_req_latency_seconds_sum{{stage="prefill_transfer_kv_cache"}} {mc * 1.2:.3f}\n'
                    f'sglang:per_stage_req_latency_seconds_count{{stage="decode_transferred"}} {mc}\n'
                    f'sglang:per_stage_req_latency_seconds_sum{{stage="decode_transferred"}} {mc * 0.8:.3f}\n'
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(prom)
                return

            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path != "/generate":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw)
            rid = self.headers.get("X-Request-Id", "")
            with state.lock:
                state.generate_count += 1
                state.requests.append((rid, payload))

            max_new = int(payload.get("sampling_params", {}).get("max_new_tokens") or 4)
            prompt_tokens = max(1, len(payload.get("text", "").split()))
            stream = bool(payload.get("stream"))
            if not stream:
                resp = {
                    "text": "ok response",
                    "meta_info": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": max_new,
                        "finish_reason": {"type": "length"},
                    },
                }
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(resp).encode("utf-8"))
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunk1 = {
                "text": "tok1",
                "meta_info": {"prompt_tokens": prompt_tokens, "completion_tokens": 1},
            }
            chunk2 = {
                "text": "tok1 tok2",
                "meta_info": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": max_new,
                    "finish_reason": {"type": "length"},
                    "spec_accept_rate": 0.75,
                },
            }
            self.wfile.write(f"data: {json.dumps(chunk1)}\n\n".encode("utf-8"))
            self.wfile.write(f"data: {json.dumps(chunk2)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = _ThreadedHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


class TestRun2p2dSuite(unittest.TestCase):
    def setUp(self):
        self.mod = load_suite_module()

    def _make_workload(self, path: Path):
        lines = [
            json.dumps({"dataset": "synthetic-agentx", "num_requests": 4}),
            json.dumps({
                "request_id": "ax-p1-0",
                "play_id": "play_alpha",
                "source_play_ordinal": 0,
                "input_length": 160,
                "output_length": 4,
                "not_before_ms": 0,
                "dependencies": [],
            }),
            json.dumps({
                "request_id": "ax-p1-1",
                "play_id": "play_alpha",
                "source_play_ordinal": 1,
                "input_length": 280,
                "output_length": 4,
                "not_before_ms": 0,
                "dependencies": [{"request_id": "ax-p1-0", "trigger": "complete"}],
            }),
            json.dumps({
                "request_id": "ax-p1-2",
                "play_id": "play_alpha",
                "source_play_ordinal": 2,
                "input_length": 200,
                "output_length": 4,
                "not_before_ms": 0,
                "dependencies": [{"request_id": "ax-p1-1", "trigger": "complete"}],
            }),
            json.dumps({
                "request_id": "ax-p2-0",
                "play_id": "play_beta",
                "source_play_ordinal": 0,
                "input_length": 160,
                "output_length": 4,
                "not_before_ms": 0,
                "dependencies": [],
            }),
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_anchors_spec_valid_semicolon_and_comma(self):
        for delim in (";", ","):
            state = MockSGLangState()
            server, url = start_mock_server(state)
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_path = Path(tmp)
                    workload = tmp_path / "workload.jsonl"
                    self._make_workload(workload)
                    out_dir = tmp_path / "out"
                    spec_str = f"A1_8k1k:120:4:1:2{delim}A3_2k1k:100:4:2:2"
                    argv = [
                        "run_2p2d_suite.py",
                        "--router", url,
                        "--p1", url,
                        "--p2", url,
                        "--decode", url,
                        "--workload", str(workload),
                        "--out-dir", str(out_dir),
                        "--skip-agentx",
                        "--anchors-spec", spec_str,
                    ]
                    with mock.patch.object(sys, "argv", argv):
                        self.mod.main()

                    self.assertTrue((out_dir / "anchor_A1_8k1k_c1" / "summary.json").exists())
                    self.assertTrue((out_dir / "anchor_A3_2k1k_c2" / "summary.json").exists())
                    suite = json.loads((out_dir / "suite_summary.json").read_text(encoding="utf-8"))
                    stages = [s["stage"] for s in suite["stages"]]
                    self.assertIn("anchor_A1_8k1k", stages)
                    self.assertIn("anchor_A3_2k1k", stages)
            finally:
                server.shutdown()
                server.server_close()

    def test_anchors_spec_malformed_raises_value_error(self):
        for bad_spec in (" ; , | ", "A1:8192", "A1_8k1k:8192:1024:1", "A1_8k1k:8192:1024:1:3:extra", "A1:bad:1024:1:3"):
            state = MockSGLangState()
            server, url = start_mock_server(state)
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_path = Path(tmp)
                    workload = tmp_path / "workload.jsonl"
                    self._make_workload(workload)
                    out_dir = tmp_path / "out"
                    argv = [
                        "run_2p2d_suite.py",
                        "--router", url,
                        "--p1", url,
                        "--p2", url,
                        "--decode", url,
                        "--workload", str(workload),
                        "--out-dir", str(out_dir),
                        "--skip-agentx",
                        "--anchors-spec", bad_spec,
                    ]
                    with mock.patch.object(sys, "argv", argv):
                        with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad_spec!r}"):
                            self.mod.main()
            finally:
                server.shutdown()
                server.server_close()

    def test_non_repetitive_prompts_anchors_and_agentx_prefixes(self):
        # 1. Direct make_prompt check (distinct & non-repetitive)
        p0 = self.mod.make_prompt(160, 0)
        p1 = self.mod.make_prompt(160, 1)
        self.assertNotEqual(p0, p1)
        assert_non_repetitive(self, p0, "make_prompt(160, 0)")
        assert_non_repetitive(self, p1, "make_prompt(160, 1)")

        # 2. Anchor prompts sent over HTTP are distinct across request_ids & non-repetitive
        state = MockSGLangState()
        server, url = start_mock_server(state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp) / "anchor_out"
                self.mod.run_anchor_point(url, "A1_8k1k", 160, 4, 2, 4, out_dir)
                anchor_prompts = {rid: pl["text"] for rid, pl in state.requests if rid.startswith("A1_8k1k-")}
                self.assertEqual(len(anchor_prompts), 4)
                self.assertEqual(len(set(anchor_prompts.values())), 4, "Anchor prompts must be unique per request_id")
                for rid, txt in anchor_prompts.items():
                    assert_non_repetitive(self, txt, f"anchor {rid}")
        finally:
            server.shutdown()
            server.server_close()

        # 3. AgentX replay prompts share exact play_id/dependency prefix and are disjoint across play_ids
        state2 = MockSGLangState()
        server2, url2 = start_mock_server(state2)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                workload = tmp_path / "workload.jsonl"
                self._make_workload(workload)
                out_dir = tmp_path / "agentx_out"
                self.mod.run_agentx_replay(
                    url2,
                    workload,
                    {"p1": url2, "p2": url2, "decode": url2},
                    out_dir,
                    max_workers=4,
                )
                by_rid = {rid: pl["text"] for rid, pl in state2.requests}
                self.assertEqual(set(by_rid.keys()), {"ax-p1-0", "ax-p1-1", "ax-p1-2", "ax-p2-0"})
                for rid, txt in by_rid.items():
                    assert_non_repetitive(self, txt, f"agentx {rid}")

                p_a0 = by_rid["ax-p1-0"]
                p_a1 = by_rid["ax-p1-1"]
                p_a2 = by_rid["ax-p1-2"]
                p_b0 = by_rid["ax-p2-0"]

                # Same play_id + dependency preserves prefix [0..shared]
                self.assertGreaterEqual(
                    common_prefix_len(p_a0, p_a1),
                    int(len(p_a0) * 0.75),
                    "Dependent turn in same play_id must share prefix with parent",
                )
                self.assertNotEqual(p_a0, p_a1)
                self.assertGreaterEqual(
                    common_prefix_len(p_a1, p_a2),
                    int(len(p_a0) * 0.75),
                    "Turn 2 in same play_id must preserve shared prefix even when input_length shrinks",
                )
                # Distinct play_ids have disjoint prefixes
                self.assertLess(
                    common_prefix_len(p_a0, p_b0),
                    32,
                    "Distinct play_ids must have disjoint prefixes",
                )
        finally:
            server2.shutdown()
            server2.server_close()

    def test_non_pd_mode_bypasses_workers_and_polls_nonpd(self):
        state = MockSGLangState(fail_workers=True)
        server, url = start_mock_server(state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                workload = tmp_path / "workload.jsonl"
                self._make_workload(workload)
                out_dir = tmp_path / "nonpd_out"
                argv = [
                    "run_2p2d_suite.py",
                    "--non-pd",
                    "--router", url,
                    "--decode", url,
                    "--workload", str(workload),
                    "--out-dir", str(out_dir),
                    "--group", "I_nonpd_4n_ep64",
                    "--skip-anchors",
                    "--skip-agentx",
                ]
                with mock.patch.object(sys, "argv", argv):
                    self.mod.main()

                self.assertNotIn("/workers", state.paths_seen, "--non-pd must not call /workers")
                self.assertIn("/model_info", state.paths_seen, "--non-pd must validate /model_info")
                self.assertTrue((out_dir / "smoke" / "nonpd-before.prom").exists())
                self.assertTrue((out_dir / "suite_summary.json").exists())
        finally:
            server.shutdown()
            server.server_close()

    def test_agentx_post_metrics_failure_preserves_outputs(self):
        state = MockSGLangState(fail_metrics_after_generate=True)
        server, url = start_mock_server(state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                workload = tmp_path / "workload.jsonl"
                self._make_workload(workload)
                out_dir = tmp_path / "resilient_out"
                summary = self.mod.run_agentx_replay(
                    url,
                    workload,
                    {"p1": url, "p2": url, "decode": url},
                    out_dir,
                    max_workers=2,
                )
                replay_dir = out_dir / "agentx_replay"
                resp_path = replay_dir / "responses.jsonl"
                sum_path = replay_dir / "summary.json"
                self.assertTrue(resp_path.exists())
                self.assertTrue(sum_path.exists())
                rows = [json.loads(ln) for ln in resp_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(rows), 4)
                self.assertEqual(summary["stats"]["success_count"], 4)
                saved = json.loads(sum_path.read_text(encoding="utf-8"))
                self.assertEqual(saved["stats"]["success_count"], 4)
        finally:
            server.shutdown()
            server.server_close()

    def test_agentx_max_duration_hard_drain_timeout(self):
        release_event = threading.Event()
        started_slow = threading.Event()

        def fake_generate(router_url, prompt_text, max_new_tokens, request_id, ignore_eos=True, timeout=1800.0):
            if request_id == "ax-p1-0":
                started_slow.set()
                release_event.wait(timeout=2.0)
            return {
                "request_id": request_id,
                "http": 200,
                "prompt_tokens_actual": 16,
                "output_tokens_actual": max_new_tokens,
                "finish_reason": {"type": "length"},
                "ttft_s": 0.01,
                "tpot_s": 0.01,
                "e2e_s": 0.05,
                "chunk_count": 1,
                "chunk_itl_p50_s": None,
                "chunk_itl_p95_s": None,
                "text_preview": "ok",
            }

        state = MockSGLangState()
        server, url = start_mock_server(state)
        ticks = iter([0.0, 0.0, 0.2, 1.5, 125.0, 125.0, 125.0])

        def fake_monotonic():
            return next(ticks, 125.0)

        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                workload = tmp_path / "workload.jsonl"
                self._make_workload(workload)
                out_dir = tmp_path / "drain_out"
                with (
                    mock.patch.object(self.mod, "send_streaming_generate", side_effect=fake_generate),
                    mock.patch.object(self.mod.time, "monotonic", side_effect=fake_monotonic),
                ):
                    summary = self.mod.run_agentx_replay(
                        url,
                        workload,
                        {"p1": url, "p2": url, "decode": url},
                        out_dir,
                        max_workers=2,
                        max_duration_s=1.0,
                    )
                self.assertTrue(started_slow.is_set())
                rows = [
                    json.loads(ln)
                    for ln in (out_dir / "agentx_replay" / "responses.jsonl").read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                by_id = {r["request_id"]: r for r in rows}
                self.assertIn("ax-p1-0", by_id)
                self.assertFalse(by_id["ax-p1-0"]["ok"])
                self.assertIn("hard drain timeout", by_id["ax-p1-0"]["error"])
                self.assertEqual(summary["stats"]["error_count"], len([r for r in rows if not r["ok"]]))
        finally:
            release_event.set()
            server.shutdown()
            server.server_close()


class TestSummarizeRuns(unittest.TestCase):
    def _run_summarize(self, run_dirs, tmp_path: Path):
        out_md = tmp_path / "report.md"
        out_csv = tmp_path / "report.csv"
        out_json = tmp_path / "report.json"
        cmd = [
            sys.executable,
            str(SUMMARIZE_PATH),
            "--runs", *[str(r) for r in run_dirs],
            "--out-md", str(out_md),
            "--out-csv", str(out_csv),
            "--out-json", str(out_json),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"summarize_runs.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        bundle = json.loads(out_json.read_text(encoding="utf-8"))
        md_text = out_md.read_text(encoding="utf-8")
        if out_csv.exists():
            with out_csv.open("r", encoding="utf-8") as fh:
                csv_rows = list(csv.DictReader(fh))
        else:
            csv_rows = []
        return bundle, md_text, csv_rows

    def _write_stage(self, bench_dir: Path, stage_dir_name: str, stage_name: str, conc: int, in_tok: int, out_tok: int, wall_s: float, rows: list):
        sdir = bench_dir / stage_dir_name
        sdir.mkdir(parents=True, exist_ok=True)
        raw_path = sdir / "requests_raw.jsonl"
        raw_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        ok_rows = [r for r in rows if r.get("ok")]
        summary = {
            "stage": stage_name,
            "concurrency": conc,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "num_requests": len(rows),
            "stats": {
                "total_requests": len(rows),
                "success_count": len(ok_rows),
                "wall_seconds": wall_s,
                "output_tok_per_s": sum(r.get("output_tokens_actual", 0) for r in ok_rows) / wall_s,
                "req_per_s": len(ok_rows) / wall_s,
            },
        }
        (sdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def test_4p_2x_ep32_aggregation_and_5s_window_p95(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rd = tmp_path / "run_4p_2x_ep32"
            (rd / "meta").mkdir(parents=True)
            (rd / "bench" / "engine_metrics").mkdir(parents=True)
            (rd / "decode0" / "logs").mkdir(parents=True)
            (rd / "decode1" / "logs").mkdir(parents=True)

            (rd / "meta" / "config.json").write_text(json.dumps({
                "job_id": "20001",
                "group": "G_4p4d_2x_ep32_dpa_on",
                "topology": "4P + 2xEP32",
                "prefill_nodes": ["npu03", "npu04", "npu05", "npu06"],
                "decode_nodes": ["npu07", "npu08", "npu09", "npu10"],
                "decode_ep": 32,
                "decode_dp": 2,
                "dpa": 1,
            }), encoding="utf-8")

            # Logs with MTP avg_spec_accept_length=
            (rd / "decode0" / "logs" / "decode-node0.log").write_text(
                "Decode batch, #running-req: 40, #token: 4096, token usage: 0.45, avg_spec_accept_length=2.20, #retracted-req: 0, npu graph: True, gen throughput (token/s): 1100.0\n",
                encoding="utf-8",
            )
            (rd / "decode1" / "logs" / "decode-node0.log").write_text(
                "Decode batch, #running-req: 55, #token: 5120, token usage: 0.60, avg_spec_accept_length=2.60, #retracted-req: 0, npu graph: True, gen throughput (token/s): 1150.0\n",
                encoding="utf-8",
            )

            # Timeseries across p1..p4 + decode0 + decode1:
            # Window 1 (ts 1000->1005): p1 +2/+2.0, p3 +2/+4.0 => avg = 6.0/4 = 1.5s
            # Window 2 (ts 1005->1010): p2 +2/+4.0, p4 +2/+8.0 => avg = 12.0/4 = 3.0s
            # Overall prefill avg = (2+4+4+8)/(2+2+2+2) = 18/8 = 2.25s
            # Decode transferred: decode0 +1/+20.0, decode1 +3/+40.0 => avg = 60/4 = 15.0s
            # Running reqs sum per ts: ts=1000 -> 10+15=25, ts=1005 -> 40+55=95, ts=1010 -> 60+50=110 (max=110)
            # Token usage max: 0.81 (81.0%)
            def ep(run_req, tok_use, p_c=None, p_s=None, d_c=None, d_s=None):
                stages = {}
                if p_c is not None and p_s is not None:
                    stages["prefill_transfer_kv_cache"] = {"count": p_c, "sum": p_s}
                if d_c is not None and d_s is not None:
                    stages["decode_transferred"] = {"count": d_c, "sum": d_s}
                return {
                    "gauges": {
                        "sglang:num_running_reqs": run_req,
                        "sglang:num_queue_reqs": 2,
                        "sglang:token_usage": tok_use,
                    },
                    "stages": stages,
                }

            ts_rows = [
                {"ts": 1000.0, "endpoints": {
                    "p1": ep(0, 0.1, p_c=0, p_s=0.0),
                    "p2": ep(0, 0.1, p_c=0, p_s=0.0),
                    "p3": ep(0, 0.1, p_c=0, p_s=0.0),
                    "p4": ep(0, 0.1, p_c=0, p_s=0.0),
                    "decode0": ep(10, 0.20, d_c=0, d_s=0.0),
                    "decode1": ep(15, 0.30, d_c=0, d_s=0.0),
                }},
                {"ts": 1005.0, "endpoints": {
                    "p1": ep(0, 0.1, p_c=2, p_s=2.0),
                    "p2": ep(0, 0.1, p_c=0, p_s=0.0),
                    "p3": ep(0, 0.1, p_c=2, p_s=4.0),
                    "p4": ep(0, 0.1, p_c=0, p_s=0.0),
                    "decode0": ep(40, 0.45, d_c=1, d_s=20.0),
                    "decode1": ep(55, 0.72, d_c=1, d_s=10.0),
                }},
                {"ts": 1010.0, "endpoints": {
                    "p1": ep(0, 0.1, p_c=2, p_s=2.0),
                    "p2": ep(0, 0.1, p_c=2, p_s=4.0),
                    "p3": ep(0, 0.1, p_c=2, p_s=4.0),
                    "p4": ep(0, 0.1, p_c=2, p_s=8.0),
                    "decode0": ep(60, 0.81, d_c=1, d_s=20.0),
                    "decode1": ep(50, 0.60, d_c=3, d_s=40.0),
                }},
            ]
            (rd / "bench" / "engine_metrics" / "metrics_timeseries.jsonl").write_text(
                "\n".join(json.dumps(r) for r in ts_rows) + "\n", encoding="utf-8"
            )

            self._write_stage(rd / "bench", "anchor_A1_8k1k_c64", "anchor_A1_8k1k", 64, 8192, 1024, 10.0, [
                {"request_id": "r1", "ok": True, "output_tokens_actual": 1024, "output_tokens_expected": 1024, "ttft_s": 5.0, "tpot_s": 0.045, "spec_accept_rate": 0.70},
                {"request_id": "r2", "ok": True, "output_tokens_actual": 1024, "output_tokens_expected": 1024, "ttft_s": 9.0, "tpot_s": 0.045, "spec_accept_rate": 0.80},
            ])
            self._write_stage(rd / "bench", "anchor_A3_2k1k_c64", "anchor_A3_2k1k", 64, 2048, 1024, 10.0, [
                {"request_id": "r1", "ok": True, "output_tokens_actual": 1024, "output_tokens_expected": 1024, "ttft_s": 1.5, "tpot_s": 0.040, "spec_accept_length": 2.40},
                {"request_id": "r2", "ok": True, "output_tokens_actual": 1024, "output_tokens_expected": 1024, "ttft_s": 1.8, "tpot_s": 0.070, "spec_accept_length": 2.60},
                {"request_id": "r3", "ok": True, "output_tokens_actual": 1024, "output_tokens_expected": 1024, "ttft_s": 3.0, "tpot_s": 0.040, "spec_accept_length": 2.20},
            ])

            bundle, md_text, csv_rows = self._run_summarize([rd], tmp_path)
            h = bundle["health"][0]
            self.assertEqual(h["total_nodes"], 8)
            self.assertEqual(h["total_dies"], 128)
            self.assertEqual(h["decode_dies"], 64)
            self.assertEqual(h["peak_decode_running_reqs"], 110, "Must sum decode0 + decode1 per timestamp")
            self.assertAlmostEqual(h["peak_decode_kv_usage_pct"], 81.0, places=1)
            self.assertAlmostEqual(h["prefill_kv_xfer_avg_s"], 2.25, places=2)
            self.assertAlmostEqual(h["decode_kv_xfer_avg_s"], 15.0, places=2)
            self.assertIn("prefill_kv_xfer_5s_win_p95_s", h)
            self.assertIsNotNone(h["prefill_kv_xfer_5s_win_p95_s"])
            self.assertAlmostEqual(h["prefill_kv_xfer_5s_win_p95_s"], 3.7, places=2)
            self.assertTrue(
                "5s-window-avg P95" in md_text or "prefill_kv_xfer_5s_win_p95_s" in md_text,
                "Markdown must explicitly label 5s-window-avg P95",
            )

            # MTP avg_accept_length extracted from decode*.log & stage rows
            log_accept = h.get("decode_log_avg_accept_length") if "decode_log_avg_accept_length" in h else h.get("avg_accept_length")
            self.assertIsNotNone(log_accept)
            self.assertAlmostEqual(log_accept, 2.40, places=2)

            stages_by_name = {s["stage"]: s for s in bundle["stages"]}
            a3 = stages_by_name["anchor_A3_2k1k_c64"]
            a1 = stages_by_name["anchor_A1_8k1k_c64"]
            self.assertIsNotNone(a3.get("avg_accept_length"))
            self.assertAlmostEqual(a3["avg_accept_length"], 2.40, places=2)

            # Stage-aware SLA: A3_2k1k uses 2s/50ms (1/10=0.1) + aux 80ms (2/10=0.2); A1 uses 8s/50ms (1/10=0.1)
            a3_primary = a3.get("sla_goodput_primary") if "sla_goodput_primary" in a3 else a3.get("sla_goodput")
            self.assertIsNotNone(a3_primary, f"Missing stage-aware SLA primary field in {list(a3.keys())}")
            self.assertAlmostEqual(a3_primary, 0.1, places=3)
            a3_aux = a3.get("sla_goodput_aux_80ms") if "sla_goodput_aux_80ms" in a3 else a3.get("sla_goodput_aux")
            self.assertIsNotNone(a3_aux, f"Missing A3 aux (80ms) SLA field in {list(a3.keys())}")
            self.assertAlmostEqual(a3_aux, 0.2, places=3)

            a1_primary = a1.get("sla_goodput_primary") if "sla_goodput_primary" in a1 else a1.get("sla_goodput_8s_50ms")
            self.assertAlmostEqual(a1_primary, 0.1, places=3)
            self.assertGreater(len(csv_rows), 0)

    def test_nonpd_topology_and_log_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rd = tmp_path / "run_nonpd_4n"
            (rd / "meta").mkdir(parents=True)
            (rd / "bench" / "engine_metrics").mkdir(parents=True)
            (rd / "nonpd" / "logs").mkdir(parents=True)

            (rd / "meta" / "config.json").write_text(json.dumps({
                "job_id": "20002",
                "group": "I_nonpd_4n_ep64",
                "topology": "Non-PD",
                "prefill_nodes": [],
                "decode_nodes": ["npu03", "npu04", "npu05", "npu06"],
                "decode_ep": 64,
                "decode_dp": 4,
                "dpa": 1,
            }), encoding="utf-8")

            (rd / "nonpd" / "logs" / "decode-node0.log").write_text(
                "Decode batch, #running-req: 24, #token: 2048, #retracted-req: 2, npu graph: True, gen throughput (token/s): 1234.5\n"
                "Decode batch, #running-req: 16, #token: 1024, #retracted-req: 0, npu graph: False, gen throughput (token/s): 900.0\n"
                "ERROR KVTransferError: synthetic fault\n"
                "RuntimeError: halMemAlloc failed\n",
                encoding="utf-8",
            )

            (rd / "bench" / "engine_metrics" / "metrics_timeseries.jsonl").write_text(
                json.dumps({
                    "ts": 2000.0,
                    "endpoints": {
                        "nonpd": {
                            "gauges": {"sglang:num_running_reqs": 32, "sglang:num_queue_reqs": 1, "sglang:token_usage": 0.55},
                            "stages": {},
                        }
                    },
                }) + "\n",
                encoding="utf-8",
            )

            self._write_stage(rd / "bench", "anchor_A1_8k1k_c32", "anchor_A1_8k1k", 32, 8192, 1024, 10.0, [
                {"request_id": "r1", "ok": True, "output_tokens_actual": 1024, "output_tokens_expected": 1024, "ttft_s": 4.5, "tpot_s": 0.042},
            ])

            bundle, _, _ = self._run_summarize([rd], tmp_path)
            h = bundle["health"][0]
            self.assertEqual(h["topo"], "Non-PD")
            self.assertEqual(h["p_nodes"], 0)
            self.assertEqual(h["d_nodes"], 4)
            self.assertEqual(h["total_nodes"], 4)
            self.assertEqual(h["total_dies"], 64)
            self.assertEqual(h["decode_dies"], 64)
            self.assertAlmostEqual(h["npu_graph_hit_rate"], 0.5, places=3)
            self.assertEqual(h["max_retracted_reqs"], 2)
            self.assertEqual(h["kv_transfer_errors"], 1)
            self.assertEqual(h["oom_or_sdma_errors"], 1)
            self.assertEqual(h["peak_decode_running_reqs"], 32)

    def test_empty_run_zero_buckets_and_6p2d_8p8d_topologies(self):
        spec = importlib.util.spec_from_file_location("summarize_runs_under_test", SUMMARIZE_PATH)
        summ = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(summ)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. Empty run directory (no bench/, no logs/, no meta/)
            empty_rd = tmp_path / "empty_run"
            empty_rd.mkdir()
            bundle, md_text, csv_rows = self._run_summarize([empty_rd], tmp_path)
            self.assertEqual(len(bundle["health"]), 1)
            self.assertEqual(bundle["stages"], [])
            self.assertEqual(csv_rows, [])
            self.assertIn("GLM-5.3 W8A8 910C", md_text)

            # 2. 0-count Prometheus histogram buckets must return None cleanly
            self.assertIsNone(summ._prom_histogram_quantile({}, 0.95))
            self.assertIsNone(summ._prom_histogram_quantile({"0.1": 0.0, "1.0": 0.0, "+Inf": 0.0}, 0.95))
            zero_prom = (
                'sglang:per_stage_req_latency_seconds_bucket{stage="prefill_transfer_kv_cache",le="0.1"} 0\n'
                'sglang:per_stage_req_latency_seconds_bucket{stage="prefill_transfer_kv_cache",le="+Inf"} 0\n'
            )
            buckets = summ._extract_prom_stage_buckets(zero_prom, "prefill_transfer_kv_cache")
            self.assertIsNone(summ._prom_histogram_quantile(buckets, 0.95))

            # 3. 6P2D vs 8P8D load_topology
            rd_6p2d = tmp_path / "run_6p2d"
            (rd_6p2d / "meta").mkdir(parents=True)
            (rd_6p2d / "meta" / "config.json").write_text(json.dumps({
                "topology": "6P2D",
                "prefill_nodes": [f"p{i}" for i in range(6)],
                "decode_nodes": ["d0", "d1"],
            }), encoding="utf-8")
            t6 = summ.load_topology(rd_6p2d)
            self.assertEqual((t6["topo"], t6["p_nodes"], t6["d_nodes"], t6["total_dies"], t6["decode_dies"]), ("6P2D", 6, 2, 128, 32))

            rd_8p8d = tmp_path / "run_8p8d"
            (rd_8p8d / "meta").mkdir(parents=True)
            (rd_8p8d / "meta" / "config.json").write_text(json.dumps({
                "topology": "8P + 2xEP64",
                "prefill_nodes": [f"p{i}" for i in range(8)],
                "decode_nodes": [f"d{i}" for i in range(8)],
            }), encoding="utf-8")
            t8 = summ.load_topology(rd_8p8d)
            self.assertEqual((t8["topo"], t8["p_nodes"], t8["d_nodes"], t8["total_dies"], t8["decode_dies"]), ("8P8D", 8, 8, 256, 128))

    def test_16k1k_4k4k_agentx_mtp_and_error_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rd = tmp_path / "run_16n_fullstack"
            (rd / "meta").mkdir(parents=True)
            (rd / "bench" / "engine_metrics").mkdir(parents=True)
            (rd / "decode0" / "logs").mkdir(parents=True)

            (rd / "meta" / "config.json").write_text(json.dumps({
                "job_id": "14670",
                "group": "H6_16n_fullstack_mtp3",
                "topology": "8P + 2xEP64",
                "prefill_nodes": [f"npu{i:02d}" for i in range(7, 15)],
                "decode_nodes": [f"npu{i:02d}" for i in range(15, 23)],
                "decode_ep": 64,
                "decode_dp": 4,
                "dpa": 1,
            }), encoding="utf-8")

            (rd / "decode0" / "logs" / "decode-node0.log").write_text(
                "Decode batch, #running-req: 24, #token: 8192, #retracted-req: 0, npu graph: True, gen throughput (token/s): 950.0, accept len: 3.90, accept rate: 0.967\n"
                "Decode batch, #running-req: 32, #token: 12288, #retracted-req: 3, npu graph: True, gen throughput (token/s): 993.1, accept len: 3.94, accept rate: 0.975\n"
                "ERROR KVTransferError: transient peer timeout 1\n"
                "ERROR KVTransferError: transient peer timeout 2\n",
                encoding="utf-8",
            )

            self._write_stage(rd / "bench", "anchor_L1_16k1k_c64", "anchor_L1_16k1k", 64, 16384, 1024, 100.0, [
                {"request_id": "l1-0", "ok": True, "output_tokens_actual": 1024, "output_tokens_expected": 1024, "ttft_s": 7.0, "tpot_s": 0.048},
                {"request_id": "l1-1", "ok": True, "output_tokens_actual": 1024, "output_tokens_expected": 1024, "ttft_s": 39.0, "tpot_s": 0.050},
            ])
            self._write_stage(rd / "bench", "anchor_A5_4k4k_c48", "anchor_A5_4k4k", 48, 4096, 4096, 100.0, [
                {"request_id": "a5-0", "ok": True, "output_tokens_actual": 4096, "output_tokens_expected": 4096, "ttft_s": 6.0, "tpot_s": 0.025, "spec_accept_length": 3.90, "spec_accept_rate": 0.970},
                {"request_id": "a5-1", "ok": True, "output_tokens_actual": 4096, "output_tokens_expected": 4096, "ttft_s": 11.0, "tpot_s": 0.026, "meta_info": {"spec_accept_length": 3.94, "spec_accept_rate": 0.980}},
            ])

            agx_dir = rd / "bench" / "agentx_replay"
            agx_dir.mkdir(parents=True, exist_ok=True)
            agx_rows = [
                {"request_id": "ax-0", "ok": True, "output_tokens_actual": 512, "ttft_s": 1.2, "tpot_s": 0.034, "spec_accept_length": 3.10, "spec_accept_rate": 0.70},
                {"request_id": "ax-1", "ok": True, "output_tokens_actual": 488, "ttft_s": 9.5, "tpot_s": 0.036, "spec_accept_length": 3.14, "spec_accept_rate": 0.72},
                {"request_id": "ax-2", "ok": False, "output_tokens_actual": 0, "error": "timeout"},
            ]
            (agx_dir / "responses.jsonl").write_text("\n".join(json.dumps(r) for r in agx_rows) + "\n", encoding="utf-8")
            (agx_dir / "summary.json").write_text(json.dumps({
                "stage": "agentx_replay",
                "concurrency": None,
                "input_tokens": None,
                "output_tokens": None,
                "stats": {"total_requests": 3, "success_count": 2, "wall_seconds": 10.0, "output_tok_per_s": 100.0},
            }, indent=2), encoding="utf-8")

            bundle, _, _ = self._run_summarize([rd], tmp_path)
            h = bundle["health"][0]
            self.assertEqual(h["topo"], "8P8D")
            self.assertEqual(h["max_retracted_reqs"], 3)
            self.assertEqual(h["kv_transfer_errors"], 2)
            self.assertAlmostEqual(h["decode_log_avg_accept_length"], 3.92, places=2)
            self.assertAlmostEqual(h["decode_log_avg_accept_rate"], 0.971, places=3)

            by_stage = {s["stage"]: s for s in bundle["stages"]}
            s16k = by_stage["anchor_L1_16k1k_c64"]
            s4k4k = by_stage["anchor_A5_4k4k_c48"]
            sagx = by_stage["agentx_replay"]

            self.assertEqual((s16k["input_tokens"], s16k["output_tokens"], s16k["sla_rule"]), (16384, 1024, "8s/50ms"))
            self.assertAlmostEqual(s16k["sla_goodput_primary"], 0.01, places=3)

            self.assertEqual((s4k4k["input_tokens"], s4k4k["output_tokens"], s4k4k["sla_rule"]), (4096, 4096, "8s/50ms"))
            self.assertAlmostEqual(s4k4k["avg_accept_length"], 3.92, places=2)
            self.assertAlmostEqual(s4k4k["avg_accept_rate"], 0.975, places=3)
            self.assertEqual(s4k4k["strict_ok"], 2)

            self.assertEqual((sagx["strict_ok"], sagx["total_requests"], sagx["sla_rule"]), (2, 3, "8s/50ms"))
            self.assertAlmostEqual(sagx["out_tps"], 100.0, places=2)
            self.assertAlmostEqual(sagx["sla_goodput_primary"], 0.1, places=3)
            self.assertAlmostEqual(sagx["avg_accept_length"], 3.12, places=2)


class TestSbatchAndGatePortInvariants(unittest.TestCase):
    def _eval_hccl_expr(self, source_path: Path, env_vars: dict) -> int:
        tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
        hccl_value_node = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                for k, v in zip(node.keys, node.values):
                    if isinstance(k, ast.Constant) and k.value == "HCCL_IF_BASE_PORT":
                        hccl_value_node = v
                        break
        self.assertIsNotNone(hccl_value_node, f"HCCL_IF_BASE_PORT not found in {source_path.name}")
        expr = ast.Expression(body=hccl_value_node)
        code = compile(expr, str(source_path), "eval")
        ns = dict(env_vars)
        return int(eval(code, {"__builtins__": {"str": str, "int": int}}, ns))

    def test_sbatch_exclude_and_dynamic_ports(self):
        slurm_dir = REPO_ROOT / "scripts" / "slurm"
        port_var_re = re.compile(
            r"^\s*(?:export\s+)?(SERVICE_PORT|BOOT_PORT|ROUTER_PORT|P2_ROUTER_PORT|P2_PROMETHEUS_PORT)="
            r"\$\(\((\d+)\s*\+\s*PORT_OFF\)\)",
            re.MULTILINE,
        )
        store_re = re.compile(r"tcp://\$\{?P1_IP\}?:\$\(\((\d+)\s*\+\s*PORT_OFF\)\)")
        dist_re = re.compile(r"DIST_INIT_ADDR=.*\$\(\((\d+)(?:\s*\+\s*[^)]*)?\s*\+\s*PORT_OFF\)\)")
        static_bad_ports = ("24964", "28964", "31966", "31967", "32967", "36464", "37464")

        for fname in REQUIRED_SBATCH_FILES:
            fpath = slurm_dir / fname
            self.assertTrue(fpath.exists(), f"Missing required sbatch script: {fpath}")
            txt = fpath.read_text(encoding="utf-8")

            self.assertIsNotNone(
                re.search(r"(?m)^#SBATCH\s+--exclude=.*npu02", txt),
                f"{fname} must declare #SBATCH --exclude=npu02",
            )
            self.assertIsNotNone(
                re.search(r"PORT_OFF=\$\(\(\s*(?:\$\{?)?SLURM_JOB_ID\}?\s*%\s*1000\s*\)\)", txt),
                f"{fname} must compute dynamic PORT_OFF=$((SLURM_JOB_ID % 1000))",
            )
            for bad in static_bad_ports:
                self.assertNotIn(
                    bad,
                    txt,
                    f"{fname} still contains static hardcoded port {bad}",
                )

            bases = []
            for m in port_var_re.finditer(txt):
                bases.append((m.group(1), int(m.group(2))))
            for m in store_re.finditer(txt):
                bases.append(("STORE_URL", int(m.group(1))))
            for m in dist_re.finditer(txt):
                bases.append(("DIST_INIT_ADDR", int(m.group(1))))

            self.assertGreaterEqual(len(bases), 3, f"{fname} parsed too few dynamic port bases: {bases}")
            for name, base in bases:
                self.assertGreaterEqual(base, 24000, f"{fname} {name} base {base} < 24000")
                self.assertLess(base + 999, 42000, f"{fname} {name} max {base + 999} overlaps HCCL >=42000")

            # No intra-script base overlap within 1000-port stride (except single DIST_INIT_ADDR formula with group_rank)
            seen_ranges = []
            for name, base in bases:
                if name == "DIST_INIT_ADDR":
                    continue
                lo, hi = base, base + 999
                for prev_name, plo, phi in seen_ranges:
                    overlap = not (hi < plo or lo > phi)
                    self.assertFalse(
                        overlap,
                        f"{fname} port ranges overlap: {name}[{lo}..{hi}] vs {prev_name}[{plo}..{phi}]",
                    )
                seen_ranges.append((name, lo, hi))

    def test_gate_hccl_port_rebase_no_collision_up_to_8p_4xep32(self):
        for job_id in ("0", "14294", "14500", "14999"):
            prefill_ports = []
            for prefill_rank in range(10):  # prefill_rank=0..9
                port = self._eval_hccl_expr(
                    PREFILL_GATE_PATH,
                    {"job": job_id, "prefill_rank": prefill_rank},
                )
                self.assertGreaterEqual(port, 42000, f"Prefill HCCL port {port} < 42000")
                self.assertLess(port, 65535, f"Prefill HCCL port {port} >= 65535")
                prefill_ports.append(port)
            self.assertEqual(len(set(prefill_ports)), 10, f"Prefill HCCL port collision for job={job_id}: {prefill_ports}")

            decode_ports = []
            for group_rank in range(4):  # 4xEP32: group_rank=0..3
                for rank in range(4):
                    port = self._eval_hccl_expr(
                        DECODE_GATE_PATH,
                        {"job": job_id, "group_rank": group_rank, "rank": rank},
                    )
                    self.assertGreaterEqual(port, 42000, f"Decode HCCL port {port} < 42000")
                    self.assertLess(port, 65535, f"Decode HCCL port {port} >= 65535")
                    decode_ports.append(port)
            self.assertEqual(len(set(decode_ports)), 16, f"Decode HCCL port collision for job={job_id}: {decode_ports}")

    def test_20_consecutive_jobs_zero_port_overlap_10p_4dgroups(self):
        all_ports = []
        for job_id in range(14300, 14320):
            port_off = job_id % 1000
            for base in (24000, 28000, 31000, 32000, 33000, 36000, 37000, 38000, 39000, 40000):
                p = base + port_off
                self.assertGreaterEqual(p, 24000)
                self.assertLessEqual(p, 65534)
                all_ports.append(p)
            for prefill_rank in range(12):  # P_COUNT=12 (12P4D)
                p = self._eval_hccl_expr(PREFILL_GATE_PATH, {"job": str(job_id), "prefill_rank": prefill_rank})
                self.assertGreaterEqual(p, 24000)
                self.assertLessEqual(p, 65534)
                all_ports.append(p)
            for group_rank in range(4):  # D_GROUP_COUNT=4 (4xEP32 / 3xEP64)
                for rank in range(4):
                    p = self._eval_hccl_expr(DECODE_GATE_PATH, {"job": str(job_id), "group_rank": group_rank, "rank": rank})
                    self.assertGreaterEqual(p, 24000)
                    self.assertLessEqual(p, 65534)
                    all_ports.append(p)
            for group_rank in range(4, 6):  # Up to 6xEP32 (group_rank=4..5, rank=0..1)
                for rank in range(2):
                    p = self._eval_hccl_expr(DECODE_GATE_PATH, {"job": str(job_id), "group_rank": group_rank, "rank": rank})
                    self.assertGreaterEqual(p, 42000)
                    self.assertLessEqual(p, 65534)
                    all_ports.append(p)
        self.assertEqual(len(all_ports), len(set(all_ports)), "Port overlap detected across jobs 14300..14319")

    def test_launch_16n_pd_ulimit_nofile(self):
        sbatch_path = REPO_ROOT / "scripts" / "slurm" / "launch_16n_pd.sbatch"
        txt = sbatch_path.read_text(encoding="utf-8")
        self.assertIsNotNone(
            re.search(r"(?m)^\s*ulimit\s+-n\s+65536\b", txt),
            "launch_16n_pd.sbatch must set ulimit -n 65536",
        )

    def test_bench_prefill_dp2_vs_tp16_1n_invariants(self):
        sbatch_path = REPO_ROOT / "scripts" / "slurm" / "bench_prefill_dp2_vs_tp16_1n.sbatch"
        self.assertTrue(sbatch_path.exists(), f"Missing {sbatch_path}")
        txt = sbatch_path.read_text(encoding="utf-8")
        self.assertIsNotNone(
            re.search(r"(?m)^#SBATCH\s+--exclude=.*npu02", txt),
            "bench_prefill_dp2_vs_tp16_1n.sbatch must declare #SBATCH --exclude=npu02",
        )
        self.assertIsNotNone(
            re.search(r"(?m)^\s*ulimit\s+-n\s+65536\b", txt),
            "bench_prefill_dp2_vs_tp16_1n.sbatch must set ulimit -n 65536",
        )
        self.assertIn(
            "ENROOT_DATA_PATH=",
            txt,
            "bench_prefill_dp2_vs_tp16_1n.sbatch must set ENROOT_DATA_PATH",
        )
        self.assertIsNotNone(
            re.search(r"(?m)^\s*PORT=\$\(\(25000\s*\+\s*SLURM_JOB_ID\s*%\s*1000\)\)", txt),
            "bench_prefill_dp2_vs_tp16_1n.sbatch must set dynamic PORT=$((25000 + SLURM_JOB_ID % 1000))",
        )


class TestFullstackCharts(unittest.TestCase):
    def test_plot_16n_fullstack_charts_generates_fig7_to_fig10_and_copies_docs(self):
        script_path = REPO_ROOT / "scripts" / "analysis" / "plot_16n_fullstack_charts.py"
        self.assertTrue(script_path.exists(), f"Missing {script_path}")
        expected_files = [
            "fig7_16n_peak_and_pd_ratio.png",
            "fig8_prefill_dp2_vs_tp16_1n.png",
            "fig9_16n_agentx_progression_and_mtp3.png",
            "fig10_daytime_eplb_hicache_ablation.png",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "out_figs"
            docs_dir = tmp_path / "docs_figs"
            obs_dir = tmp_path / "obs_figs"
            cmd = [
                sys.executable,
                str(script_path),
                "--fullstack-json", str(REPO_ROOT / "results" / "stage3_256die_fullstack.json"),
                "--overnight-json", str(REPO_ROOT / "results" / "stage1_scaling_baseline.json"),
                "--daytime-json", str(REPO_ROOT / "results" / "stage2_eplb_hicache_mtp.json"),
                "--prefill-ab-json", str(REPO_ROOT / "results" / "prefill_parallelism_ab.json"),
                "--out-dir", str(out_dir),
                "--docs-dir", str(docs_dir),
                "--obsidian-dir", str(obs_dir),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"plot_16n_fullstack_charts.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
            self.assertEqual(res.stderr.strip(), "", f"Unexpected matplotlib/stderr warnings: {res.stderr}")
            for fname in expected_files:
                for d in (out_dir, docs_dir, obs_dir):
                    fp = d / fname
                    self.assertTrue(fp.exists(), f"Missing generated chart: {fp}")
                    self.assertGreater(fp.stat().st_size, 10000, f"Chart file suspiciously small: {fp}")


class TestP04Enhancements(unittest.TestCase):
    def setUp(self):
        self.mod = load_suite_module()

    def test_all_sbatch_use_scripts_bench_path_and_nonpd_8n_contracts(self):
        sbatch_dir = REPO_ROOT / "scripts" / "slurm"
        sbatch_files = sorted(sbatch_dir.glob("*.sbatch"))
        self.assertGreaterEqual(len(sbatch_files), 9)
        for sf in sbatch_files:
            txt = sf.read_text(encoding="utf-8")
            self.assertNotIn(
                "$ROOT/scripts/run_2p2d_suite.py",
                txt,
                f"Stale suite path in {sf.name}",
            )
            if "run_2p2d_suite.py" in txt:
                self.assertIn("$ROOT/scripts/bench/run_2p2d_suite.py", txt, f"Missing bench path in {sf.name}")
        nonpd8 = (sbatch_dir / "launch_nonpd_8n_2x_ep64.sbatch").read_text(encoding="utf-8")
        self.assertIn("#SBATCH --exclude=npu02", nonpd8)
        self.assertIn("ulimit -n 65536", nonpd8)
        self.assertIn("LAUNCH_NONPD_ROUTER=1", nonpd8)
        self.assertIn("33024", nonpd8)

    def test_streaming_server_error_surfaces_instead_of_empty_output(self):
        class ErrHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                err = {"error": {"message": "Requested token count exceeds the model's maximum context length of 32768 tokens."}}
                self.wfile.write(f"data: {json.dumps(err)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        srv = _ThreadedHTTPServer(("127.0.0.1", 0), ErrHandler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            with self.assertRaises(RuntimeError) as ctx:
                self.mod.send_streaming_generate(url, "hello", 16, "err-req-1")
            self.assertIn("server_error", str(ctx.exception))
            self.assertIn("maximum context length", str(ctx.exception))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_realistic_corpus_and_rate_sweep_mode(self):
        p0 = self.mod.make_prompt(256, 0, stage_name="A5_4k4k", corpus_mode="realistic")
        p1 = self.mod.make_prompt(256, 1, stage_name="A5_4k4k", corpus_mode="realistic")
        assert_non_repetitive(self, p0, "realistic-0")
        self.assertNotEqual(p0, p1)

        state = MockSGLangState()
        server, url = start_mock_server(state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp) / "bench"
                summary = self.mod.run_rate_sweep_point(
                    url,
                    "A3_2k1k",
                    128,
                    8,
                    qps=20.0,
                    num_reqs=6,
                    out_dir=out_dir,
                    arrival_pattern="poisson",
                    arrival_seed=7,
                    corpus_mode="realistic",
                )
                self.assertEqual(summary["mode"], "rate_sweep")
                self.assertEqual(summary["target_qps"], 20.0)
                self.assertEqual(summary["stats"]["success_count"], 6)
                self.assertIn("goodput_2s_50ms_req_per_s", summary["stats"])
                self.assertIn("goodput_8s_50ms_req_per_s", summary["stats"])
                self.assertTrue((out_dir / "rate_A3_2k1k_qps20" / "summary.json").exists())
        finally:
            server.shutdown()
            server.server_close()

    def test_synthetic_agentx_generator_and_summarizer_unified_sla(self):
        gen_path = REPO_ROOT / "scripts" / "bench" / "generate_synthetic_agentx.py"
        self.assertTrue(gen_path.exists())
        state = MockSGLangState()
        server, url = start_mock_server(state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_p = Path(tmp)
                wl = tmp_p / "synth.jsonl"
                res = subprocess.run(
                    [sys.executable, str(gen_path), "--out", str(wl), "--plays", "2", "--turns-per-play", "3", "--max-context", "1024"],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                lines = [json.loads(l) for l in wl.read_text(encoding="utf-8").splitlines() if l.strip()]
                self.assertEqual(len(lines), 7)  # 1 header + 6 records
                for rec in lines[1:]:
                    self.assertLessEqual(rec["input_length"] + rec["output_length"], 1024)

                run_dir = tmp_p / "20261224T1000_test_run_job99999"
                (run_dir / "meta").mkdir(parents=True)
                (run_dir / "meta" / "config.json").write_text(
                    json.dumps({"group": "test_grp", "topology": "4P + 1xEP64", "job_id": "99999", "decode_tp": 64, "prefill_nodes": ["n0", "n1", "n2", "n3"], "decode_nodes": ["n4", "n5", "n6", "n7"]}),
                    encoding="utf-8",
                )
                out_dir = run_dir / "bench"
                self.mod.run_rate_sweep_point(url, "A1_8k1k", 128, 8, qps=30.0, num_reqs=4, out_dir=out_dir, arrival_pattern="constant")
                self.mod.run_agentx_replay(url, wl, {"p1": url, "p2": url, "decode": url}, out_dir, max_workers=4, max_duration_s=60.0)

                md_out = tmp_p / "report.md"
                json_out = tmp_p / "report.json"
                sres = subprocess.run(
                    [sys.executable, str(SUMMARIZE_PATH), "--runs", str(run_dir), "--out-md", str(md_out), "--out-json", str(json_out)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(sres.returncode, 0, sres.stderr)
                bundle = json.loads(json_out.read_text(encoding="utf-8"))
                self.assertGreaterEqual(len(bundle["stages"]), 2)
                for st in bundle["stages"]:
                    self.assertIn("sla_goodput_2s_50ms", st)
                    self.assertIn("sla_goodput_8s_50ms", st)
                    self.assertIn("sla_pass_rate_2s_50ms", st)
                    if st.get("mode") == "rate_sweep":
                        self.assertIn("steady_goodput_8s_50ms", st)
                        self.assertIn("effective_arrival_qps", st)
        finally:
            server.shutdown()
            server.server_close()


class TestInfraAuditRemediations(unittest.TestCase):
    def setUp(self):
        self.mod = load_suite_module()

    def test_sglang_patches_valid_unified_diff_and_prepare_script(self):
        patch_dir = REPO_ROOT / "patches" / "sglang"
        patch_files = sorted(patch_dir.glob("*.patch"))
        self.assertEqual(len(patch_files), 3)
        hdr_re = re.compile(r"^@@ -(\d+),(\d+) \+(\d+),(\d+) @@")
        for pf in patch_files:
            lines = pf.read_text(encoding="utf-8").splitlines()
            i = 0
            delta = 0
            hunks = 0
            while i < len(lines):
                m = hdr_re.match(lines[i])
                if m:
                    hunks += 1
                    old_start, old_cnt, new_start, new_cnt = map(int, m.groups())
                    j = i + 1
                    actual_old = 0
                    actual_new = 0
                    while j < len(lines) and not lines[j].startswith("@@") and not lines[j].startswith("--- "):
                        if lines[j].startswith("-"):
                            actual_old += 1
                        elif lines[j].startswith("+"):
                            actual_new += 1
                        elif lines[j].startswith(" "):
                            actual_old += 1
                            actual_new += 1
                        j += 1
                    self.assertEqual(actual_old, old_cnt, f"{pf.name} hunk L{i+1} old_cnt mismatch")
                    self.assertEqual(actual_new, new_cnt, f"{pf.name} hunk L{i+1} new_cnt mismatch")
                    self.assertEqual(new_start, old_start + delta, f"{pf.name} hunk L{i+1} new_start offset mismatch")
                    delta += actual_new - actual_old
                    i = j
                else:
                    i += 1
            self.assertGreater(hunks, 0, f"{pf.name} contains no unified diff hunks")

        prep = REPO_ROOT / "scripts" / "prepare_patches.sh"
        self.assertTrue(prep.exists(), "Missing scripts/prepare_patches.sh")
        prep_txt = prep.read_text(encoding="utf-8")
        for needle in ("0001-fix-npu-eplb-zerocopy-chunk1.patch", "0002-npu-eplb-tp-prewarm.patch", "0003-npu-hicache-mla-tp-dedup-broadcast.patch"):
            self.assertIn(needle, prep_txt)
        self.assertTrue((REPO_ROOT / "scripts" / "gate" / "python_override" / "README.md").exists())

    def test_gate_fail_fast_guards_and_16n_dist_bases(self):
        pf_txt = PREFILL_GATE_PATH.read_text(encoding="utf-8")
        dc_txt = DECODE_GATE_PATH.read_text(encoding="utf-8")
        self.assertIn("FileNotFoundError", pf_txt)
        self.assertIn("ALLOW_UNPATCHED_HICACHE", pf_txt)
        self.assertIn("ALLOW_NO_STORE_OVERRIDE", pf_txt)
        self.assertIn("FileNotFoundError", dc_txt)
        self.assertIn("ALLOW_UNPATCHED_EPLB", dc_txt)

        sbatch16 = (REPO_ROOT / "scripts" / "slurm" / "launch_16n_pd.sbatch").read_text(encoding="utf-8")
        self.assertIn("DIST_PORT_BASES=(25000 26000 27000 29000 22000 23000)", sbatch16)
        self.assertIn("exceeds DIST_PORT_BASES capacity", sbatch16)

        p3_sbatch = (REPO_ROOT / "scripts" / "slurm" / "bench_p3_ep64_profiler.sbatch").read_text(encoding="utf-8")
        self.assertIn('STORE_URL="tcp://${P1_IP}:$((30000 + PORT_OFF))"', p3_sbatch)

        hreg_sbatch = (REPO_ROOT / "scripts" / "slurm" / "bench_hicache_regression_1n.sbatch").read_text(encoding="utf-8")
        self.assertIn("ALLOW_UNPATCHED_HICACHE", hreg_sbatch)

    def test_realistic_prompt_calibrated_ratio_and_tokenizer_trimming(self):
        self.assertAlmostEqual(self.mod.DEFAULT_REALISTIC_TOKENS_PER_WORD, 1.53, places=2)
        self.assertGreaterEqual(len(self.mod.REALISTIC_PASSAGES), 16)

        # Verify calibrated ratio (~1.53) produces ~15% fewer words than legacy 1.3
        p_cal = self.mod.build_realistic_prompt(1024, 0, stage_name="test")
        p_old = self.mod.build_realistic_prompt(1024, 0, stage_name="test", tokens_per_word=1.3)
        self.assertLess(len(p_cal.split()), len(p_old.split()))

        # Verify exact tokenizer trimming when tokenizer object is supplied
        class _WhitespaceTokenizer:
            def encode(self, text):
                return text.split()

            def decode(self, ids):
                return " ".join(ids)

        p_exact = self.mod.build_realistic_prompt(300, 1, stage_name="exact", tokenizer=_WhitespaceTokenizer())
        self.assertEqual(len(p_exact.split()), 300)

    def test_rate_sweep_steady_goodput_and_drain_fields(self):
        state = MockSGLangState()
        server, url = start_mock_server(state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp) / "bench"
                summary = self.mod.run_rate_sweep_point(
                    url,
                    "A1_8k1k",
                    128,
                    8,
                    qps=25.0,
                    num_reqs=6,
                    out_dir=out_dir,
                    arrival_pattern="constant",
                    corpus_mode="realistic",
                )
                self.assertIn("dispatch_window_s", summary)
                self.assertIn("effective_arrival_qps", summary)
                self.assertIn("steady_goodput_8s_50ms_req_per_s", summary)
                self.assertIn("drain_dominated", summary)
                self.assertGreater(summary["effective_arrival_qps"], 0.0)
                self.assertAlmostEqual(
                    summary["steady_goodput_8s_50ms_req_per_s"],
                    summary["effective_arrival_qps"] * summary["stats"]["sla_pass_rate_8s_50ms"],
                    places=3,
                )
        finally:
            server.shutdown()
            server.server_close()

    def test_p3_profiler_analyzer_75_moe_vs_78_total_layers_and_comm_dedup(self):
        analyzer_path = REPO_ROOT / "scripts" / "analysis" / "analyze_ep64_profiler.py"
        spec = importlib.util.spec_from_file_location("analyze_ep64_profiler_under_test", analyzer_path)
        amod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(amod)

        with tempfile.TemporaryDirectory() as tmp:
            die_dir = Path(tmp) / "die0" / "mindstudio_profiler_output"
            die_dir.mkdir(parents=True)
            # 4 full decode steps: 300 MoE calls (4*75), 312 Attention calls (4*78)
            (die_dir / "op_statistic_0.csv").write_text(
                "Device_id,OP Type,Count,Total Time(us)\n"
                "0,MoeLowLatencyDispatchV2,300,20000\n"
                "0,MoeLowLatencyCombineV2,300,16000\n"
                "0,SparseFlashAttention,312,40000\n"
                "0,GroupedMatmul,600,40000\n"
                "0,hcom_allGather_,312,12000\n",
                encoding="utf-8",
            )
            # Duplicate hcom_allGather_ in communication_statistic must NOT double-count,
            # while a unique op (hcom_broadcast_) must be included.
            (die_dir / "communication_statistic_0.csv").write_text(
                "OP Type,Count,Total Time(us)\n"
                "hcom_allGather_,312,12000\n"
                "hcom_broadcast_,4,4000\n",
                encoding="utf-8",
            )
            res = amod.summarize_window(Path(tmp), "test_ep64", moe_layers=75, total_layers=78, wall_tpot_ms=30.0)
            self.assertEqual(res["dies"], 1)
            self.assertEqual(res["est_steps_median"], 4.0)
            self.assertEqual(res["est_steps_source"], "deepep_75_moe_layers")
            # Total us = 20000 + 16000 + 40000 + 40000 + 12000 + 4000 = 132000 us / 4 steps = 33.0 ms/step
            self.assertAlmostEqual(res["step_kernel_sum_mean_ms"], 33.0, places=3)
            self.assertAlmostEqual(res["categories"]["TP/DP Collective (HCCL)"]["mean_ms"], 4.0, places=3)
            self.assertAlmostEqual(res["kernel_sum_over_wall_ratio"], 1.1, places=3)

            # Fallback test: when DeepEP ops are absent, divide SparseFlashAttention (312) by 78 => 4.0 steps
            die_dir2 = Path(tmp) / "fallback" / "mindstudio_profiler_output"
            die_dir2.mkdir(parents=True)
            (die_dir2 / "op_statistic_0.csv").write_text(
                "Device_id,OP Type,Count,Total Time(us)\n"
                "0,SparseFlashAttention,312,40000\n",
                encoding="utf-8",
            )
            res_fb = amod.summarize_window(Path(tmp) / "fallback", "test_fb", moe_layers=75, total_layers=78)
            self.assertEqual(res_fb["est_steps_median"], 4.0)
            self.assertEqual(res_fb["est_steps_source"], "attention_78_total_layers")
            self.assertAlmostEqual(res_fb["step_kernel_sum_mean_ms"], 10.0, places=3)

    def test_strict_ok_all_truncated_zero_sla_no_fallback(self):
        """Regression for P0-1: 0/1 Strict OK (1 truncated) must yield 0% SLA and None latencies, never fallback to http_ok."""
        # 1) Direct check on run_2p2d_suite.summarize_rows
        trunc_rows = [
            {
                "request_id": "t-0",
                "ok": True,
                "prompt_tokens_actual": 8192,
                "output_tokens_expected": 1024,
                "output_tokens_actual": 32,
                "ttft_s": 1.0,
                "tpot_s": 0.030,
                "e2e_s": 2.0,
            }
        ]
        st_live = self.mod.summarize_rows(trunc_rows, 10.0, target_requests=1)
        self.assertEqual(st_live["success_count"], 1)
        self.assertEqual(st_live["strict_ok_count"], 0)
        self.assertEqual(st_live["truncated_count"], 1)
        self.assertEqual(st_live["output_tok_per_s"], 0.0)
        self.assertEqual(st_live["req_per_s"], 0.0)
        self.assertEqual(st_live["sla_pass_rate_2s_50ms"], 0.0)
        self.assertEqual(st_live["sla_pass_rate_8s_50ms"], 0.0)
        self.assertEqual(st_live["goodput_8s_50ms_req_per_s"], 0.0)
        self.assertIsNone(st_live["ttft_p50_s"])
        self.assertIsNone(st_live["tpot_p50_ms"])

        # 2) Post-hoc check on summarize_runs.py with stale http-ok summary.json + truncated raw rows
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rd = tmp_path / "run_trunc"
            (rd / "meta").mkdir(parents=True)
            (rd / "meta" / "config.json").write_text(
                json.dumps({"job_id": "30001", "group": "trunc_test", "topology": "4P + 1xEP64", "prefill_nodes": ["p1", "p2", "p3", "p4"], "decode_nodes": ["d0", "d1", "d2", "d3"]}),
                encoding="utf-8",
            )
            sdir = rd / "bench" / "rate_A1_8k1k_qps1"
            sdir.mkdir(parents=True)
            (sdir / "requests_raw.jsonl").write_text(json.dumps(trunc_rows[0]) + "\n", encoding="utf-8")
            (sdir / "summary.json").write_text(
                json.dumps({
                    "stage": "rate_A1_8k1k_qps1",
                    "mode": "rate_sweep",
                    "target_qps": 1.0,
                    "effective_arrival_qps": 1.0,
                    "steady_goodput_8s_50ms_req_per_s": 1.0,  # stale un-audited value
                    "num_requests": 1,
                    "stats": {
                        "total_requests": 1,
                        "success_count": 1,
                        "wall_seconds": 10.0,
                        "output_tok_per_s": 3.2,
                        "ttft_p50_s": 1.0,
                        "tpot_p50_ms": 30.0,
                        "sla_pass_rate_8s_50ms": 1.0,
                    },
                }),
                encoding="utf-8",
            )
            out_md = tmp_path / "out.md"
            out_json = tmp_path / "out.json"
            res = subprocess.run(
                [sys.executable, str(SUMMARIZE_PATH), "--runs", str(rd), "--out-md", str(out_md), "--out-json", str(out_json)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            st = json.loads(out_json.read_text(encoding="utf-8"))["stages"][0]
            self.assertEqual(st["http_ok"], 1)
            self.assertEqual(st["strict_ok"], 0)
            self.assertEqual(st["strict_ok_source"], "raw_rows")
            self.assertEqual(st["truncated"], 1)
            self.assertEqual(st["out_tps"], 0.0)
            self.assertEqual(st["req_per_s"], 0.0)
            self.assertEqual(st["sla_pass_rate_2s_50ms"], 0.0)
            self.assertEqual(st["sla_pass_rate_8s_50ms"], 0.0)
            self.assertEqual(st["sla_goodput_primary"], 0.0)
            self.assertEqual(st["sla_goodput_8s_50ms"], 0.0)
            self.assertEqual(st["steady_goodput_8s_50ms"], 0.0)
            self.assertIsNone(st["ttft_p50_s"])
            self.assertIsNone(st["tpot_p50_ms"])

    def test_missing_raw_rows_unverified_strict_ok_and_censored_agentx(self):
        """Regression for P0-1 & P0-2: missing raw logs must not fabricate strict_ok=http_ok; censored AgentX uses target_requests."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rd = tmp_path / "run_audit"
            (rd / "meta").mkdir(parents=True)
            (rd / "meta" / "config.json").write_text(
                json.dumps({"job_id": "30002", "group": "audit_test", "topology": "4P + 1xEP64", "prefill_nodes": ["p1", "p2", "p3", "p4"], "decode_nodes": ["d0", "d1", "d2", "d3"]}),
                encoding="utf-8",
            )
            # Case A: legacy summary without raw rows -> strict_ok must be None (unverified)
            s_missing = rd / "bench" / "anchor_A1_8k1k_c64"
            s_missing.mkdir(parents=True)
            (s_missing / "summary.json").write_text(
                json.dumps({
                    "stage": "anchor_A1_8k1k",
                    "num_requests": 64,
                    "stats": {
                        "total_requests": 64,
                        "success_count": 64,
                        "wall_seconds": 100.0,
                        "output_tok_per_s": 650.0,
                        "req_per_s": 0.64,
                    },
                }),
                encoding="utf-8",
            )
            # Case B: censored AgentX with 1 empty output + 1 valid output out of target_requests=10
            s_agx = rd / "bench" / "agentx_replay"
            s_agx.mkdir(parents=True)
            agx_rows = [
                {"request_id": "a0", "ok": True, "output_tokens_actual": 0, "ttft_s": 1.0, "tpot_s": 0.030},
                {"request_id": "a1", "ok": True, "output_tokens_actual": 200, "output_tokens_expected": 200, "ttft_s": 1.5, "tpot_s": 0.035},
            ]
            (s_agx / "responses.jsonl").write_text("\n".join(json.dumps(r) for r in agx_rows) + "\n", encoding="utf-8")
            (s_agx / "summary.json").write_text(
                json.dumps({
                    "stage": "agentx_replay",
                    "target_requests": 10,
                    "hard_timed_out": True,
                    "stats": {"total_requests": 2, "success_count": 2, "wall_seconds": 1020.0},
                }),
                encoding="utf-8",
            )

            out_md = tmp_path / "out.md"
            out_json = tmp_path / "out.json"
            res = subprocess.run(
                [sys.executable, str(SUMMARIZE_PATH), "--runs", str(rd), "--out-md", str(out_md), "--out-json", str(out_json)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            stages = {s["stage"]: s for s in json.loads(out_json.read_text(encoding="utf-8"))["stages"]}
            md_text = out_md.read_text(encoding="utf-8")

            s_a1 = stages["anchor_A1_8k1k_c64"]
            self.assertIsNone(s_a1["strict_ok"])
            self.assertIsNone(s_a1["truncated"])
            self.assertEqual(s_a1["http_ok"], 64)
            self.assertEqual(s_a1["strict_ok_source"], "unverified_missing_raw")
            self.assertIn("unverified (http=64/64)", md_text)

            s_ax = stages["agentx_replay"]
            self.assertTrue(s_ax["censored"])
            self.assertEqual(s_ax["total_requests"], 10)
            self.assertEqual(s_ax["completed_requests"], 2)
            self.assertEqual(s_ax["http_ok"], 2)
            self.assertEqual(s_ax["strict_ok"], 1)
            self.assertEqual(s_ax["empty_output"], 1)
            self.assertAlmostEqual(s_ax["sla_pass_rate_8s_50ms"], 0.1, places=4)
            self.assertIn("(**CENSORED**)", md_text)

    def test_eplb_prewarm_ring_offset_chunking_is_symmetric_and_complete(self):
        """Regression for 0002 patch (#15445 deadlock): every P2P prewarm chunk must have matched send/recv pairs."""
        patch_txt = (REPO_ROOT / "patches" / "sglang" / "0002-npu-eplb-tp-prewarm.patch").read_text(encoding="utf-8")
        self.assertIn("ranks[(me + d) % world_size]", patch_txt)
        self.assertIn("ranks[(me - d) % world_size]", patch_txt)
        self.assertNotIn("peers[c0 : c0 + peer_chunk_size]", patch_txt)

        # Simulate the exact chunk schedule across EP4 / EP16 / EP32 / EP64 / EP128 (including non-zero rank offsets)
        peer_chunk_size = 32
        for world_size, offset in ((4, 0), (16, 0), (32, 0), (64, 0), (64, 64), (128, 0)):
            ranks = [offset + i for i in range(world_size)]
            all_pairs = set()
            for d0 in range(1, world_size, peer_chunk_size):
                chunk_sends = set()
                chunk_recvs = set()
                for me, r in enumerate(ranks):
                    for d in range(d0, min(world_size, d0 + peer_chunk_size)):
                        dst = ranks[(me + d) % world_size]
                        src = ranks[(me - d) % world_size]
                        self.assertNotEqual(r, dst)
                        self.assertNotEqual(r, src)
                        chunk_sends.add((r, dst))
                        chunk_recvs.add((src, r))
                self.assertEqual(chunk_sends, chunk_recvs, f"Asymmetric P2P chunk deadlock for world_size={world_size} d0={d0}")
                self.assertTrue(all_pairs.isdisjoint(chunk_sends), "Duplicate P2P pair across chunks")
                all_pairs |= chunk_sends
            self.assertEqual(len(all_pairs), world_size * (world_size - 1))


if __name__ == "__main__":
    unittest.main()
