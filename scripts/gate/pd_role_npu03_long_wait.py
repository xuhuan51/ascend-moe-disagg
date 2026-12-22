"""Run a SGLang P/D worker and validate the shared router from the prefill role."""
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

env = os.environ
role = env["PD_ROLE"]
run = Path("/tmp/pd-study") / env["RUN_BASENAME"]
logs = run / "logs"
port, bootstrap, router_port = (env[k] for k in ("SERVICE_PORT", "BOOT_PORT", "ROUTER_PORT"))
prefill = f"http://{env['PF_IP']}:{port}"
decode = f"http://{env['DC_IP']}:{port}"
api = f"http://{env['PF_IP']}:{router_port}"
opener = build_opener(ProxyHandler({}))
children = []


def write_json(name, value):
    final = run / name
    temp = final.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(final)


def http(url, value=None, timeout=5):
    body = None if value is None else json.dumps(value).encode()
    req = Request(url, data=body, headers={"Content-Type": "application/json"})
    with opener.open(req, timeout=timeout) as response:
        return response.read().decode()


def start(name, command):
    with (logs / name).open("w") as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    children.append(child)
    return child


def wait_for(check, label, deadline):
    end = time.monotonic() + deadline
    while time.monotonic() < end:
        if (run / "failed").exists():
            raise RuntimeError("a P/D peer failed")
        for child in children:
            if child.poll() is not None:
                raise RuntimeError(f"child {child.pid} exited with {child.returncode} while waiting for {label}")
        try:
            if check():
                return
        except (OSError, URLError, ValueError):
            pass
        time.sleep(2)
    raise TimeoutError(label)


def transfer_metrics():
    out = {}
    stages = {"prefill": "prefill_transfer_kv_cache", "decode": "decode_transferred"}
    for name, endpoint in (("prefill", prefill), ("decode", decode)):
        raw = http(endpoint + "/metrics", timeout=10)
        stage = stages[name]
        out[name] = {}
        for suffix in ("count", "sum"):
            metric = f"sglang:per_stage_req_latency_seconds_{suffix}"
            out[name][suffix] = sum(
                float(line.split()[-1])
                for line in raw.splitlines()
                if line.startswith(metric)
                and f'stage="{stage}"' in line
            )
        out[name]["stage"] = stage
        out[name]["unit"] = "requests_across_scheduler_rank_series" if name == "prefill" else "decode_stage_metric_count_across_scheduler_rank_series"
    return out


def registered():
    workers = json.loads(http(api + "/workers"))["workers"]
    return {item["worker_type"] for item in workers if item["is_healthy"]} == {"prefill", "decode"}


server = [
    sys.executable, "-m", "sglang.launch_server",
    "--model-path", "/mnt", "--served-model-name", "glm53-pd-smoke",
    "--host", env["ROLE_IP"], "--port", port,
    "--device", "npu", "--attention-backend", "ascend", "--quantization", "modelslim",
    "--trust-remote-code", "--dtype", "bfloat16", "--tp-size", "16", "--ep-size", env["PD_EP_SIZE"],
    "--context-length", os.environ.get("PD_CONTEXT_LENGTH", "4096"), "--chunked-prefill-size", os.environ.get("PD_CHUNKED_PREFILL_SIZE", "4096"),
    "--max-running-requests", os.environ.get("PD_MAX_RUNNING_REQUESTS", "4"), "--max-total-tokens", os.environ.get("PD_MAX_TOTAL_TOKENS", "8192"), "--mem-fraction-static", os.environ.get("PREFILL_MEM_FRACTION", "0.90"),
    "--disable-shared-experts-fusion", "--disable-radix-cache", "--disable-cuda-graph",
    "--moe-a2a-backend", "deepep", "--deepep-mode", ("normal" if role == "prefill" else "low_latency"),
    "--skip-server-warmup", "--watchdog-timeout", "2400", "--enable-metrics",
    "--disaggregation-mode", role, "--disaggregation-transfer-backend", "ascend",
]
if role == "prefill":
    server += ["--disaggregation-bootstrap-port", bootstrap]

try:
    write_json(f"{role}-command.json", server)
    print(f"GLM_PD_START role={role} address={env['ROLE_IP']}:{port}", flush=True)
    start(f"{role}.log", server)
    endpoint = prefill if role == "prefill" else decode
    wait_for(lambda: json.loads(http(endpoint + "/model_info"))["served_model_name"] == "glm53-pd-smoke",
             f"{role} model_info", 7200)
    (run / f"{role}-ready").touch()
    print(f"GLM_PD_READY role={role}", flush=True)
    if role == "decode":
        wait_for(lambda: (run / "pass.json").exists(), "client acceptance", 650)
    else:
        wait_for(lambda: (run / "decode-ready").exists(), "decode readiness", 7200)
        router = [
            sys.executable, "-m", "sglang_router.launch_router", "--pd-disaggregation",
            "--host", env["PF_IP"], "--port", router_port, "--model-path", "/mnt",
            "--policy", "round_robin", "--prometheus-port", str(int(router_port) + 1000),
            "--prefill", prefill, bootstrap, "--decode", decode,
        ]
        start("router.log", router)
        wait_for(registered, "both PD workers in router", 7200)
        write_json("workers.json", json.loads(http(api + "/workers")))
        (run / "router-ready").touch()
        if env.get("PD_SKIP_GATE_SMOKE") != "1":
            before = transfer_metrics()
            prompts = [
                "The capital of France is",
                "Complete the sequence: one, two, three,",
                "Read this repeated text: " + " A cat sits on the mat." * 64 + " What is sitting on the mat?",
            ]
            with (run / "requests.jsonl").open("w") as log:
                for number, prompt in enumerate(prompts):
                    result = json.loads(http(api + "/generate", {
                        "text": prompt,
                        "sampling_params": {"temperature": 0, "max_new_tokens": 16},
                        "stream": False,
                    }, timeout=240))
                    meta = result["meta_info"]
                    if meta["completion_tokens"] <= 0 or not result.get("text", "").strip():
                        raise RuntimeError(f"empty response: {result}")
                    log.write(json.dumps({"request": number, "http": 200, **result}, ensure_ascii=False) + "\n")
                    log.flush()
                    print(f"GLM_PD_GENERATION request={number} prompt={meta['prompt_tokens']} output={meta['completion_tokens']}", flush=True)
            after = transfer_metrics()
            write_json("kv-metrics.json", {"before": before, "after": after})
            if sum(after[k]["count"] - before[k]["count"] for k in before) < len(prompts):
                raise RuntimeError("completed requests lack matching KV transfer samples")
            write_json("pass.json", {
                "model": "GLM-5.3-W8A8",
                "topology": {
                    "prefill": {
                        "nodes": 1,
                        "tp_size": 16,
                        "dp_size": 1,
                        "moe_dp_size": 1,
                        "ep_size": int(env["PD_EP_SIZE"]),
                    },
                    "decode": {
                        "nodes": int(env.get("PD_DECODE_NODES", "1")),
                        "tp_size": int(env.get("PD_DECODE_TP", "16")),
                        "dp_size": int(env.get("PD_DECODE_DP", "1")),
                        "moe_dp_size": int(env.get("PD_DECODE_MOE_DP", "1")),
                        "ep_size": int(env.get("PD_DECODE_EP", env["PD_EP_SIZE"])),
                        "dpa": env.get("PD_DPA", "0") == "1",
                    },
                },
                "requests": len(prompts),
                "transfer": "ascend/sdma",
                "metrics": after,
            })
            print(f"GLM_PD_PASS requests={len(prompts)}", flush=True)
        if env.get("PD_KEEP_ALIVE") == "1":
            print("GLM_PD_KEEP_ALIVE waiting for stop marker", flush=True)
            while not (run / "stop").exists():
                for child in children:
                    if child.poll() is not None:
                        raise RuntimeError(f"child {child.pid} exited while keeping P alive")
                time.sleep(2)
except BaseException as exc:
    write_json(f"{role}-failure.json", {"error": repr(exc)})
    (run / "failed").touch()
    raise
finally:
    for child in reversed(children):
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
