"""Generalized multi-Prefill worker role (+ optional shared multi-Prefill Router)."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

run = Path("/tmp/pd-study") / os.environ["RUN_BASENAME"]
logs = run / "logs"
role_ip = os.environ["ROLE_IP"]
service_port = os.environ["SERVICE_PORT"]
boot_port = os.environ["BOOT_PORT"]
prefill_rank = int(os.environ.get("PREFILL_RANK", "0"))
skip_store = os.environ.get("PD_SKIP_ASCEND_STORE_CREATE", "0") == "1"
launch_router = os.environ.get("LAUNCH_ROUTER", "0") == "1"
self_url = f"http://{role_ip}:{service_port}"
decode_url = f"http://{os.environ['DC_IP']}:{service_port}"
opener = build_opener(ProxyHandler({}))
children = []


def write_json(name, value):
    final = run / name
    temp = final.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(final)


def http_get(url, timeout=5):
    req = Request(url)
    with opener.open(req, timeout=timeout) as resp:
        return resp.read().decode()


def start(name, command, env_override=None):
    with (logs / name).open("w") as log:
        child = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env_override,
        )
    children.append(child)
    return child


def wait_for(check, label, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if (run / "failed").exists():
            raise RuntimeError(f"peer failed while waiting for {label}")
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


server = [
    sys.executable, "-m", "sglang.launch_server",
    "--model-path", "/mnt",
    "--served-model-name", "glm53-pd-smoke",
    "--host", role_ip,
    "--port", service_port,
    "--device", "npu",
    "--attention-backend", "ascend",
    "--quantization", "modelslim",
    "--trust-remote-code",
    "--dtype", "bfloat16",
    "--tp-size", "16",
    "--ep-size", os.environ.get("PD_EP_SIZE", "16"),
    "--context-length", os.environ.get("PD_CONTEXT_LENGTH", "32768"),
    "--chunked-prefill-size", os.environ.get("PD_CHUNKED_PREFILL_SIZE", "4096"),
    "--max-running-requests", os.environ.get("PD_MAX_RUNNING_REQUESTS", "16"),
    "--max-total-tokens", os.environ.get("PD_MAX_TOTAL_TOKENS", "40960"),
    "--mem-fraction-static", os.environ.get("PREFILL_MEM_FRACTION", "0.90"),
    "--disable-shared-experts-fusion",
    "--disable-cuda-graph",
    "--moe-a2a-backend", "deepep",
    "--deepep-mode", "normal",
    "--skip-server-warmup",
    "--watchdog-timeout", "2400",
    "--enable-metrics",
    "--disaggregation-mode", "prefill",
    "--disaggregation-transfer-backend", "ascend",
    "--disaggregation-bootstrap-port", boot_port,
]
if os.environ.get("PREFILL_ENABLE_RADIX_CACHE", "0") != "1":
    server.append("--disable-radix-cache")
if os.environ.get("PREFILL_ENABLE_HICACHE", "0") == "1":
    server.append("--enable-hierarchical-cache")
    if os.environ.get("PREFILL_HICACHE_RATIO", "").strip():
        server.extend(["--hicache-ratio", os.environ["PREFILL_HICACHE_RATIO"].strip()])
    if os.environ.get("PREFILL_HICACHE_IO_BACKEND", "").strip():
        server.extend(["--hicache-io-backend", os.environ["PREFILL_HICACHE_IO_BACKEND"].strip()])
    if os.environ.get("PREFILL_HICACHE_WRITE_POLICY", "").strip():
        server.extend(["--hicache-write-policy", os.environ["PREFILL_HICACHE_WRITE_POLICY"].strip()])

spec_algo = os.environ.get("SPEC_ALGO", "").strip()
if spec_algo:
    server.extend(["--speculative-algorithm", spec_algo])
    if os.environ.get("SPEC_NUM_STEPS", "").strip():
        server.extend(["--speculative-num-steps", os.environ["SPEC_NUM_STEPS"].strip()])
    if os.environ.get("SPEC_EAGLE_TOPK", "").strip():
        server.extend(["--speculative-eagle-topk", os.environ["SPEC_EAGLE_TOPK"].strip()])
    if os.environ.get("SPEC_NUM_DRAFT_TOKENS", "").strip():
        server.extend(["--speculative-num-draft-tokens", os.environ["SPEC_NUM_DRAFT_TOKENS"].strip()])

write_json(f"prefill{prefill_rank + 1}-command.json", {
    "command": server,
    "prefill_rank": prefill_rank,
    "role_ip": role_ip,
    "skip_store": skip_store,
    "launch_router": launch_router,
    "store_url": os.environ["ASCEND_MF_STORE_URL"],
})

try:
    server_env = os.environ.copy()
    if skip_store:
        server_env["PYTHONPATH"] = "/tmp/pd-study/python_override:" + server_env.get("PYTHONPATH", "")
        server_env["PD_SKIP_ASCEND_STORE_CREATE"] = "1"
    start(f"prefill{prefill_rank + 1}.log", server, server_env)
    wait_for(
        lambda: json.loads(http_get(self_url + "/model_info")).get("served_model_name") == "glm53-pd-smoke",
        f"P{prefill_rank + 1} model_info",
        7200,
    )
    (run / f"prefill{prefill_rank + 1}-ready").touch()
    print(f"GLM_P{prefill_rank + 1}_READY node={os.uname().nodename} endpoint={self_url}", flush=True)

    if launch_router:
        prefill_ips = [x.strip() for x in os.environ["PREFILL_IPS"].split(",") if x.strip()]
        prefill_urls = [f"http://{ip}:{service_port}" for ip in prefill_ips]
        raw_decode_ips = os.environ.get("DECODE_IPS", "").strip()
        decode_ips = [x.strip() for x in raw_decode_ips.split(",") if x.strip()] if raw_decode_ips else [os.environ["DC_IP"]]
        decode_urls = [f"http://{ip}:{service_port}" for ip in decode_ips]
        router_port = os.environ["P2_ROUTER_PORT"]
        router_url = f"http://{role_ip}:{router_port}"
        router_cmd = [
            sys.executable, "-m", "sglang_router.launch_router",
            "--pd-disaggregation",
            "--host", role_ip,
            "--port", router_port,
            "--model-path", "/mnt",
            "--prometheus-port", os.environ["P2_PROMETHEUS_PORT"],
        ]
        p_pol = os.environ.get("P2_ROUTER_PREFILL_POLICY", "").strip()
        d_pol = os.environ.get("P2_ROUTER_DECODE_POLICY", "").strip()
        if p_pol or d_pol:
            if p_pol:
                router_cmd.extend(["--prefill-policy", p_pol])
            if d_pol:
                router_cmd.extend(["--decode-policy", d_pol])
        else:
            router_cmd.extend(["--policy", os.environ.get("P2_ROUTER_POLICY", "round_robin")])
        if os.environ.get("P2_ROUTER_CACHE_THRESHOLD", "").strip():
            router_cmd.extend(["--cache-threshold", os.environ["P2_ROUTER_CACHE_THRESHOLD"].strip()])
        if os.environ.get("P2_ROUTER_BALANCE_ABS_THRESHOLD", "").strip():
            router_cmd.extend(["--balance-abs-threshold", os.environ["P2_ROUTER_BALANCE_ABS_THRESHOLD"].strip()])
        if os.environ.get("P2_ROUTER_BALANCE_REL_THRESHOLD", "").strip():
            router_cmd.extend(["--balance-rel-threshold", os.environ["P2_ROUTER_BALANCE_REL_THRESHOLD"].strip()])
        if os.environ.get("P2_ROUTER_DISABLE_CB", "0") == "1":
            router_cmd.append("--disable-circuit-breaker")
        for purl in prefill_urls:
            router_cmd.extend(["--prefill", purl, boot_port])
        for durl in decode_urls:
            router_cmd.extend(["--decode", durl])
        start("router-multi-prefill.log", router_cmd)

        expected_p = len(prefill_urls)
        expected_p_set = set(prefill_urls)
        expected_d = len(decode_urls)
        expected_d_set = set(decode_urls)

        def workers_ready():
            workers = json.loads(http_get(router_url + "/workers"))["workers"]
            healthy = [w for w in workers if w.get("is_healthy")]
            ps = [w for w in healthy if w.get("worker_type") == "prefill"]
            ds = [w for w in healthy if w.get("worker_type") == "decode"]
            return (
                len(ps) == expected_p
                and len(ds) == expected_d
                and {w["url"] for w in ps} == expected_p_set
                and {w["url"] for w in ds} == expected_d_set
            )

        wait_for(workers_ready, f"{expected_p} Prefill workers and {expected_d} Decode workers", 10800)
        write_json("router-workers.json", json.loads(http_get(router_url + "/workers")))
        (run / "router-ready").touch()
        print(f"GLM_MULTI_ROUTER_READY prefill={expected_p} decode={expected_d} url={router_url}", flush=True)

    if os.environ.get("PD_KEEP_ALIVE") == "1":
        while not (run / "stop").exists():
            for child in children:
                if child.poll() is not None:
                    raise RuntimeError(f"child {child.pid} exited with {child.returncode} while keeping alive")
            time.sleep(2)
except BaseException as exc:
    write_json(f"prefill{prefill_rank + 1}-failure.json", {"error": repr(exc)})
    (run / "failed").touch()
    raise
finally:
    for child in reversed(children):
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
