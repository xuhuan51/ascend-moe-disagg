"""Launch one GLM P/D role in its assigned Slurm device cgroup."""
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import tempfile

env = os.environ.copy()
job, step = env["SLURM_JOB_ID"], env["SLURM_STEP_ID"]
required = {f"uid_{os.getuid()}", f"job_{job}", f"step_{step}"}
controllers = {}
for line in Path("/proc/self/cgroup").read_text().splitlines():
    _, names, path = line.split(":", 2)
    controllers.update({name: set(path.split("/")) for name in names.split(",")})
if not all(required <= controllers.get(name, set()) for name in ("devices", "memory", "cpuset")):
    raise RuntimeError("Expected the caller-owned Slurm allocation")

devices = [Path(f"/dev/davinci{i}") for i in range(16)]
for path in devices:
    with path.open("rb", buffering=0):
        pass
devices += [Path(x) for x in ("/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc")]
private = Path(env.get("ENROOT_BASE", "/opt/enroot"))
tools = Path(env.get("ENROOT_TOOLS", "/opt/enroot/tools"))
container = (private / "container").read_text().strip()
node = env["SLURMD_NODENAME"]
ip = socket.gethostbyname(node)
rank = int(env["SLURM_PROCID"])
group_rank = int(env.get("DECODE_GROUP_RANK", "0"))
role = env.get("PD_ROLE", "decode").strip() or "decode"
routes = json.loads(subprocess.check_output(["ip", "-j", "-4", "address", "show"], text=True))
iface = next(item["ifname"] for item in routes if any(a.get("local") == ip for a in item["addr_info"]))
netns = os.readlink("/proc/self/ns/net")
job_dir = Path(env["RUN_DIR"])
node_dir = job_dir / "runtime" / node
node_dir.mkdir(parents=True, exist_ok=False)
args = [str(tools / "usr/bin/enroot"), "start", "--root", "--pid"]
env.update(
    PATH=f"{tools}/usr/bin:{env['PATH']}", ENROOT_DATA_PATH=str(private / "data"),
    ENROOT_CACHE_PATH=str(node_dir), ENROOT_CONFIG_PATH=str(node_dir),
    ENROOT_LIBRARY_PATH=str(tools / "usr/lib/enroot"), ENROOT_SYSCONF_PATH=str(tools / "etc/enroot"),
    ENROOT_LOGIN_SHELL="no", ENROOT_UNSHARE_NET="no", ENROOT_RESTRICT_DEV="yes",
    ENROOT_MAX_PROCESSORS="8",
)


def mount(source, target, mode):
    source = Path(source)
    kind = "dir" if source.is_dir() else "file"
    args.extend(("--mount", f"{source}:{target}:none:bind,{mode},x-create={kind}"))


mount(env["MODEL"], "/mnt", "ro")
mount(env["WORK"], "/tmp/pd-study", "rw")
eplb_patch = Path(env["WORK"]) / "patches/sglang/expert_location_updater.py"
eplb_mgr_patch = Path(env["WORK"]) / "patches/sglang/eplb_manager.py"
if env.get("DECODE_ENABLE_EPLB", "0") == "1":
    missing_eplb = [p for p in (eplb_patch, eplb_mgr_patch) if not p.exists()]
    if missing_eplb and env.get("ALLOW_UNPATCHED_EPLB", "0") != "1":
        raise FileNotFoundError(
            "DECODE_ENABLE_EPLB=1 requires materialized Ascend EPLB patches "
            f"({', '.join(str(p) for p in missing_eplb)}). Run scripts/prepare_patches.sh "
            "first (or set ALLOW_UNPATCHED_EPLB=1 only if the container already includes PR #60808)."
        )
    if eplb_patch.exists():
        mount(
            eplb_patch,
            "/sgl-workspace/sglang/python/sglang/srt/eplb/expert_location_updater.py",
            "ro",
        )
    if eplb_mgr_patch.exists():
        mount(
            eplb_mgr_patch,
            "/sgl-workspace/sglang/python/sglang/srt/eplb/eplb_manager.py",
            "ro",
        )
for path in devices:
    mount(path, path, "rw")
for path in map(Path, ("/usr/local/Ascend/driver", "/usr/local/Ascend/firmware", "/usr/local/dcmi",
                       "/usr/local/bin/npu-smi", "/etc/ascend_install.info",
                       "/etc/ascend_driver.conf", "/etc/hdcBasic.cfg")):
    if path.exists():
        mount(path, path, "ro")
for name, dst in (("ascend", "/root/ascend"), ("memfabric", "/var/log/memfabric_hybrid")):
    src = node_dir / name
    src.mkdir()
    mount(src, dst, "rw")
cache = env.get("NPU_COMPILE_CACHE", "/tmp/glm53-npu-cache")
cache_tag = env.get("NPU_COMPILE_CACHE_TAG", "").strip()
if cache_tag:
    cache = f"{cache}-{cache_tag}"
Path(cache).mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(prefix=f"ep32-enroot-{job}-") as runtime:
    for name in ("ascend", "triton"):
        (Path(cache) / name).mkdir(exist_ok=True)
    mount(cache, "/tmp/ep32-cache", "rw")
    fields = {
        "HOME": "/tmp/ep32-cache", "XDG_CACHE_HOME": "/tmp/ep32-cache",
        "TRITON_CACHE_DIR": "/tmp/ep32-cache/triton",
        "ASCEND_CACHE_PATH": "/tmp/ep32-cache/ascend",
        "HOST_NETNS": netns,
        "GLOO_SOCKET_IFNAME": iface, "HCCL_SOCKET_IFNAME": iface, "HCCL_IF_IP": ip, "SGLANG_HOST_IP": ip,
        "HCCL_BUFFSIZE": "1536",
        "DEEPEP_HCCL_BUFFSIZE": "1024", "HCCL_OP_EXPANSION_MODE": "AIV",
        "HCCL_IF_BASE_PORT": str(42000 + (int(job) % 20) * 1000 + 560 + (group_rank * 4 + rank) * 20),
        "HCCL_CONNECT_TIMEOUT": "1800", "HCCL_EXEC_TIMEOUT": "1800",
        "ASCEND_RT_VISIBLE_DEVICES": ",".join(str(i) for i in range(16)),
        "TE_PARALLEL_COMPILER": "8", "MAX_COMPILE_CORE_NUMBER": "8", "CANN_KNOWLEDGE_BANK_PROCESS_NUM": "4",
        "ASCEND_MF_TRANSFER_PROTOCOL": env.get("ASCEND_MF_TRANSFER_PROTOCOL", "sdma"), "STREAMS_PER_DEVICE": "32",
        "ASCEND_USE_FIA": "1", "SGLANG_NPU_USE_MULTI_STREAM": "1",
        "ASCEND_GLOBAL_LOG_LEVEL": "3", "HCCL_WHITELIST_DISABLE": "1",
        "SGLANG_SET_CPU_AFFINITY": "0", "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "TRANSFORMERS_OFFLINE": "1", "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1",
        "ASCEND_MF_STORE_URL": env.get("STORE_URL", ""), "ASCEND_MF_LOG_LEVEL": "2",
        "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": env.get("PD_BOOTSTRAP_TIMEOUT", "600"),
        "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": env.get("PD_WAITING_TIMEOUT", "1800"),
        "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "0",
        "PD_ROLE": role, "PD_EP_SIZE": env["PD_EP_SIZE"], "ROLE_IP": ip, "PF_IP": env.get("PF_IP", ip), "DC_IP": env.get("DC_IP", ip),
        "NODE_RANK": env["SLURM_NODEID"], "NNODES": env["NNODES"],
        "TP_SIZE": env["TP_SIZE"], "DP_SIZE": env["DP_SIZE"],
        "DPA": env["DPA"], "DIST_INIT_ADDR": env["DIST_INIT_ADDR"],
        "PD_CONTEXT_LENGTH": env.get("PD_CONTEXT_LENGTH", "4096"),
        "PD_BOOTSTRAP_TIMEOUT": env.get("PD_BOOTSTRAP_TIMEOUT", "600"),
        "PD_WAITING_TIMEOUT": env.get("PD_WAITING_TIMEOUT", "1800"),
        "PD_MAX_TOTAL_TOKENS": env.get("PD_MAX_TOTAL_TOKENS", "8192"),
        "PD_MAX_RUNNING_REQUESTS": env.get("PD_MAX_RUNNING_REQUESTS", "4"),
        "DECODE_ENABLE_GRAPH": env.get("DECODE_ENABLE_GRAPH", "0"),
        "DECODE_GRAPH_MAX_BS": env.get("DECODE_GRAPH_MAX_BS", "16"),
        "DECODE_GRAPH_BS_LIST": env.get("DECODE_GRAPH_BS_LIST", "16"),
        "DECODE_MEM_FRACTION": env.get("DECODE_MEM_FRACTION", "0.90"),
        "DECODE_EXPERT_RECORDER_MODE": env.get("DECODE_EXPERT_RECORDER_MODE", ""),
        "DECODE_EXPERT_RECORDER_BUFFER_SIZE": env.get("DECODE_EXPERT_RECORDER_BUFFER_SIZE", ""),
        "DECODE_EXPERT_BALANCEDNESS_MODE": env.get("DECODE_EXPERT_BALANCEDNESS_MODE", "off"),
        "DECODE_ENABLE_EPLB": env.get("DECODE_ENABLE_EPLB", "0"),
        "DECODE_EP_REDUNDANT_EXPERTS": env.get("DECODE_EP_REDUNDANT_EXPERTS", ""),
        "DECODE_EPLB_REBALANCE_ITERS": env.get("DECODE_EPLB_REBALANCE_ITERS", ""),
        "DECODE_EPLB_ALGORITHM": env.get("DECODE_EPLB_ALGORITHM", ""),
        "DECODE_INIT_EXPERT_LOCATION": env.get("DECODE_INIT_EXPERT_LOCATION", ""),
        "SGLANG_EXPERT_LOCATION_UPDATER_CANARY": env.get("SGLANG_EXPERT_LOCATION_UPDATER_CANARY", "0"),
        "SGLANG_EXPERT_LOCATION_UPDATER_LOG_METRICS": env.get("SGLANG_EXPERT_LOCATION_UPDATER_LOG_METRICS", "0"),
        "ENABLE_RADIX_CACHE": env.get("ENABLE_RADIX_CACHE", "0"),
        "PD_CHUNKED_PREFILL_SIZE": env.get("PD_CHUNKED_PREFILL_SIZE", "4096"),
        "SPEC_ALGO": env.get("SPEC_ALGO", ""),
        "SPEC_NUM_STEPS": env.get("SPEC_NUM_STEPS", ""),
        "SPEC_EAGLE_TOPK": env.get("SPEC_EAGLE_TOPK", ""),
        "SPEC_NUM_DRAFT_TOKENS": env.get("SPEC_NUM_DRAFT_TOKENS", ""),
        "SGLANG_TORCH_PROFILER_DIR": f"/tmp/pd-study/{os.path.relpath(job_dir, env['WORK'])}/profiler",
        "SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR": f"/tmp/pd-study/{os.path.relpath(job_dir, env['WORK'])}/ep_records",
        "SERVICE_PORT": env["SERVICE_PORT"], "BOOT_PORT": env.get("BOOT_PORT", "28964"),
        "ROUTER_PORT": env.get("ROUTER_PORT", "31966"), "RUN_BASENAME": os.path.relpath(job_dir, env["WORK"]),
        "LAUNCH_NONPD_ROUTER": env.get("LAUNCH_NONPD_ROUTER", "0"),
        "NONPD_WORKER_URLS": env.get("NONPD_WORKER_URLS", ""),
        "NONPD_ROUTER_POLICY": env.get("NONPD_ROUTER_POLICY", "round_robin"),
        "NONPD_PROMETHEUS_PORT": env.get("NONPD_PROMETHEUS_PORT", "32966"),
        "P2_ROUTER_DISABLE_CB": env.get("P2_ROUTER_DISABLE_CB", "0"),
    }
    for key, value in fields.items():
        args.extend(("--env", f"{key}={value}"))
    command = ["python3", "/tmp/pd-study/scripts/gate/decode_group_role.py"]
    shell = '''set -eo pipefail
export PATH=/usr/local/python3.11.15/bin:$PATH
actual=$(readlink /proc/self/ns/net)
echo "EP_NETNS host=$HOST_NETNS container=$actual GLOO=$GLOO_SOCKET_IFNAME"
[[ "$actual" == "$HOST_NETNS" ]]
[[ -d "$ASCEND_CACHE_PATH" && -w "$ASCEND_CACHE_PATH" && -d "$TRITON_CACHE_DIR" && -w "$TRITON_CACHE_DIR" ]]
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || source /usr/local/Ascend/cann/set_env.sh
'''
    args.extend((container, "/bin/bash", "-c", shell + "exec " + shlex.join(command)))
    env["ENROOT_RUNTIME_PATH"] = runtime
    (node_dir / "launch.json").write_text(json.dumps({"command": args, "model": env["MODEL"], "devices": [str(p) for p in devices]}, indent=2))
    with (job_dir / "logs" / f"{role}-node{rank}-runtime.log").open("w") as log:
        subprocess.run(args, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
