#!/bin/bash
#SBATCH --partition=npu
#SBATCH --job-name=hicache-reg-1n
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=npu:8
#SBATCH --exclude=npu02
#SBATCH --time=02:00:00
#SBATCH --mem=500G
#SBATCH --output=runs/launch_driver/hicache-reg-1n-%j.log

set -uo pipefail
ulimit -n 65536 2>/dev/null || true

ROOT="${WORKDIR:-/workspace/ascend-moe-disagg}"
TOOLS="${ENROOT_TOOLS:-/opt/enroot/tools}"
ENROOT_BIN="${TOOLS}/usr/bin/enroot"
TS=$(date +%Y%m%dT%H%M)
RUN="$ROOT/runs/${TS}_hicache_mtp_regression_1n_job${SLURM_JOB_ID}"
mkdir -p "$RUN"
PORT=$((25000 + SLURM_JOB_ID % 1000))
MPORT_BASE=$((29000 + (SLURM_JOB_ID % 500) * 4))
IP=$(getent ahostsv4 "$(hostname -s)" | awk 'NR==1 {print $1}')

build_mounts() {
  local RUNTIME="$1" ASC_CACHE="$2" TRI_CACHE="$3" ROOT_ASCEND="$4" MEMFAB_LOG="$5"
  mkdir -p "$RUNTIME" "$ASC_CACHE" "$TRI_CACHE" "$ROOT_ASCEND" "$MEMFAB_LOG"
  MOUNTS=(
    --mount "${MODEL_PATH:-/models/GLM-5.3-w8a8}:/mnt:none:bind,ro,x-create=dir"
    --mount "${ROOT}:/tmp/pd-study:none:bind,rw,x-create=dir"
    --mount "${ASC_CACHE}:/tmp/ascend_cache:none:bind,rw,x-create=dir"
    --mount "${TRI_CACHE}:/tmp/triton_cache:none:bind,rw,x-create=dir"
    --mount "${ROOT_ASCEND}:/root/ascend:none:bind,rw,x-create=dir"
    --mount "${MEMFAB_LOG}:/var/log/memfabric_hybrid:none:bind,rw,x-create=dir"
  )
  if [[ -f "${ROOT}/patches/sglang/mla.py" ]]; then
    MOUNTS+=(--mount "${ROOT}/patches/sglang/mla.py:/sgl-workspace/sglang/python/sglang/srt/mem_cache/pool_host/mla.py:none:bind,ro,x-create=file")
  elif [[ "${ALLOW_UNPATCHED_HICACHE:-0}" != "1" ]]; then
    echo "ERROR: Missing patched ${ROOT}/patches/sglang/mla.py. Run scripts/prepare_patches.sh first (or set ALLOW_UNPATCHED_HICACHE=1)." >&2
    exit 1
  fi
  for d in /dev/davinci* /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
    [[ -e "$d" ]] && MOUNTS+=(--mount "${d}:${d}:none:bind,rw,x-create=file")
  done
  for p in /usr/local/Ascend/driver /usr/local/Ascend/firmware /usr/local/dcmi /usr/local/bin/npu-smi /etc/ascend_install.info /etc/ascend_driver.conf /etc/hdcBasic.cfg; do
    if [[ -d "$p" ]]; then
      MOUNTS+=(--mount "${p}:${p}:none:bind,ro,x-create=dir")
    elif [[ -e "$p" ]]; then
      MOUNTS+=(--mount "${p}:${p}:none:bind,ro,x-create=file")
    fi
  done
}

# ==============================================================================
# PART A: Multi-TP (TP4 / TP8 / TP16) NPU Byte-Exact & Zero-Leak Matrix
# ==============================================================================
echo "============================================================"
echo "[$(date '+%F %T')] PART A: Multi-TP (TP4 / TP8 / TP16) HiCache + MTP Draft Regression"
for TP in 4 8 16; do
  ITERS=20
  [[ "$TP" -eq 16 ]] && ITERS=50
  VIS=$(seq -s, 0 $((TP - 1)))
  MPORT=$((MPORT_BASE + TP))
  RT="$RUN/rt_tp${TP}"
  build_mounts "$RT" "$RUN/asc_tp${TP}" "$RUN/tri_tp${TP}" "$RUN/ra_tp${TP}" "$RUN/mf_tp${TP}"
  echo "[$(date '+%F %T')] Running TP=${TP} (stress_iters=${ITERS}, visible=${VIS})..."
  PATH="${TOOLS}/usr/bin:${PATH}" \
  ENROOT_DATA_PATH="${ENROOT_DATA_PATH:-/opt/enroot/data}" \
  ENROOT_CACHE_PATH="$RT" ENROOT_CONFIG_PATH="$RT" \
  ENROOT_LIBRARY_PATH="${TOOLS}/usr/lib/enroot" ENROOT_SYSCONF_PATH="${TOOLS}/etc/enroot" \
  ENROOT_LOGIN_SHELL=no ENROOT_UNSHARE_NET=no ENROOT_RESTRICT_DEV=yes \
  ENROOT_MAX_PROCESSORS=8 ENROOT_RUNTIME_PATH="$RT" \
  "$ENROOT_BIN" start --root --pid "${MOUNTS[@]}" \
    --env "GLOO_SOCKET_IFNAME=bond0" --env "HCCL_SOCKET_IFNAME=bond0" \
    --env "HCCL_IF_IP=${IP}" --env "SGLANG_HOST_IP=${IP}" \
    --env "ASCEND_CACHE_PATH=/tmp/ascend_cache" --env "TRITON_CACHE_DIR=/tmp/triton_cache" \
    --env "HOME=/tmp/ascend_cache" --env "XDG_CACHE_HOME=/tmp/ascend_cache" \
    --env "ASCEND_RT_VISIBLE_DEVICES=${VIS}" \
    --env "HCCL_BUFFSIZE=1536" --env "HCCL_WHITELIST_DISABLE=1" \
    --env "SGLANG_ASCEND_HICACHE_MLA_TP_DEDUP=1" \
    --env "SGLANG_ASCEND_HICACHE_MLA_BCAST_CHUNK_PAGES=16" \
    --env "SGLANG_NPU_HICACHE_MLA_TP_DEDUP=1" \
    --env "SGLANG_NPU_HICACHE_MLA_BCAST_CHUNK_PAGES=16" \
    --env "PYTORCH_NPU_ALLOC_CONF=expandable_segments:True" \
    --env "PYTHONUNBUFFERED=1" \
    "${SGLANG_CONTAINER:-sglang-ascend}" /bin/bash -c "
      set -eo pipefail
      export PATH=/usr/local/python3.11.15/bin:\$PATH
      source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || source /usr/local/Ascend/cann/set_env.sh
      torchrun --nproc_per_node=${TP} --master_addr=127.0.0.1 --master_port=${MPORT} \
        /tmp/pd-study/scripts/bench/test_hicache_tp_dedup_regression.py \
        --layers 78 --pool-pages 160 --n-pages 128 --page-size 128 \
        --stress-iters ${ITERS} \
        --out-json /tmp/pd-study/runs/$(basename "$RUN")/tp${TP}_regression.json
    " > "$RUN/tp${TP}_regression.log" 2>&1
  RC=$?
  echo "[$(date '+%F %T')] TP=${TP} finished rc=${RC}"
  grep -E "HICACHE_REGRESSION_PASS|AssertionError|Traceback" "$RUN/tp${TP}_regression.log" | tail -n 5
  if [[ "$RC" -ne 0 ]]; then
    echo "ERROR: TP=${TP} regression failed!"
    tail -n 30 "$RUN/tp${TP}_regression.log"
    exit "$RC"
  fi
done

# ==============================================================================
# PART B: Full GLM-5.3 W8A8 (TP16) 3-Arm E2E Consistency + 32,766 MTP Boundary
# ==============================================================================
run_e2e_arm() {
  local ARM="$1"
  local CTX_LEN="$2"
  local MAX_TOKS="$3"
  local MEM_FRAC="$4"
  local DEDUP_ENV="$5"
  local EXTRA_FLAGS="$6"
  local RUN_BOUNDARY="$7"

  echo "============================================================"
  echo "[$(date '+%F %T')] PART B ARM=${ARM} (ctx=${CTX_LEN}, max_toks=${MAX_TOKS}, dedup=${DEDUP_ENV}, boundary=${RUN_BOUNDARY})"
  local LOG="$RUN/${ARM}.log"
  local OUT="$RUN/${ARM}_e2e.json"
  local RT="$RUN/rt_${ARM}"
  build_mounts "$RT" "$RUN/asc_${ARM}" "$RUN/tri_${ARM}" "$RUN/ra_${ARM}" "$RUN/mf_${ARM}"

  PATH="${TOOLS}/usr/bin:${PATH}" \
  ENROOT_DATA_PATH="${ENROOT_DATA_PATH:-/opt/enroot/data}" \
  ENROOT_CACHE_PATH="$RT" ENROOT_CONFIG_PATH="$RT" \
  ENROOT_LIBRARY_PATH="${TOOLS}/usr/lib/enroot" ENROOT_SYSCONF_PATH="${TOOLS}/etc/enroot" \
  ENROOT_LOGIN_SHELL=no ENROOT_UNSHARE_NET=no ENROOT_RESTRICT_DEV=yes \
  ENROOT_MAX_PROCESSORS=8 ENROOT_RUNTIME_PATH="$RT" \
  "$ENROOT_BIN" start --root --pid "${MOUNTS[@]}" \
    --env "GLOO_SOCKET_IFNAME=bond0" --env "HCCL_SOCKET_IFNAME=bond0" \
    --env "HCCL_IF_IP=${IP}" --env "SGLANG_HOST_IP=${IP}" \
    --env "ASCEND_CACHE_PATH=/tmp/ascend_cache" --env "TRITON_CACHE_DIR=/tmp/triton_cache" \
    --env "HOME=/tmp/ascend_cache" --env "XDG_CACHE_HOME=/tmp/ascend_cache" \
    --env "ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15" \
    --env "HCCL_BUFFSIZE=1536" --env "DEEPEP_HCCL_BUFFSIZE=1024" \
    --env "HCCL_OP_EXPANSION_MODE=AIV" --env "HCCL_WHITELIST_DISABLE=1" \
    --env "ASCEND_USE_FIA=1" --env "SGLANG_NPU_USE_MULTI_STREAM=1" \
    --env "SGLANG_ASCEND_HICACHE_MLA_TP_DEDUP=${DEDUP_ENV}" \
    --env "SGLANG_ASCEND_HICACHE_MLA_BCAST_CHUNK_PAGES=16" \
    --env "SGLANG_NPU_HICACHE_MLA_TP_DEDUP=${DEDUP_ENV}" \
    --env "SGLANG_NPU_HICACHE_MLA_BCAST_CHUNK_PAGES=16" \
    --env "PYTORCH_NPU_ALLOC_CONF=expandable_segments:True" \
    --env "TRANSFORMERS_OFFLINE=1" --env "HF_HUB_OFFLINE=1" --env "PYTHONUNBUFFERED=1" \
    "${SGLANG_CONTAINER:-sglang-ascend}" /bin/bash -c "
      set -eo pipefail
      ulimit -n 65536 2>/dev/null || true
      export PATH=/usr/local/python3.11.15/bin:\$PATH
      source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || source /usr/local/Ascend/cann/set_env.sh
      exec python3 -m sglang.launch_server \
        --model-path /mnt --served-model-name glm53-reg \
        --host ${IP} --port ${PORT} \
        --device npu --attention-backend ascend \
        --quantization modelslim --trust-remote-code --dtype bfloat16 \
        --tp-size 16 --ep-size 16 \
        --context-length ${CTX_LEN} --chunked-prefill-size 4096 \
        --max-running-requests 16 --max-total-tokens ${MAX_TOKS} \
        --mem-fraction-static ${MEM_FRAC} \
        --disable-shared-experts-fusion --disable-cuda-graph \
        --moe-a2a-backend deepep --deepep-mode normal \
        --skip-server-warmup --watchdog-timeout 1200 --enable-metrics \
        ${EXTRA_FLAGS}
    " > "$LOG" 2>&1 &
  local PID=$!

  local READY=0
  for i in $(seq 1 240); do
    if ! kill -0 "$PID" 2>/dev/null; then
      echo "[$(date '+%F %T')] ARM=${ARM} EXITED EARLY!"
      tail -n 35 "$LOG"
      return 1
    fi
    if curl -sf "http://${IP}:${PORT}/health" >/dev/null 2>&1; then
      echo "[$(date '+%F %T')] ARM=${ARM} READY after $((i*5))s!"
      READY=1
      break
    fi
    sleep 5
  done
  if [[ "$READY" -ne 1 ]]; then
    echo "[$(date '+%F %T')] ARM=${ARM} TIMEOUT!"
    kill -TERM "$PID" 2>/dev/null || true
    wait "$PID" 2>/dev/null || true
    return 1
  fi

  /usr/bin/python3 - "${IP}" "${PORT}" "${ARM}" "${OUT}" "${RUN_BOUNDARY}" <<'PYE2E'
import json, subprocess, sys, time, urllib.request
ip, port, arm, out_path, run_boundary = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], (sys.argv[5] == "1")
base_url = f"http://{ip}:{port}"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def get_text(path):
    with opener.open(base_url + path, timeout=30) as r:
        return r.read().decode("utf-8", errors="replace")

def gen(prompt_text, max_new, ignore_eos=True, input_ids=None):
    body = {
        "sampling_params": {"temperature": 0.0, "max_new_tokens": max_new, "ignore_eos": ignore_eos},
        "stream": False,
    }
    if input_ids is not None:
        body["input_ids"] = input_ids
    else:
        body["text"] = prompt_text
    req = urllib.request.Request(
        base_url + "/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with opener.open(req, timeout=600) as resp:
        payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    dt = time.perf_counter() - t0
    meta = payload.get("meta_info", {})
    return {
        "ok": bool(payload.get("text", "").strip()) and (meta.get("completion_tokens", 0) > 0),
        "wall_s": round(dt, 3),
        "prompt_tokens": meta.get("prompt_tokens"),
        "completion_tokens": meta.get("completion_tokens"),
        "finish_reason": meta.get("finish_reason"),
        "spec_accept_length": meta.get("spec_accept_length"),
        "spec_accept_rate": meta.get("spec_accept_rate"),
        "text": payload.get("text", ""),
    }

# Shared realistic technical prefix (~1800 tokens) for 0% miss, ~50% partial hit, 100% full hit + L1 eviction reload
para_a = (
    "Disaggregated large language model serving separates prefill compute pools from memory-bandwidth-bound decode pools. "
    "On Ascend 910C dual-die accelerators running a 750B sparse MoE model with Multi-Head Latent Attention (MLA), "
    "each tensor-parallel rank holds an identical compressed latent KV cache. Deduplicating pinned host KV memory onto rank 0 "
    "and broadcasting restored pages over high-bandwidth HCCS eliminates 16x host page-table contention and stabilizes SDMA transfer latency. "
) * 28
para_b = (
    "To evaluate speculative decoding honestly without synthetic repetition loops, prompts should contain coherent multi-domain "
    "systems architecture, Python data structures, numerical optimization, and formal verification questions. "
    "For example, consider a lock-free ring buffer with acquire-release memory ordering, cache-line padding to prevent false sharing, "
    "and bounded backpressure under bursty multi-producer traffic. "
) * 24

cases = [
    ("p0_cold_miss", para_a + para_b + "\nExplain three concrete failure modes of distributed KV cache eviction and how to test them:\n", 96),
    ("p1_partial_50pct_hit", para_a + "\nWrite a clean Python class implementing a token-bucket rate limiter with thread safety and unit tests:\n", 96),
    ("p2_full_100pct_hit", para_a + para_b + "\nExplain three concrete failure modes of distributed KV cache eviction and how to test them:\n", 96),
    ("p3_math_code_prose", "Derive the convergence rate of preconditioned conjugate gradient on a symmetric positive definite matrix with condition number kappa, then sketch a PyTorch implementation:\n", 128),
]

metrics_before = get_text("/metrics")
rows = {}
for name, prompt, max_new in cases:
    rows[name] = gen(prompt, max_new)
    print(f"[{arm}] {name}: ok={rows[name]['ok']} in={rows[name]['prompt_tokens']} out={rows[name]['completion_tokens']} wall={rows[name]['wall_s']}s sal={rows[name]['spec_accept_length']} sar={rows[name]['spec_accept_rate']}", flush=True)

# Evict L1 with 4 distinct ~4000-token filler prompts, then re-query p0 to force L2 Host RAM reload!
for fi in range(4):
    filler = (f"Filler case {fi}: " + f"distinct-topic-{fi} " + " ".join(f"section_{fi}_{j}" for j in range(2800)))
    _ = gen(filler, 8)
rows["p0_after_eviction_l2_reload"] = gen(cases[0][1], 96)
r_ev = rows["p0_after_eviction_l2_reload"]
print(f"[{arm}] p0_after_eviction_l2_reload: ok={r_ev['ok']} wall={r_ev['wall_s']}s exact_match_p0={r_ev['text'] == rows['p0_cold_miss']['text']}", flush=True)

# Optional 32,766 boundary verification (the exact AgentX shapes that failed under ctx=32768 + MTP draft=4)
boundary_rows = {}
if run_boundary:
    for bname, in_len, out_len in [("boundary_32640_126", 32640, 126), ("boundary_32448_318", 32448, 318)]:
        ids = [2000 + ((j * 131 + in_len) % 30000) for j in range(in_len)]
        try:
            br = gen("", out_len, ignore_eos=True, input_ids=ids)
            br["text"] = br["text"][:200]
            boundary_rows[bname] = br
        except Exception as exc:
            boundary_rows[bname] = {"ok": False, "error": repr(exc)}
        print(f"[{arm}] {bname} (sum={in_len+out_len}): {boundary_rows[bname].get('ok')} out={boundary_rows[bname].get('completion_tokens')} err={boundary_rows[bname].get('error', '')}", flush=True)

metrics_after = get_text("/metrics")
hicache_lines = [l for l in metrics_after.splitlines() if not l.startswith("#") and ("hicache" in l.lower() or "cache_hit" in l.lower() or "spec_accept" in l.lower())]
vmpin_info = subprocess.getoutput("grep -E 'VmRSS|VmPin' /proc/[0-9]*/status 2>/dev/null | awk -F: '$2 ~ /VmPin/ && $3+0 > 100000 {print $0}' | head -n 10")

out = {
    "arm": arm,
    "cases": rows,
    "boundary": boundary_rows,
    "hicache_metrics_after": hicache_lines[:40],
    "host_vmpin_gt100mb": vmpin_info.splitlines(),
}
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2, ensure_ascii=False)
PYE2E

  kill -TERM "$PID" 2>/dev/null || true
  wait "$PID" 2>/dev/null || true
  sleep 10
}

run_e2e_arm "arm1_baseline" "32768" "24576" "0.90" "0" "--disable-radix-cache" "0"
run_e2e_arm "arm2_hicache_m4c" "32768" "16384" "0.90" "1" "--enable-hierarchical-cache --hicache-ratio 2.0 --hicache-io-backend kernel_ascend --hicache-write-policy write_through" "0"
run_e2e_arm "arm3_hicache_m5_mtp3" "33024" "34816" "0.86" "1" "--enable-hierarchical-cache --hicache-ratio 2.0 --hicache-io-backend kernel_ascend --hicache-write-policy write_through --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4" "1"

/usr/bin/python3 - "$RUN" <<'PYSUM'
import json, sys
from pathlib import Path

run = Path(sys.argv[1])
summary = {"multi_tp": {}, "e2e_consistency": {}, "boundary_32766": {}}
for tp in (4, 8, 16):
    p = run / f"tp{tp}_regression.json"
    if p.exists():
        summary["multi_tp"][f"TP{tp}"] = json.loads(p.read_text())

arms = {}
for name in ("arm1_baseline", "arm2_hicache_m4c", "arm3_hicache_m5_mtp3"):
    p = run / f"{name}_e2e.json"
    if p.exists():
        arms[name] = json.loads(p.read_text())

if "arm1_baseline" in arms and "arm2_hicache_m4c" in arms:
    base_c = arms["arm1_baseline"]["cases"]
    m4c_c = arms["arm2_hicache_m4c"]["cases"]
    matches = {}
    for k in base_c:
        matches[k] = {
            "exact_text_match": base_c[k]["text"] == m4c_c[k]["text"],
            "prefix_match_64c": base_c[k]["text"][:64] == m4c_c[k]["text"][:64],
            "base_out": base_c[k]["completion_tokens"],
            "m4c_out": m4c_c[k]["completion_tokens"],
        }
    summary["e2e_consistency"]["m4c_vs_baseline"] = matches

if "arm1_baseline" in arms and "arm3_hicache_m5_mtp3" in arms:
    base_c = arms["arm1_baseline"]["cases"]
    m5_c = arms["arm3_hicache_m5_mtp3"]["cases"]
    matches = {}
    for k in base_c:
        matches[k] = {
            "exact_text_match": base_c[k]["text"] == m5_c[k]["text"],
            "prefix_match_64c": base_c[k]["text"][:64] == m5_c[k]["text"][:64],
            "sal": m5_c[k].get("spec_accept_length"),
            "sar": m5_c[k].get("spec_accept_rate"),
        }
    summary["e2e_consistency"]["m5_vs_baseline"] = matches
    summary["boundary_32766"] = arms["arm3_hicache_m5_mtp3"].get("boundary", {})

(run / "hicache_regression_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
print("FINAL_REGRESSION_SUMMARY:")
print(json.dumps(summary, indent=2, ensure_ascii=False))
PYSUM
