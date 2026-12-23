#!/bin/bash
#SBATCH --partition=npu
#SBATCH --job-name=prefill-dp2-ab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=npu:8
#SBATCH --nodelist=npu23
#SBATCH --exclude=npu02
#SBATCH --time=01:00:00
#SBATCH --mem=500G
#SBATCH --output=/nfs2/ustc/experiments/glm53-2p2d-ep32-dpa-agentx-20261221/runs/launch_driver/prefill-dp2-ab-%j.log

set -uo pipefail
ulimit -n 65536 2>/dev/null || true

ROOT=/nfs2/ustc/experiments/glm53-2p2d-ep32-dpa-agentx-20261221
TOOLS=/nfs2/ustc/aisim-qwen25-72b-9362-20261117/enroot/tools
ENROOT_BIN="${TOOLS}/usr/bin/enroot"
TS=$(date +%Y%m%dT%H%M)
RUN="$ROOT/runs/${TS}_prefill_dp2_vs_tp16_1n_job${SLURM_JOB_ID}"
mkdir -p "$RUN"
PORT=$((25000 + SLURM_JOB_ID % 1000))
IP=$(getent ahostsv4 "$(hostname -s)" | awk 'NR==1 {print $1}')

run_arm() {
  local ARM="$1"
  local EXTRA_FLAGS="$2"
  local MAX_REQS="$3"
  local MAX_TOKS="$4"
  echo "============================================================"
  echo "[$(date '+%F %T')] Starting ARM=$ARM (port=$PORT, max_reqs=$MAX_REQS, max_toks=$MAX_TOKS)"
  local LOG="$RUN/${ARM}.log"
  local OUT="$RUN/${ARM}_bench.json"

  local RUNTIME="$RUN/rt_${ARM}"
  local ASC_CACHE="$RUN/asc_cache_${ARM}"
  local TRI_CACHE="$RUN/tri_cache_${ARM}"
  local ROOT_ASCEND="$RUN/root_ascend_${ARM}"
  local MEMFAB_LOG="$RUN/memfabric_${ARM}"
  mkdir -p "$RUNTIME" "$ASC_CACHE" "$TRI_CACHE" "$ROOT_ASCEND" "$MEMFAB_LOG"

  local MOUNTS=(
    --mount "/nfs/models/GLM-5.3-w8a8:/mnt:none:bind,ro,x-create=dir"
    --mount "${ROOT}:/tmp/pd-study:none:bind,rw,x-create=dir"
    --mount "${ASC_CACHE}:/tmp/ascend_cache:none:bind,rw,x-create=dir"
    --mount "${TRI_CACHE}:/tmp/triton_cache:none:bind,rw,x-create=dir"
    --mount "${ROOT_ASCEND}:/root/ascend:none:bind,rw,x-create=dir"
    --mount "${MEMFAB_LOG}:/var/log/memfabric_hybrid:none:bind,rw,x-create=dir"
  )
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

  PATH="${TOOLS}/usr/bin:${PATH}" \
  ENROOT_DATA_PATH=/nfs2/ustc/q397-mindstudio/enroot/data \
  ENROOT_CACHE_PATH="$RUNTIME" \
  ENROOT_CONFIG_PATH="$RUNTIME" \
  ENROOT_LIBRARY_PATH="${TOOLS}/usr/lib/enroot" \
  ENROOT_SYSCONF_PATH="${TOOLS}/etc/enroot" \
  ENROOT_LOGIN_SHELL=no \
  ENROOT_UNSHARE_NET=no \
  ENROOT_RESTRICT_DEV=yes \
  ENROOT_MAX_PROCESSORS=8 \
  ENROOT_RUNTIME_PATH="$RUNTIME" \
  "$ENROOT_BIN" start --root --pid \
    "${MOUNTS[@]}" \
    --env "GLOO_SOCKET_IFNAME=bond0" \
    --env "HCCL_SOCKET_IFNAME=bond0" \
    --env "HCCL_IF_IP=${IP}" \
    --env "SGLANG_HOST_IP=${IP}" \
    --env "ASCEND_CACHE_PATH=/tmp/ascend_cache" \
    --env "TRITON_CACHE_DIR=/tmp/triton_cache" \
    --env "HOME=/tmp/ascend_cache" \
    --env "XDG_CACHE_HOME=/tmp/ascend_cache" \
    --env "ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15" \
    --env "HCCL_BUFFSIZE=1536" \
    --env "DEEPEP_HCCL_BUFFSIZE=1024" \
    --env "HCCL_OP_EXPANSION_MODE=AIV" \
    --env "HCCL_WHITELIST_DISABLE=1" \
    --env "ASCEND_USE_FIA=1" \
    --env "SGLANG_NPU_USE_MULTI_STREAM=1" \
    --env "PYTORCH_NPU_ALLOC_CONF=expandable_segments:True" \
    --env "TRANSFORMERS_OFFLINE=1" \
    --env "HF_HUB_OFFLINE=1" \
    --env "PYTHONUNBUFFERED=1" \
    q397-6181 /bin/bash -c "
      set -eo pipefail
      ulimit -n 65536 2>/dev/null || true
      export PATH=/usr/local/python3.11.15/bin:\$PATH
      source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || source /usr/local/Ascend/cann/set_env.sh
      exec python3 -m sglang.launch_server \
        --model-path /mnt \
        --served-model-name glm53-ab \
        --host ${IP} --port ${PORT} \
        --device npu --attention-backend ascend \
        --quantization modelslim --trust-remote-code --dtype bfloat16 \
        --tp-size 16 --ep-size 16 \
        --context-length 32768 --chunked-prefill-size 4096 \
        --max-running-requests ${MAX_REQS} --max-total-tokens ${MAX_TOKS} \
        --mem-fraction-static 0.90 \
        --disable-shared-experts-fusion --disable-cuda-graph \
        --disable-radix-cache \
        --moe-a2a-backend deepep --deepep-mode normal \
        --skip-server-warmup --watchdog-timeout 1200 --enable-metrics \
        ${EXTRA_FLAGS}
    " > "$LOG" 2>&1 &
  local PID=$!

  local READY=0
  for i in $(seq 1 180); do
    if ! kill -0 "$PID" 2>/dev/null; then
      echo "[$(date '+%F %T')] ARM=$ARM EXITED EARLY!"
      tail -n 30 "$LOG"
      return 1
    fi
    if curl -sf "http://${IP}:${PORT}/health" >/dev/null 2>&1; then
      echo "[$(date '+%F %T')] ARM=$ARM READY after $((i*5))s!"
      READY=1
      break
    fi
    sleep 5
  done
  if [[ "$READY" -ne 1 ]]; then
    echo "[$(date '+%F %T')] ARM=$ARM TIMEOUT!"
    kill -TERM "$PID" 2>/dev/null || true
    wait "$PID" 2>/dev/null || true
    return 1
  fi

  grep -E "Load weight end|KV Cache is allocated|avail mem" "$LOG" | head -n 6

  /usr/bin/python3 - "${IP}" "${PORT}" "${ARM}" "${OUT}" <<'PYBENCH'
import concurrent.futures, json, sys, time, urllib.request
ip, port, arm, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
url = f"http://{ip}:{port}/generate"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def send_one(idx, in_len):
    base = 2000 + (idx * 97) % 10000
    input_ids = [(base + (j * 131 + idx * 17) % 30000) for j in range(in_len)]
    payload = json.dumps({
        "input_ids": input_ids,
        "sampling_params": {"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True},
    }).encode()
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with opener.open(req, timeout=300) as resp:
            body = json.loads(resp.read().decode())
        dt = time.perf_counter() - t0
        ptoks = body.get("meta_info", {}).get("prompt_tokens", in_len)
        return True, dt, ptoks, ""
    except Exception as e:
        return False, time.perf_counter() - t0, 0, str(e)[:120]

def run_case(name, in_len, conc, n_reqs):
    t0 = time.perf_counter()
    res = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        futs = [ex.submit(send_one, i + conc * 100 + in_len, in_len) for i in range(n_reqs)]
        for f in concurrent.futures.as_completed(futs):
            res.append(f.result())
    wall = time.perf_counter() - t0
    ok = [r for r in res if r[0]]
    lats = sorted(r[1] for r in ok)
    tot_in = sum(r[2] for r in ok)
    p50 = lats[len(lats)//2] if lats else 0
    p95 = lats[min(len(lats)-1, int(len(lats)*0.95))] if lats else 0
    in_tps = tot_in / wall if wall > 0 else 0
    print(f"[{arm}] {name:14s} ok={len(ok):2d}/{n_reqs:2d} wall={wall:6.2f}s in_tps={in_tps:8.1f} tok/s ttft_p50={p50:5.2f}s ttft_p95={p95:5.2f}s", flush=True)
    return {"case": name, "in_len": in_len, "c": conc, "n": n_reqs, "ok": len(ok), "wall_s": wall, "in_tok_per_s": in_tps, "ttft_p50_s": p50, "ttft_p95_s": p95, "errors": [r[3] for r in res if not r[0]][:3]}

run_case("warmup_2k", 2048, 4, 4)
cases = [
    ("2k_c16", 2048, 16, 32),
    ("8k_c1", 8192, 1, 4),
    ("8k_c4", 8192, 4, 12),
    ("8k_c8", 8192, 8, 16),
    ("8k_c16", 8192, 16, 32),
    ("16k_c1", 16384, 1, 4),
    ("16k_c4", 16384, 4, 8),
    ("16k_c8", 16384, 8, 16),
]
results = [run_case(*c) for c in cases]
open(out_path, "w").write(json.dumps({"arm": arm, "results": results}, indent=2) + "\n")
PYBENCH

  echo "[$(date '+%F %T')] Stopping ARM=$ARM (pid=$PID)..."
  kill -TERM "$PID" 2>/dev/null || true
  sleep 8
  pkill -9 -f "sglang.launch_server.*--port ${PORT}" 2>/dev/null || true
  wait "$PID" 2>/dev/null || true
  sleep 5
}

run_arm "A_TP16_EP16" "" 16 40960
run_arm "B_DP2_TP8_EP16" "--dp-size 2 --moe-dp-size 1 --enable-dp-attention" 32 40960
echo "[$(date '+%F %T')] ALL ARMS DONE!"
