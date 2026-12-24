#!/bin/bash
#SBATCH --partition=npu
#SBATCH --job-name=glm53-p3-prof
#SBATCH --nodes=8
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=npu:8
#SBATCH --exclude=npu02
#SBATCH --time=02:00:00
#SBATCH --mem=850G
#SBATCH --output=runs/launch_driver/bench-%j.log

set -uo pipefail
ulimit -n 65536 2>/dev/null || true

GROUP_NAME="${GROUP_NAME:-P3_ep64_prof_eplb_off}"
DPA_FLAG="${DPA_FLAG:-1}"
DECODE_DP="${DECODE_DP:-4}"
DECODE_EP="${DECODE_EP:-64}"
DECODE_TP="${DECODE_TP:-64}"

ROOT="${WORKDIR:-/workspace/ascend-moe-disagg}"
TS=$(date +%Y%m%dT%H%M)
RUN="$ROOT/runs/${TS}_${GROUP_NAME}_job${SLURM_JOB_ID}"

mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
if [[ "${#NODES[@]}" -ne 8 ]]; then
    echo "ERROR: Expected 8 nodes, got ${#NODES[@]}: ${NODES[*]}"
    exit 1
fi
P1_NODE="${NODES[0]}"
P2_NODE="${NODES[1]}"
P3_NODE="${NODES[2]}"
P4_NODE="${NODES[3]}"
D0_NODE="${NODES[4]}"
D1_NODE="${NODES[5]}"
D2_NODE="${NODES[6]}"
D3_NODE="${NODES[7]}"
D_LIST="${D0_NODE},${D1_NODE},${D2_NODE},${D3_NODE}"

resolve_ip() {
    getent ahostsv4 "$1" | awk 'NR==1 {print $1}'
}
P1_IP=$(resolve_ip "$P1_NODE")
P2_IP=$(resolve_ip "$P2_NODE")
P3_IP=$(resolve_ip "$P3_NODE")
P4_IP=$(resolve_ip "$P4_NODE")
D0_IP=$(resolve_ip "$D0_NODE")

export WORK="$ROOT"
export MODEL="${MODEL_PATH:-/models/GLM-5.3-w8a8}"
export P1_IP="$P1_IP"
export PF_IP="$P1_IP"
export P2_IP="$P2_IP"
export PREFILL_IPS="${P1_IP},${P2_IP},${P3_IP},${P4_IP}"
export DECODE_IPS="${D0_IP}"
export DC_IP="$D0_IP"

PORT_OFF=$((SLURM_JOB_ID % 1000))
export STORE_URL="tcp://${P1_IP}:$((36000 + PORT_OFF))"
export SERVICE_PORT=$((24000 + PORT_OFF))
export BOOT_PORT=$((28000 + PORT_OFF))
export ROUTER_PORT=$((31000 + PORT_OFF))
export P2_ROUTER_PORT=$((33000 + PORT_OFF))
export P2_PROMETHEUS_PORT=$((32000 + PORT_OFF))
export P2_ROUTER_POLICY="round_robin"
export P2_ROUTER_DISABLE_CB=1
export PREFILL_ENABLE_RADIX_CACHE=0

export PD_EP_SIZE=16
export PD_DECODE_EP="$DECODE_EP"
export PD_KEEP_ALIVE=1
export PD_DECODE_NODES=4
export PD_DECODE_TP="$DECODE_TP"
export PD_DECODE_DP="$DECODE_DP"
export PD_DECODE_MOE_DP=1
export PD_DPA="$DPA_FLAG"
export PD_SKIP_GATE_SMOKE=1
export PD_BOOTSTRAP_TIMEOUT=1800
export PD_WAITING_TIMEOUT=1800
export PD_CONTEXT_LENGTH="${PD_CONTEXT_LENGTH:-32768}"
export PD_MAX_TOTAL_TOKENS="${PREFILL_MAX_TOTAL_TOKENS:-40960}"
export PD_MAX_RUNNING_REQUESTS="${PREFILL_MAX_RUNNING_REQUESTS:-16}"
export PREFILL_MEM_FRACTION="${PREFILL_MEM_FRACTION:-0.90}"
export ASCEND_MF_TRANSFER_PROTOCOL="${ASCEND_MF_TRANSFER_PROTOCOL:-sdma}"
export DECODE_ENABLE_GRAPH="${DECODE_ENABLE_GRAPH:-1}"
export DECODE_GRAPH_MAX_BS="${DECODE_GRAPH_MAX_BS:-64}"
export DECODE_GRAPH_BS_LIST="${DECODE_GRAPH_BS_LIST:-16,32,64}"
export DECODE_MEM_FRACTION="${DECODE_MEM_FRACTION:-0.90}"
export DECODE_MAX_TOTAL_TOKENS="${DECODE_MAX_TOTAL_TOKENS:-262144}"
export DECODE_MAX_RUNNING_REQUESTS="${DECODE_MAX_RUNNING_REQUESTS:-256}"
export DECODE_ENABLE_EPLB="${DECODE_ENABLE_EPLB:-0}"
export DECODE_EP_REDUNDANT_EXPERTS="${DECODE_EP_REDUNDANT_EXPERTS:-}"
export DECODE_EPLB_REBALANCE_ITERS="${DECODE_EPLB_REBALANCE_ITERS:-}"
export DECODE_EPLB_ALGORITHM="${DECODE_EPLB_ALGORITHM:-}"
export DECODE_EXPERT_RECORDER_MODE="${DECODE_EXPERT_RECORDER_MODE:-}"
export DECODE_EXPERT_RECORDER_BUFFER_SIZE="${DECODE_EXPERT_RECORDER_BUFFER_SIZE:-}"
export DECODE_EXPERT_BALANCEDNESS_MODE="${DECODE_EXPERT_BALANCEDNESS_MODE:-off}"
export SGLANG_EXPERT_LOCATION_UPDATER_LOG_METRICS="${SGLANG_EXPERT_LOCATION_UPDATER_LOG_METRICS:-1}"
export NNODES=4
export TP_SIZE="$DECODE_TP"
export DP_SIZE="$DECODE_DP"
export DPA="$DPA_FLAG"
export DIST_INIT_ADDR="${D0_IP}:$((29000 + PORT_OFF))"

P3_WINDOWS="${P3_WINDOWS:-c256_bs64:512:256:256}"
P3_NUM_STEPS="${P3_NUM_STEPS:-4}"
P3_ACTIVITIES="${P3_ACTIVITIES:-GPU}"
P3_EPLB_WARMUP_REQS="${P3_EPLB_WARMUP_REQS:-0}"
P3_EPLB_WARMUP_TOKENS="${P3_EPLB_WARMUP_TOKENS:-384}"

mkdir -p "$RUN/control" "$RUN/meta" "$RUN/p1/logs" "$RUN/p2/logs" "$RUN/p3/logs" "$RUN/p4/logs" "$RUN/decode/logs" "$RUN/decode/profiler" "$RUN/bench"

echo "[$(date '+%F %T')] Launching P3 EP64 Profiler ($GROUP_NAME, EPLB=${DECODE_ENABLE_EPLB}) P=${P1_NODE},${P2_NODE},${P3_NODE},${P4_NODE} D=${D_LIST}"

srun --nodes=1 --ntasks=1 --cpus-per-task=128 --nodelist="$P1_NODE" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/p1" PREFILL_RANK=0 PD_SKIP_ASCEND_STORE_CREATE=0 LAUNCH_ROUTER=0 \
    /usr/bin/python3 "$ROOT/scripts/gate/run_prefill_multi_node.py" > "$RUN/p1/srun.log" 2>&1 &
P1_PID=$!
sleep 3

srun --nodes=1 --ntasks=1 --cpus-per-task=128 --nodelist="$P2_NODE" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/p2" PREFILL_RANK=1 PD_SKIP_ASCEND_STORE_CREATE=1 LAUNCH_ROUTER=0 \
    /usr/bin/python3 "$ROOT/scripts/gate/run_prefill_multi_node.py" > "$RUN/p2/srun.log" 2>&1 &
P2_PID=$!

srun --nodes=1 --ntasks=1 --cpus-per-task=128 --nodelist="$P3_NODE" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/p3" PREFILL_RANK=2 PD_SKIP_ASCEND_STORE_CREATE=1 LAUNCH_ROUTER=0 \
    /usr/bin/python3 "$ROOT/scripts/gate/run_prefill_multi_node.py" > "$RUN/p3/srun.log" 2>&1 &
P3_PID=$!

srun --nodes=1 --ntasks=1 --cpus-per-task=128 --nodelist="$P4_NODE" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/p4" PREFILL_RANK=3 PD_SKIP_ASCEND_STORE_CREATE=1 LAUNCH_ROUTER=1 \
    /usr/bin/python3 "$ROOT/scripts/gate/run_prefill_multi_node.py" > "$RUN/p4/srun.log" 2>&1 &
P4_PID=$!

srun --nodes=4 --ntasks=4 --ntasks-per-node=1 --cpus-per-task=128 --nodelist="$D_LIST" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/decode" PD_EP_SIZE="$DECODE_EP" PD_MAX_TOTAL_TOKENS="$DECODE_MAX_TOTAL_TOKENS" PD_MAX_RUNNING_REQUESTS="$DECODE_MAX_RUNNING_REQUESTS" \
    /usr/bin/python3 "$ROOT/scripts/gate/run_decode_group_node.py" > "$RUN/decode/srun.log" 2>&1 &
D_PID=$!

cleanup() {
    echo "[$(date '+%F %T')] Stopping P3 EP64 workers..."
    touch "$RUN/p1/stop" "$RUN/p2/stop" "$RUN/p3/stop" "$RUN/p4/stop" "$RUN/decode/stop" "$RUN/control/stop-all"
    sleep 10
    kill "$P1_PID" "$P2_PID" "$P3_PID" "$P4_PID" "$D_PID" 2>/dev/null || true
    wait "$P1_PID" "$P2_PID" "$P3_PID" "$P4_PID" "$D_PID" 2>/dev/null || true
}
trap cleanup EXIT

ROUTER_URL="http://${P4_IP}:${P2_ROUTER_PORT}"
READY=0
for i in $(seq 1 480); do
    for pid in "$P1_PID" "$P2_PID" "$P3_PID" "$P4_PID" "$D_PID"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "[$(date '+%F %T')] ERROR: A worker srun (pid=$pid) exited prematurely!"
            exit 1
        fi
    done
    STATUS=$(/usr/bin/python3 -c "
import json, urllib.request
try:
    w = json.loads(urllib.request.urlopen('${ROUTER_URL}/workers', timeout=5).read())['workers']
    h = [x for x in w if x.get('is_healthy')]
    p = sum(x.get('worker_type')=='prefill' for x in h)
    d = sum(x.get('worker_type')=='decode' for x in h)
    print(f'{p},{d}')
except Exception:
    print('0,0')
" 2>/dev/null)
    if [[ "$STATUS" == "4,1" ]]; then
        echo "[$(date '+%F %T')] 4P4D P3 READY!"
        READY=1
        break
    fi
    if (( i % 6 == 0 )); then
        echo "[$(date '+%F %T')] Waiting for 4P4D ready (iter=$i/480, healthy_p,d=$STATUS)..."
    fi
    sleep 10
done

if [[ "$READY" -ne 1 ]]; then
    echo "[$(date '+%F %T')] ERROR: Timed out waiting for 4P4D ready."
    exit 1
fi

REL_RUN=$(/usr/bin/python3 -c "import os; print(os.path.relpath('$RUN/decode/profiler', '$ROOT'))")
CONTAINER_PROF="/tmp/pd-study/${REL_RUN}"

echo "[$(date '+%F %T')] Running P3 steady-state EP64 profiler probe ($P3_WINDOWS)..."
/usr/bin/python3 "$ROOT/scripts/telemetry/p3_ep64_profiler_probe.py" \
    --router "$ROUTER_URL" \
    --decode "http://${D0_IP}:${SERVICE_PORT}" \
    --profiler-dir "$RUN/decode/profiler" \
    --container-profiler-dir "$CONTAINER_PROF" \
    --windows "$P3_WINDOWS" \
    --num-steps "$P3_NUM_STEPS" \
    --activities "$P3_ACTIVITIES" \
    --expected-dies 64 \
    --eplb-warmup-reqs "$P3_EPLB_WARMUP_REQS" \
    --eplb-warmup-tokens "$P3_EPLB_WARMUP_TOKENS" \
    --out "$RUN/bench/p3_probe_meta.json" \
    > "$RUN/bench/p3_probe.log" 2>&1
RC=$?
echo "[$(date '+%F %T')] Probe finished with rc=$RC; stopping workers and running offline msprof export if needed..."
touch "$RUN/p1/stop" "$RUN/p2/stop" "$RUN/p3/stop" "$RUN/p4/stop" "$RUN/decode/stop" "$RUN/control/stop-all"
sleep 5

MSPROF_BIN="/usr/local/Ascend/cann-9.0.0/tools/profiler/bin/msprof"
if [[ -x "$MSPROF_BIN" ]]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || source /usr/local/Ascend/cann-9.0.0/set_env.sh 2>/dev/null || true
    find "$RUN/decode/profiler" -maxdepth 4 -type d -name "PROF_*" | while read -r pdir; do
        if ! compgen -G "$pdir/mindstudio_profiler_output/op_statistic_*.csv" >/dev/null 2>&1; then
            echo "$pdir"
        fi
    done | xargs -r -P 16 -I{} "$MSPROF_BIN" --export=on --output="{}" >> "$RUN/bench/msprof_export.log" 2>&1 || true
fi

ANALYZE_ARGS=()
IFS=';' read -ra WIN_ARR <<< "$P3_WINDOWS"
for w in "${WIN_ARR[@]}"; do
    wname="${w%%:*}"
    if [[ -d "$RUN/decode/profiler/$wname" ]] && find "$RUN/decode/profiler/$wname" -name "op_statistic_*.csv" | grep -q .; then
        ANALYZE_ARGS+=(--window "${GROUP_NAME}_${wname}=$RUN/decode/profiler/$wname")
    fi
done
if [[ "${#ANALYZE_ARGS[@]}" -eq 0 ]]; then
    ANALYZE_ARGS+=(--window "${GROUP_NAME}_all=$RUN/decode/profiler")
fi

/usr/bin/python3 "$ROOT/scripts/analysis/analyze_ep64_profiler.py" \
    "${ANALYZE_ARGS[@]}" \
    --out-md "$RUN/bench/p3_analysis.md" \
    --out-json "$RUN/bench/p3_analysis.json" \
    >> "$RUN/bench/p3_probe.log" 2>&1 || true

cat "$RUN/bench/p3_analysis.md" 2>/dev/null || true
exit $RC
