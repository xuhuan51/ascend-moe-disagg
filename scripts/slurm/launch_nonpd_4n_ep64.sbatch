#!/bin/bash
#SBATCH --partition=npu
#SBATCH --job-name=glm53-nonpd-4n
#SBATCH --nodes=4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=npu:8
#SBATCH --exclude=npu02
#SBATCH --time=04:00:00
#SBATCH --mem=850G
#SBATCH --output=runs/launch_driver/bench-%j.log

set -uo pipefail
ulimit -n 65536 2>/dev/null || true

GROUP_NAME="${GROUP_NAME:-I_nonpd_4n_ep64}"
DPA_FLAG="${DPA_FLAG:-1}"
DECODE_DP="${DECODE_DP:-4}"
DECODE_EP="${DECODE_EP:-64}"
DECODE_TP="${DECODE_TP:-64}"

ROOT="${WORKDIR:-/workspace/ascend-moe-disagg}"
TS=$(date +%Y%m%dT%H%M)
RUN="$ROOT/runs/${TS}_${GROUP_NAME}_job${SLURM_JOB_ID}"

mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
if [[ "${#NODES[@]}" -ne 4 ]]; then
    echo "ERROR: Expected 4 nodes, got ${#NODES[@]}: ${NODES[*]}"
    exit 1
fi
D0_NODE="${NODES[0]}"
D1_NODE="${NODES[1]}"
D2_NODE="${NODES[2]}"
D3_NODE="${NODES[3]}"
D_LIST="${D0_NODE},${D1_NODE},${D2_NODE},${D3_NODE}"

resolve_ip() {
    getent ahostsv4 "$1" | awk 'NR==1 {print $1}'
}
D0_IP=$(resolve_ip "$D0_NODE")
D1_IP=$(resolve_ip "$D1_NODE")
D2_IP=$(resolve_ip "$D2_NODE")
D3_IP=$(resolve_ip "$D3_NODE")

export WORK="$ROOT"
export MODEL="${MODEL_PATH:-/models/GLM-5.3-w8a8}"
export PD_ROLE=nonpd
export PF_IP="$D0_IP"
export DC_IP="$D0_IP"
PORT_OFF=$((SLURM_JOB_ID % 1000))
export SERVICE_PORT=$((24000 + PORT_OFF))
export BOOT_PORT=$((28000 + PORT_OFF))
export ROUTER_PORT=$((31000 + PORT_OFF))

export PD_EP_SIZE="$DECODE_EP"
export SPEC_ALGO="${SPEC_ALGO:-}"
export SPEC_NUM_STEPS="${SPEC_NUM_STEPS:-}"
export SPEC_EAGLE_TOPK="${SPEC_EAGLE_TOPK:-}"
export SPEC_NUM_DRAFT_TOKENS="${SPEC_NUM_DRAFT_TOKENS:-}"
if [[ -n "$SPEC_ALGO" ]]; then
    export PD_CONTEXT_LENGTH="${PD_CONTEXT_LENGTH:-33024}"
else
    export PD_CONTEXT_LENGTH="${PD_CONTEXT_LENGTH:-32768}"
fi
export PD_CHUNKED_PREFILL_SIZE="${PD_CHUNKED_PREFILL_SIZE:-4096}"
export ENABLE_RADIX_CACHE="${ENABLE_RADIX_CACHE:-0}"
export ASCEND_MF_TRANSFER_PROTOCOL="${ASCEND_MF_TRANSFER_PROTOCOL:-sdma}"
export DECODE_ENABLE_GRAPH="${DECODE_ENABLE_GRAPH:-1}"
export DECODE_GRAPH_MAX_BS="${DECODE_GRAPH_MAX_BS:-64}"
export DECODE_GRAPH_BS_LIST="${DECODE_GRAPH_BS_LIST:-16,32,64}"
export DECODE_MEM_FRACTION="${DECODE_MEM_FRACTION:-0.86}"
export DECODE_EXPERT_RECORDER_MODE="${DECODE_EXPERT_RECORDER_MODE:-}"
export DECODE_EXPERT_BALANCEDNESS_MODE="${DECODE_EXPERT_BALANCEDNESS_MODE:-off}"
export NNODES=4
export TP_SIZE="$DECODE_TP"
export DP_SIZE="$DECODE_DP"
export DPA="$DPA_FLAG"
export DIST_INIT_ADDR="${D0_IP}:$((37000 + PORT_OFF))"

DEFAULT_ANCHORS="A1_8k1k:8192:1024:1:3;A1_8k1k:8192:1024:8:16;A1_8k1k:8192:1024:16:32;A1_8k1k:8192:1024:32:64;A1_8k1k:8192:1024:64:64;A3_2k1k:2048:1024:64:64;A3_2k1k:2048:1024:128:128"
ANCHORS_SPEC="${ANCHORS_SPEC:-$DEFAULT_ANCHORS}"
AGENTX_MAX_DURATION_S="${AGENTX_MAX_DURATION_S:-900}"
AGENTX_MAX_WORKERS="${AGENTX_MAX_WORKERS:-32}"

mkdir -p "$RUN/control" "$RUN/meta" "$RUN/nonpd/logs" "$RUN/bench"
cat <<CFG > "$RUN/meta/config.json"
{
  "job_id": "${SLURM_JOB_ID}",
  "group": "${GROUP_NAME}",
  "pd_role": "nonpd",
  "topology": "Non-PD 4N EP64",
  "decode_nodes": ["${D0_NODE}", "${D1_NODE}", "${D2_NODE}", "${D3_NODE}"],
  "decode_ips": ["${D0_IP}", "${D1_IP}", "${D2_IP}", "${D3_IP}"],
  "decode_tp": ${DECODE_TP}, "decode_dp": ${DECODE_DP}, "decode_ep": ${DECODE_EP}, "dpa": ${DPA_FLAG},
  "decode_enable_graph": ${DECODE_ENABLE_GRAPH}, "decode_graph_max_bs": ${DECODE_GRAPH_MAX_BS},
  "decode_graph_bs_list": "${DECODE_GRAPH_BS_LIST}", "decode_mem_fraction": ${DECODE_MEM_FRACTION},
  "chunked_prefill_size": ${PD_CHUNKED_PREFILL_SIZE},
  "enable_radix_cache": ${ENABLE_RADIX_CACHE},
  "spec_algo": "${SPEC_ALGO}", "spec_num_steps": "${SPEC_NUM_STEPS}",
  "spec_eagle_topk": "${SPEC_EAGLE_TOPK}", "spec_num_draft_tokens": "${SPEC_NUM_DRAFT_TOKENS}",
  "context_length": ${PD_CONTEXT_LENGTH},
  "max_total_tokens": ${DECODE_MAX_TOTAL_TOKENS:-131072},
  "max_running_requests": ${DECODE_MAX_RUNNING_REQUESTS:-128},
  "endpoint_url": "http://${D0_IP}:${SERVICE_PORT}"
}
CFG

echo "[$(date '+%F %T')] Launching Non-PD 4N EP64 ($GROUP_NAME, SPEC=${SPEC_ALGO:-none}) on D=${D_LIST}"

srun --nodes=4 --ntasks=4 --ntasks-per-node=1 --cpus-per-task=128 --nodelist="$D_LIST" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/nonpd" PD_ROLE=nonpd PD_EP_SIZE="$DECODE_EP" \
    PD_MAX_TOTAL_TOKENS="${DECODE_MAX_TOTAL_TOKENS:-131072}" \
    PD_MAX_RUNNING_REQUESTS="${DECODE_MAX_RUNNING_REQUESTS:-128}" \
    /usr/bin/python3 "$ROOT/scripts/gate/run_decode_group_node.py" \
    > "$RUN/nonpd/srun.log" 2>&1 &
N_PID=$!

cleanup() {
    echo "[$(date '+%F %T')] Stopping Non-PD 4N workers..."
    touch "$RUN/nonpd/stop" "$RUN/control/stop-all"
    sleep 10
    kill "$N_PID" 2>/dev/null || true
    wait "$N_PID" 2>/dev/null || true
}
trap cleanup EXIT

ENDPOINT_URL="http://${D0_IP}:${SERVICE_PORT}"
READY=0
for i in $(seq 1 480); do
    if ! kill -0 "$N_PID" 2>/dev/null; then
        echo "[$(date '+%F %T')] ERROR: Non-PD srun (pid=$N_PID) exited prematurely!"
        exit 1
    fi
    OK=$(/usr/bin/python3 -c "
import json, urllib.request
try:
    m = json.loads(urllib.request.urlopen('${ENDPOINT_URL}/model_info', timeout=5).read())
    print('1' if m.get('served_model_name') == 'glm53-ep32-gate' else '0')
except Exception:
    print('0')
" 2>/dev/null)
    if [[ "$OK" == "1" ]]; then
        echo "[$(date '+%F %T')] Non-PD 4N EP64 READY at $ENDPOINT_URL!"
        READY=1
        break
    fi
    if (( i % 6 == 0 )); then
        echo "[$(date '+%F %T')] Waiting for Non-PD 4N EP64 ready (iter=$i/480)..."
    fi
    sleep 10
done

if [[ "$READY" -ne 1 ]]; then
    echo "[$(date '+%F %T')] ERROR: Timed out waiting for Non-PD ready."
    exit 1
fi

echo "[$(date '+%F %T')] Starting Non-PD 4N 5s NPU hardware telemetry..."
if [[ -f "$ROOT/scripts/telemetry/npu_telemetry_collector.py" ]]; then
    srun --overlap --nodes=4 --ntasks=4 --ntasks-per-node=1 --nodelist="$D_LIST" \
        bash -c '/usr/bin/python3 "'"$ROOT"'/scripts/telemetry/npu_telemetry_collector.py" --out "'"$RUN"'/bench/hardware_metrics_$(hostname -s).jsonl" --interval 5 --stop-file "'"$RUN"'/control/stop-all"' \
        > "$RUN/bench/telemetry.log" 2>&1 &
fi

echo "[$(date '+%F %T')] Starting Non-PD benchmark suite ($GROUP_NAME)..."
SUITE_ARGS=(
    --non-pd
    --router "$ENDPOINT_URL"
    --decode "$ENDPOINT_URL"
    --workload "$ROOT/workloads/agentx-32k-selected-5plays.jsonl"
    --out-dir "$RUN/bench"
    --group "$GROUP_NAME"
    --anchors-spec "$ANCHORS_SPEC"
    --agentx-max-duration-s "$AGENTX_MAX_DURATION_S"
    --agentx-max-workers "$AGENTX_MAX_WORKERS"
)
if [[ -n "${SKIP_ANCHORS_FLAG:-}" ]]; then
    SUITE_ARGS+=($SKIP_ANCHORS_FLAG)
fi
if [[ -n "${SKIP_AGENTX_FLAG:-}" ]]; then
    SUITE_ARGS+=($SKIP_AGENTX_FLAG)
fi
if [[ -n "${SUITE_EXTRA_ARGS:-}" ]]; then
    SUITE_ARGS+=(${SUITE_EXTRA_ARGS})
fi
/usr/bin/python3 "$ROOT/scripts/bench/run_2p2d_suite.py" "${SUITE_ARGS[@]}" > "$RUN/bench/suite.log" 2>&1
RC=$?
echo "[$(date '+%F %T')] Non-PD benchmark suite finished with exit code $RC"
exit $RC
