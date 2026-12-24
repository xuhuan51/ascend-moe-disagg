#!/bin/bash
#SBATCH --partition=npu
#SBATCH --job-name=glm53-4p4d-2xep32
#SBATCH --nodes=8
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=npu:8
#SBATCH --exclude=npu02
#SBATCH --time=06:00:00
#SBATCH --mem=850G
#SBATCH --output=runs/launch_driver/bench-%j.log

set -uo pipefail

GROUP_NAME="${GROUP_NAME:-G_4p4d_2x_ep32_dpa_on}"
DPA_FLAG="${DPA_FLAG:-1}"
DECODE_DP="${DECODE_DP:-2}"
DECODE_EP="${DECODE_EP:-32}"
DECODE_TP="${DECODE_TP:-32}"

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
D_GRP0_LIST="${D0_NODE},${D1_NODE}"
D_GRP1_LIST="${D2_NODE},${D3_NODE}"
D_ALL_LIST="${D0_NODE},${D1_NODE},${D2_NODE},${D3_NODE}"

resolve_ip() {
    getent ahostsv4 "$1" | awk 'NR==1 {print $1}'
}
P1_IP=$(resolve_ip "$P1_NODE")
P2_IP=$(resolve_ip "$P2_NODE")
P3_IP=$(resolve_ip "$P3_NODE")
P4_IP=$(resolve_ip "$P4_NODE")
D0_IP=$(resolve_ip "$D0_NODE")
D1_IP=$(resolve_ip "$D1_NODE")
D2_IP=$(resolve_ip "$D2_NODE")
D3_IP=$(resolve_ip "$D3_NODE")

export WORK="$ROOT"
export MODEL="${MODEL_PATH:-/models/GLM-5.3-w8a8}"
export P1_IP="$P1_IP"
export PF_IP="$P1_IP"
export P2_IP="$P2_IP"
export P3_IP="$P3_IP"
export P4_IP="$P4_IP"
export PREFILL_IPS="${P1_IP},${P2_IP},${P3_IP},${P4_IP}"
export DECODE_IPS="${D0_IP},${D2_IP}"
export DC_IP="$D0_IP"
PORT_OFF=$((SLURM_JOB_ID % 1000))
export STORE_URL="tcp://${P1_IP}:$((36000 + PORT_OFF))"
export SERVICE_PORT=$((24000 + PORT_OFF))
export BOOT_PORT=$((28000 + PORT_OFF))
export ROUTER_PORT=$((31000 + PORT_OFF))
export P2_ROUTER_PORT=$((33000 + PORT_OFF))
export P2_PROMETHEUS_PORT=$((32000 + PORT_OFF))
export P2_ROUTER_POLICY="${P2_ROUTER_POLICY:-round_robin}"
export P2_ROUTER_PREFILL_POLICY="${P2_ROUTER_PREFILL_POLICY:-}"
export P2_ROUTER_DECODE_POLICY="${P2_ROUTER_DECODE_POLICY:-}"
export PREFILL_ENABLE_RADIX_CACHE="${PREFILL_ENABLE_RADIX_CACHE:-0}"

export PD_EP_SIZE=16
export PD_DECODE_EP="$DECODE_EP"
export PD_KEEP_ALIVE=1
export PD_DECODE_NODES=2
export PD_DECODE_TP="$DECODE_TP"
export PD_DECODE_DP="$DECODE_DP"
export PD_DECODE_MOE_DP=1
export PD_DPA="$DPA_FLAG"
export PD_SKIP_GATE_SMOKE=1
export PD_BOOTSTRAP_TIMEOUT=1800
export PD_WAITING_TIMEOUT=1800

export SPEC_ALGO="${SPEC_ALGO:-}"
export SPEC_NUM_STEPS="${SPEC_NUM_STEPS:-}"
export SPEC_EAGLE_TOPK="${SPEC_EAGLE_TOPK:-}"
export SPEC_NUM_DRAFT_TOKENS="${SPEC_NUM_DRAFT_TOKENS:-}"
if [[ -n "$SPEC_ALGO" ]]; then
    export PD_CONTEXT_LENGTH="${PD_CONTEXT_LENGTH:-33024}"
    export PD_MAX_TOTAL_TOKENS="${PREFILL_MAX_TOTAL_TOKENS:-24576}"
    export PREFILL_MEM_FRACTION="${PREFILL_MEM_FRACTION:-0.86}"
    DEFAULT_DECODE_TOKENS=114688
else
    export PD_CONTEXT_LENGTH="${PD_CONTEXT_LENGTH:-32768}"
    export PD_MAX_TOTAL_TOKENS="${PREFILL_MAX_TOTAL_TOKENS:-40960}"
    export PREFILL_MEM_FRACTION="${PREFILL_MEM_FRACTION:-0.90}"
    DEFAULT_DECODE_TOKENS=131072
fi
export PD_MAX_RUNNING_REQUESTS="${PREFILL_MAX_RUNNING_REQUESTS:-16}"
export ASCEND_MF_TRANSFER_PROTOCOL="${ASCEND_MF_TRANSFER_PROTOCOL:-sdma}"
export DECODE_ENABLE_GRAPH="${DECODE_ENABLE_GRAPH:-1}"
export DECODE_GRAPH_MAX_BS="${DECODE_GRAPH_MAX_BS:-64}"
export DECODE_GRAPH_BS_LIST="${DECODE_GRAPH_BS_LIST:-16,32,64}"
export DECODE_MEM_FRACTION="${DECODE_MEM_FRACTION:-0.90}"
export DECODE_EXPERT_RECORDER_MODE="${DECODE_EXPERT_RECORDER_MODE:-}"
export DECODE_EXPERT_BALANCEDNESS_MODE="${DECODE_EXPERT_BALANCEDNESS_MODE:-off}"
export DECODE_MAX_TOTAL_TOKENS="${DECODE_MAX_TOTAL_TOKENS:-$DEFAULT_DECODE_TOKENS}"
export DECODE_MAX_RUNNING_REQUESTS="${DECODE_MAX_RUNNING_REQUESTS:-128}"
export NNODES=2
export TP_SIZE="$DECODE_TP"
export DP_SIZE="$DECODE_DP"
export DPA="$DPA_FLAG"
DEFAULT_ANCHORS="A1_8k1k:8192:1024:1:3;A1_8k1k:8192:1024:8:16;A1_8k1k:8192:1024:16:32;A1_8k1k:8192:1024:32:64;A1_8k1k:8192:1024:64:64;A1_8k1k:8192:1024:128:128;A3_2k1k:2048:1024:64:64;A3_2k1k:2048:1024:128:128;A3_2k1k:2048:1024:192:192;A3_2k1k:2048:1024:256:256"
ANCHORS_SPEC="${ANCHORS_SPEC:-$DEFAULT_ANCHORS}"

mkdir -p "$RUN/control" "$RUN/meta" "$RUN/p1/logs" "$RUN/p2/logs" "$RUN/p3/logs" "$RUN/p4/logs" "$RUN/decode0/logs" "$RUN/decode1/logs" "$RUN/bench"
cat <<CFG > "$RUN/meta/config.json"
{
  "job_id": "${SLURM_JOB_ID}",
  "group": "${GROUP_NAME}",
  "topology": "4P + 2xEP32",
  "prefill_nodes": ["${P1_NODE}", "${P2_NODE}", "${P3_NODE}", "${P4_NODE}"],
  "prefill_ips": ["${P1_IP}", "${P2_IP}", "${P3_IP}", "${P4_IP}"],
  "decode_nodes": ["${D0_NODE}", "${D1_NODE}", "${D2_NODE}", "${D3_NODE}"],
  "decode_groups": [["${D0_NODE}", "${D1_NODE}"], ["${D2_NODE}", "${D3_NODE}"]],
  "decode_ips": ["${D0_IP}", "${D2_IP}"],
  "decode_tp": ${DECODE_TP}, "decode_dp": ${DECODE_DP}, "decode_ep": ${DECODE_EP}, "dpa": ${DPA_FLAG},
  "decode_enable_graph": ${DECODE_ENABLE_GRAPH}, "decode_graph_max_bs": ${DECODE_GRAPH_MAX_BS},
  "decode_graph_bs_list": "${DECODE_GRAPH_BS_LIST}", "decode_mem_fraction": ${DECODE_MEM_FRACTION},
  "spec_algo": "${SPEC_ALGO}", "spec_num_steps": "${SPEC_NUM_STEPS}",
  "spec_eagle_topk": "${SPEC_EAGLE_TOPK}", "spec_num_draft_tokens": "${SPEC_NUM_DRAFT_TOKENS}",
  "context_length": ${PD_CONTEXT_LENGTH}, "decode_max_total_tokens_per_group": ${DECODE_MAX_TOTAL_TOKENS},
  "decode_max_running_requests_per_group": ${DECODE_MAX_RUNNING_REQUESTS},
  "router_url": "http://${P4_IP}:${P2_ROUTER_PORT}"
}
CFG

echo "[$(date '+%F %T')] Launching 4P + 2xEP32 ($GROUP_NAME, SPEC=${SPEC_ALGO:-none}) on P=${P1_NODE},${P2_NODE},${P3_NODE},${P4_NODE} D0=${D_GRP0_LIST} D1=${D_GRP1_LIST}"

# P1: owns Ascend Config Store
srun --nodes=1 --ntasks=1 --cpus-per-task=128 --nodelist="$P1_NODE" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/p1" PREFILL_RANK=0 PD_SKIP_ASCEND_STORE_CREATE=0 LAUNCH_ROUTER=0 \
    /usr/bin/python3 "$ROOT/scripts/gate/run_prefill_multi_node.py" \
    > "$RUN/p1/srun.log" 2>&1 &
P1_PID=$!

sleep 3

# P2 & P3: pure Prefill workers
srun --nodes=1 --ntasks=1 --cpus-per-task=128 --nodelist="$P2_NODE" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/p2" PREFILL_RANK=1 PD_SKIP_ASCEND_STORE_CREATE=1 LAUNCH_ROUTER=0 \
    /usr/bin/python3 "$ROOT/scripts/gate/run_prefill_multi_node.py" \
    > "$RUN/p2/srun.log" 2>&1 &
P2_PID=$!

srun --nodes=1 --ntasks=1 --cpus-per-task=128 --nodelist="$P3_NODE" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/p3" PREFILL_RANK=2 PD_SKIP_ASCEND_STORE_CREATE=1 LAUNCH_ROUTER=0 \
    /usr/bin/python3 "$ROOT/scripts/gate/run_prefill_multi_node.py" \
    > "$RUN/p3/srun.log" 2>&1 &
P3_PID=$!

# P4: Prefill worker + shared 4P2D Router
srun --nodes=1 --ntasks=1 --cpus-per-task=128 --nodelist="$P4_NODE" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/p4" PREFILL_RANK=3 PD_SKIP_ASCEND_STORE_CREATE=1 LAUNCH_ROUTER=1 \
    /usr/bin/python3 "$ROOT/scripts/gate/run_prefill_multi_node.py" \
    > "$RUN/p4/srun.log" 2>&1 &
P4_PID=$!

# Decode Group 0 (2 nodes: TP32/DP2/EP32 + DPA)
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpus-per-task=128 --nodelist="$D_GRP0_LIST" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/decode0" DECODE_GROUP_RANK=0 DC_IP="$D0_IP" DIST_INIT_ADDR="${D0_IP}:$((37000 + PORT_OFF))" \
    PD_EP_SIZE="$DECODE_EP" PD_MAX_TOTAL_TOKENS="$DECODE_MAX_TOTAL_TOKENS" PD_MAX_RUNNING_REQUESTS="$DECODE_MAX_RUNNING_REQUESTS" \
    /usr/bin/python3 "$ROOT/scripts/gate/run_decode_group_node.py" \
    > "$RUN/decode0/srun.log" 2>&1 &
D0_PID=$!

# Decode Group 1 (2 nodes: TP32/DP2/EP32 + DPA, isolated ports & dist_init_addr)
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpus-per-task=128 --nodelist="$D_GRP1_LIST" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/decode1" DECODE_GROUP_RANK=1 DC_IP="$D2_IP" DIST_INIT_ADDR="${D2_IP}:$((38000 + PORT_OFF))" \
    PD_EP_SIZE="$DECODE_EP" PD_MAX_TOTAL_TOKENS="$DECODE_MAX_TOTAL_TOKENS" PD_MAX_RUNNING_REQUESTS="$DECODE_MAX_RUNNING_REQUESTS" \
    /usr/bin/python3 "$ROOT/scripts/gate/run_decode_group_node.py" \
    > "$RUN/decode1/srun.log" 2>&1 &
D1_PID=$!

cleanup() {
    echo "[$(date '+%F %T')] Stopping 4P+2xEP32 workers..."
    touch "$RUN/p1/stop" "$RUN/p2/stop" "$RUN/p3/stop" "$RUN/p4/stop" "$RUN/decode0/stop" "$RUN/decode1/stop" "$RUN/control/stop-all"
    sleep 10
    kill "$P1_PID" "$P2_PID" "$P3_PID" "$P4_PID" "$D0_PID" "$D1_PID" 2>/dev/null || true
    wait "$P1_PID" "$P2_PID" "$P3_PID" "$P4_PID" "$D0_PID" "$D1_PID" 2>/dev/null || true
}
trap cleanup EXIT

ROUTER_URL="http://${P4_IP}:${P2_ROUTER_PORT}"
READY=0
for i in $(seq 1 480); do
    for pid in "$P1_PID" "$P2_PID" "$P3_PID" "$P4_PID" "$D0_PID" "$D1_PID"; do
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
    if [[ "$STATUS" == "4,2" ]]; then
        echo "[$(date '+%F %T')] 4P+2xEP32 READY! Router reports 4 healthy prefill + 2 healthy decode (2xEP32)."
        READY=1
        break
    fi
    if (( i % 6 == 0 )); then
        echo "[$(date '+%F %T')] Waiting for 4P+2xEP32 ready (iter=$i/480, healthy_p,d=$STATUS)..."
    fi
    sleep 10
done

if [[ "$READY" -ne 1 ]]; then
    echo "[$(date '+%F %T')] ERROR: Timed out waiting for 4P+2xEP32 ready."
    exit 1
fi

echo "[$(date '+%F %T')] Starting 4P+2xEP32 Decode 5s NPU hardware telemetry..."
if [[ -f "$ROOT/scripts/telemetry/npu_telemetry_collector.py" ]]; then
    srun --overlap --nodes=4 --ntasks=4 --ntasks-per-node=1 --nodelist="$D_ALL_LIST" \
        bash -c '/usr/bin/python3 "'"$ROOT"'/scripts/telemetry/npu_telemetry_collector.py" --out "'"$RUN"'/bench/hardware_metrics_$(hostname -s).jsonl" --interval 5 --stop-file "'"$RUN"'/control/stop-all"' \
        > "$RUN/bench/telemetry.log" 2>&1 &
fi

echo "[$(date '+%F %T')] Starting 4P+2xEP32 benchmark suite ($GROUP_NAME)..."
SUITE_ARGS=(
    --router "$ROUTER_URL"
    --p1 "http://${P1_IP}:${SERVICE_PORT}"
    --p2 "http://${P2_IP}:${SERVICE_PORT}"
    --decode "http://${D0_IP}:${SERVICE_PORT}"
    --extra-endpoints "p3=http://${P3_IP}:${SERVICE_PORT},p4=http://${P4_IP}:${SERVICE_PORT},decode1=http://${D2_IP}:${SERVICE_PORT}"
    --workload "$ROOT/workloads/agentx-32k-selected-5plays.jsonl"
    --out-dir "$RUN/bench"
    --group "$GROUP_NAME"
    --anchors-spec "$ANCHORS_SPEC"
)
if [[ -n "${AGENTX_MAX_DURATION_S:-}" ]]; then
    SUITE_ARGS+=(--agentx-max-duration-s "$AGENTX_MAX_DURATION_S")
fi
if [[ -n "${AGENTX_MAX_WORKERS:-}" ]]; then
    SUITE_ARGS+=(--agentx-max-workers "$AGENTX_MAX_WORKERS")
fi
if [[ -n "${SKIP_ANCHORS_FLAG:-}" ]]; then
    SUITE_ARGS+=($SKIP_ANCHORS_FLAG)
fi
if [[ "${SKIP_AGENTX_FLAG-__UNSET__}" == "__UNSET__" ]]; then
    SUITE_ARGS+=(--skip-agentx)
elif [[ -n "$SKIP_AGENTX_FLAG" ]]; then
    SUITE_ARGS+=($SKIP_AGENTX_FLAG)
fi
if [[ -n "${SUITE_EXTRA_ARGS:-}" ]]; then
    SUITE_ARGS+=(${SUITE_EXTRA_ARGS})
fi
/usr/bin/python3 "$ROOT/scripts/bench/run_2p2d_suite.py" "${SUITE_ARGS[@]}" > "$RUN/bench/suite.log" 2>&1
RC=$?
echo "[$(date '+%F %T')] Benchmark suite finished with exit code $RC"
exit $RC
