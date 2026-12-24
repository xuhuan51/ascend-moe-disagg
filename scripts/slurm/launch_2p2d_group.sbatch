#!/bin/bash
#SBATCH --partition=npu
#SBATCH --job-name=glm53-2p2d-bench
#SBATCH --nodes=4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=npu:8
#SBATCH --exclude=npu02
#SBATCH --time=06:00:00
#SBATCH --mem=850G
#SBATCH --output=runs/launch_driver/bench-%j.log

set -uo pipefail

GROUP_NAME="${GROUP_NAME:-C_ep32_dpa_on}"
DPA_FLAG="${DPA_FLAG:-1}"
DECODE_DP="${DECODE_DP:-2}"
DECODE_EP="${DECODE_EP:-32}"
DECODE_TP="${DECODE_TP:-32}"

ROOT="${WORKDIR:-/workspace/ascend-moe-disagg}"
TS=$(date +%Y%m%dT%H%M)
RUN="$ROOT/runs/${TS}_${GROUP_NAME}_job${SLURM_JOB_ID}"

mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
if [[ "${#NODES[@]}" -ne 4 ]]; then
    echo "ERROR: Expected 4 nodes, got ${#NODES[@]}: ${NODES[*]}"
    exit 1
fi
P1_NODE="${NODES[0]}"
P2_NODE="${NODES[1]}"
D0_NODE="${NODES[2]}"
D1_NODE="${NODES[3]}"

resolve_ip() {
    getent ahostsv4 "$1" | awk 'NR==1 {print $1}'
}
P1_IP=$(resolve_ip "$P1_NODE")
P2_IP=$(resolve_ip "$P2_NODE")
D0_IP=$(resolve_ip "$D0_NODE")
D1_IP=$(resolve_ip "$D1_NODE")

export WORK="$ROOT"
export MODEL="${MODEL_PATH:-/models/GLM-5.3-w8a8}"
export P1_IP="$P1_IP"
export PF_IP="$P1_IP"
export P2_IP="$P2_IP"
export DC_IP="$D0_IP"
PORT_OFF=$((SLURM_JOB_ID % 1000))
export STORE_URL="tcp://${P1_IP}:$((36000 + PORT_OFF))"
export SERVICE_PORT=$((24000 + PORT_OFF))
export BOOT_PORT=$((28000 + PORT_OFF))
export ROUTER_PORT=$((31000 + PORT_OFF))
export P2_ROUTER_PORT=$((33000 + PORT_OFF))
export P2_PROMETHEUS_PORT=$((32000 + PORT_OFF))
export P2_ROUTER_POLICY="${P2_ROUTER_POLICY:-round_robin}"

export PD_EP_SIZE=16
export PD_DECODE_EP="$DECODE_EP"
export PD_KEEP_ALIVE=1
export PD_DECODE_NODES=2
export PD_DECODE_TP="$DECODE_TP"
export PD_DECODE_DP="$DECODE_DP"
export PD_DECODE_MOE_DP=1
export PD_DPA="$DPA_FLAG"
export SPEC_ALGO="${SPEC_ALGO:-}"
export SPEC_NUM_STEPS="${SPEC_NUM_STEPS:-}"
export SPEC_EAGLE_TOPK="${SPEC_EAGLE_TOPK:-}"
export SPEC_NUM_DRAFT_TOKENS="${SPEC_NUM_DRAFT_TOKENS:-}"
if [[ -n "$SPEC_ALGO" ]]; then
    export PD_CONTEXT_LENGTH="${PD_CONTEXT_LENGTH:-33024}"
else
    export PD_CONTEXT_LENGTH="${PD_CONTEXT_LENGTH:-32768}"
fi
export PD_SKIP_GATE_SMOKE=1
export PD_BOOTSTRAP_TIMEOUT=1800
export PD_WAITING_TIMEOUT=1800
export PD_MAX_TOTAL_TOKENS="${PREFILL_MAX_TOTAL_TOKENS:-40960}"
export PD_MAX_RUNNING_REQUESTS="${PREFILL_MAX_RUNNING_REQUESTS:-16}"
export PREFILL_MEM_FRACTION="${PREFILL_MEM_FRACTION:-0.90}"
export ASCEND_MF_TRANSFER_PROTOCOL="${ASCEND_MF_TRANSFER_PROTOCOL:-sdma}"
export DECODE_ENABLE_GRAPH="${DECODE_ENABLE_GRAPH:-1}"
export DECODE_GRAPH_MAX_BS="${DECODE_GRAPH_MAX_BS:-64}"
export DECODE_GRAPH_BS_LIST="${DECODE_GRAPH_BS_LIST:-16,32,64}"
export DECODE_MEM_FRACTION="${DECODE_MEM_FRACTION:-0.90}"
export DECODE_MAX_TOTAL_TOKENS="${DECODE_MAX_TOTAL_TOKENS:-131072}"
export DECODE_MAX_RUNNING_REQUESTS="${DECODE_MAX_RUNNING_REQUESTS:-128}"
export DECODE_EXPERT_RECORDER_MODE="${DECODE_EXPERT_RECORDER_MODE:-}"
export DECODE_EXPERT_BALANCEDNESS_MODE="${DECODE_EXPERT_BALANCEDNESS_MODE:-off}"
export RUN_POST_PROBES="${RUN_POST_PROBES:-1}"
export NNODES=2
export TP_SIZE="$DECODE_TP"
export DP_SIZE="$DECODE_DP"
export DPA="$DPA_FLAG"
export DIST_INIT_ADDR="${D0_IP}:$((37000 + PORT_OFF))"

mkdir -p "$RUN/control" "$RUN/meta" "$RUN/p1/logs" "$RUN/p2/logs" "$RUN/decode/logs" "$RUN/bench"
cat <<CFG > "$RUN/meta/config.json"
{
  "job_id": "${SLURM_JOB_ID}",
  "group": "${GROUP_NAME}",
  "p1_node": "${P1_NODE}", "p1_ip": "${P1_IP}",
  "p2_node": "${P2_NODE}", "p2_ip": "${P2_IP}",
  "d0_node": "${D0_NODE}", "d0_ip": "${D0_IP}",
  "d1_node": "${D1_NODE}", "d1_ip": "${D1_IP}",
  "decode_tp": ${DECODE_TP}, "decode_dp": ${DECODE_DP}, "decode_ep": ${DECODE_EP}, "dpa": ${DPA_FLAG},
  "decode_enable_graph": ${DECODE_ENABLE_GRAPH}, "decode_graph_max_bs": ${DECODE_GRAPH_MAX_BS},
  "decode_graph_bs_list": "${DECODE_GRAPH_BS_LIST}", "decode_mem_fraction": ${DECODE_MEM_FRACTION},
  "context_length": ${PD_CONTEXT_LENGTH}, "prefill_max_total_tokens": ${PD_MAX_TOTAL_TOKENS},
  "prefill_max_running_requests": ${PD_MAX_RUNNING_REQUESTS},
  "decode_max_total_tokens": ${DECODE_MAX_TOTAL_TOKENS},
  "decode_max_running_requests": ${DECODE_MAX_RUNNING_REQUESTS},
  "router_url": "http://${P2_IP}:${P2_ROUTER_PORT}"
}
CFG

touch "$RUN/p1/decode-ready"

echo "[$(date '+%F %T')] Launching 2P2D ($GROUP_NAME) on P1=$P1_NODE($P1_IP) P2=$P2_NODE($P2_IP) D=$D0_NODE($D0_IP),$D1_NODE($D1_IP)"

srun --nodes=1 --ntasks=1 --cpus-per-task=128 --nodelist="$P1_NODE" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/p1" /usr/bin/python3 "$ROOT/scripts/gate/run_prefill_node_npu03.py" \
    > "$RUN/p1/srun.log" 2>&1 &
P1_PID=$!

srun --nodes=1 --ntasks=1 --cpus-per-task=128 --nodelist="$P2_NODE" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/p2" /usr/bin/python3 "$ROOT/scripts/gate/run_prefill2_node_npu03.py" \
    > "$RUN/p2/srun.log" 2>&1 &
P2_PID=$!

srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpus-per-task=128 --nodelist="${D0_NODE},${D1_NODE}" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/decode" PD_EP_SIZE="$DECODE_EP" PD_MAX_TOTAL_TOKENS="${DECODE_MAX_TOTAL_TOKENS}" PD_MAX_RUNNING_REQUESTS="${DECODE_MAX_RUNNING_REQUESTS}" \
    /usr/bin/python3 "$ROOT/scripts/gate/run_decode_group_node.py" \
    > "$RUN/decode/srun.log" 2>&1 &
D_PID=$!

cleanup() {
    echo "[$(date '+%F %T')] Stopping 2P2D workers..."
    touch "$RUN/p1/stop" "$RUN/p2/stop" "$RUN/decode/stop" "$RUN/control/stop-all"
    sleep 10
    kill "$P1_PID" "$P2_PID" "$D_PID" 2>/dev/null || true
    wait "$P1_PID" "$P2_PID" "$D_PID" 2>/dev/null || true
}
trap cleanup EXIT

ROUTER_URL="http://${P2_IP}:${P2_ROUTER_PORT}"
READY=0
for i in $(seq 1 480); do
    if ! kill -0 "$P1_PID" 2>/dev/null || ! kill -0 "$P2_PID" 2>/dev/null || ! kill -0 "$D_PID" 2>/dev/null; then
        echo "[$(date '+%F %T')] ERROR: A worker srun exited prematurely!"
        exit 1
    fi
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
    if [[ "$STATUS" == "2,1" ]]; then
        echo "[$(date '+%F %T')] 2P2D READY! Router reports 2 healthy prefill + 1 healthy decode."
        READY=1
        break
    fi
    if (( i % 6 == 0 )); then
        echo "[$(date '+%F %T')] Waiting for 2P2D ready (iter=$i/480, healthy_p,d=$STATUS)..."
    fi
    sleep 10
done

if [[ "$READY" -ne 1 ]]; then
    echo "[$(date '+%F %T')] ERROR: Timed out waiting for 2P2D ready."
    exit 1
fi

echo "[$(date '+%F %T')] Starting Decode 5s NPU hardware telemetry..."
if [[ -f "$ROOT/scripts/telemetry/npu_telemetry_collector.py" ]]; then
    srun --overlap --nodes=2 --ntasks=2 --ntasks-per-node=1 --nodelist="${D0_NODE},${D1_NODE}" \
        bash -c '/usr/bin/python3 "'"$ROOT"'/scripts/telemetry/npu_telemetry_collector.py" --out "'"$RUN"'/bench/hardware_metrics_$(hostname -s).jsonl" --interval 5 --stop-file "'"$RUN"'/control/stop-all"' \
        > "$RUN/bench/telemetry.log" 2>&1 &
fi

echo "[$(date '+%F %T')] Starting benchmark suite ($GROUP_NAME)..."
SUITE_ARGS=(
    --router "$ROUTER_URL"
    --p1 "http://${P1_IP}:${SERVICE_PORT}"
    --p2 "http://${P2_IP}:${SERVICE_PORT}"
    --decode "http://${D0_IP}:${SERVICE_PORT}"
    --workload "$ROOT/workloads/agentx-32k-selected-5plays.jsonl"
    --out-dir "$RUN/bench"
    --group "$GROUP_NAME"
    --agentx-max-duration-s "${AGENTX_MAX_DURATION_S:-7200}"
)
if [[ -n "${ANCHORS_SPEC:-}" ]]; then
    SUITE_ARGS+=(--anchors-spec "$ANCHORS_SPEC")
fi
if [[ -n "${AGENTX_MAX_WORKERS:-}" ]]; then
    SUITE_ARGS+=(--agentx-max-workers "$AGENTX_MAX_WORKERS")
fi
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
echo "[$(date '+%F %T')] Benchmark suite finished with exit code $RC"
if [[ "$RC" -eq 0 && "$RUN_POST_PROBES" == "1" ]]; then
    if [[ -f "$ROOT/scripts/telemetry/ep_balance_probe.py" ]]; then
        echo "[$(date '+%F %T')] Running independent EP balance probe window..."
        /usr/bin/python3 "$ROOT/scripts/telemetry/ep_balance_probe.py" \
            --router "$ROUTER_URL" --decode "http://${D0_IP}:${SERVICE_PORT}" \
            --workload "$ROOT/workloads/agentx-32k-selected-5plays.jsonl" \
            --num-requests 16 --concurrency 4 --max-tokens 64 \
            --out "$RUN/bench/ep_balance_probe.json" >> "$RUN/bench/suite.log" 2>&1 || true
    fi
    if [[ -f "$ROOT/scripts/telemetry/trace_probe.py" ]]; then
        echo "[$(date '+%F %T')] Running independent 8-step Decode trace probe window..."
        /usr/bin/python3 "$ROOT/scripts/telemetry/trace_probe.py" \
            --router "$ROUTER_URL" --decode "http://${D0_IP}:${SERVICE_PORT}" \
            --num-steps 8 --concurrency 4 \
            --out "$RUN/bench/trace_probe.json" >> "$RUN/bench/suite.log" 2>&1 || true
    fi
fi
exit $RC
