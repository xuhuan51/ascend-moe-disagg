#!/bin/bash
#SBATCH --partition=npu
#SBATCH --job-name=glm53-4p4d-ep64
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

GROUP_NAME="${GROUP_NAME:-F_4p4d_ep64_dpa_on}"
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
export PD_DECODE_NODES=4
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
    # MTP NextN reserves speculative_num_draft_tokens inside context_len (+256 headroom prevents 32K boundary rejects)
    # and adds ~1.11 GB weights + draft KV on Prefill; reserve extra HBM headroom for indexer & SDMA
    export PD_CONTEXT_LENGTH="${PD_CONTEXT_LENGTH:-33024}"
    export PD_MAX_TOTAL_TOKENS="${PREFILL_MAX_TOTAL_TOKENS:-24576}"
    export PREFILL_MEM_FRACTION="${PREFILL_MEM_FRACTION:-0.86}"
else
    export PD_CONTEXT_LENGTH="${PD_CONTEXT_LENGTH:-32768}"
    export PD_MAX_TOTAL_TOKENS="${PREFILL_MAX_TOTAL_TOKENS:-40960}"
    export PREFILL_MEM_FRACTION="${PREFILL_MEM_FRACTION:-0.90}"
fi
export PD_MAX_RUNNING_REQUESTS="${PREFILL_MAX_RUNNING_REQUESTS:-16}"
export ASCEND_MF_TRANSFER_PROTOCOL="${ASCEND_MF_TRANSFER_PROTOCOL:-sdma}"
export DECODE_ENABLE_GRAPH="${DECODE_ENABLE_GRAPH:-1}"
export DECODE_GRAPH_MAX_BS="${DECODE_GRAPH_MAX_BS:-64}"
export DECODE_GRAPH_BS_LIST="${DECODE_GRAPH_BS_LIST:-16,32,64}"
export DECODE_MEM_FRACTION="${DECODE_MEM_FRACTION:-0.90}"
export DECODE_EXPERT_RECORDER_MODE="${DECODE_EXPERT_RECORDER_MODE:-}"
export DECODE_EXPERT_RECORDER_BUFFER_SIZE="${DECODE_EXPERT_RECORDER_BUFFER_SIZE:-}"
export DECODE_EXPERT_BALANCEDNESS_MODE="${DECODE_EXPERT_BALANCEDNESS_MODE:-off}"
export DECODE_ENABLE_EPLB="${DECODE_ENABLE_EPLB:-0}"
export DECODE_EP_REDUNDANT_EXPERTS="${DECODE_EP_REDUNDANT_EXPERTS:-}"
export DECODE_EPLB_REBALANCE_ITERS="${DECODE_EPLB_REBALANCE_ITERS:-}"
export DECODE_EPLB_ALGORITHM="${DECODE_EPLB_ALGORITHM:-}"
export DECODE_INIT_EXPERT_LOCATION="${DECODE_INIT_EXPERT_LOCATION:-}"
export PREFILL_ENABLE_HICACHE="${PREFILL_ENABLE_HICACHE:-0}"
export PREFILL_HICACHE_RATIO="${PREFILL_HICACHE_RATIO:-}"
export PREFILL_HICACHE_IO_BACKEND="${PREFILL_HICACHE_IO_BACKEND:-}"
export PREFILL_HICACHE_WRITE_POLICY="${PREFILL_HICACHE_WRITE_POLICY:-}"
export PREFILL_HICACHE_MLA_TP_DEDUP="${PREFILL_HICACHE_MLA_TP_DEDUP:-0}"
export PREFILL_HICACHE_MLA_BCAST_CHUNK_PAGES="${PREFILL_HICACHE_MLA_BCAST_CHUNK_PAGES:-16}"
export P2_ROUTER_CACHE_THRESHOLD="${P2_ROUTER_CACHE_THRESHOLD:-}"
export P2_ROUTER_BALANCE_ABS_THRESHOLD="${P2_ROUTER_BALANCE_ABS_THRESHOLD:-}"
export P2_ROUTER_BALANCE_REL_THRESHOLD="${P2_ROUTER_BALANCE_REL_THRESHOLD:-}"
export P2_ROUTER_DISABLE_CB="${P2_ROUTER_DISABLE_CB:-0}"
export RUN_POST_PROBES="${RUN_POST_PROBES:-0}"
export NNODES=4
export TP_SIZE="$DECODE_TP"
export DP_SIZE="$DECODE_DP"
export DPA="$DPA_FLAG"
export DIST_INIT_ADDR="${D0_IP}:$((37000 + PORT_OFF))"
DEFAULT_ANCHORS="A1_8k1k:8192:1024:1:3;A1_8k1k:8192:1024:8:16;A1_8k1k:8192:1024:16:32;A1_8k1k:8192:1024:32:64;A1_8k1k:8192:1024:64:64;A1_8k1k:8192:1024:128:128;A3_2k1k:2048:1024:64:64;A3_2k1k:2048:1024:128:128;A3_2k1k:2048:1024:192:192;A3_2k1k:2048:1024:256:256"
ANCHORS_SPEC="${ANCHORS_SPEC:-$DEFAULT_ANCHORS}"

mkdir -p "$RUN/control" "$RUN/meta" "$RUN/p1/logs" "$RUN/p2/logs" "$RUN/p3/logs" "$RUN/p4/logs" "$RUN/decode/logs" "$RUN/bench"
cat <<CFG > "$RUN/meta/config.json"
{
  "job_id": "${SLURM_JOB_ID}",
  "group": "${GROUP_NAME}",
  "prefill_nodes": ["${P1_NODE}", "${P2_NODE}", "${P3_NODE}", "${P4_NODE}"],
  "prefill_ips": ["${P1_IP}", "${P2_IP}", "${P3_IP}", "${P4_IP}"],
  "decode_nodes": ["${D0_NODE}", "${D1_NODE}", "${D2_NODE}", "${D3_NODE}"],
  "decode_ips": ["${D0_IP}", "${D1_IP}", "${D2_IP}", "${D3_IP}"],
  "decode_tp": ${DECODE_TP}, "decode_dp": ${DECODE_DP}, "decode_ep": ${DECODE_EP}, "dpa": ${DPA_FLAG},
  "decode_enable_graph": ${DECODE_ENABLE_GRAPH}, "decode_graph_max_bs": ${DECODE_GRAPH_MAX_BS},
  "decode_graph_bs_list": "${DECODE_GRAPH_BS_LIST}", "decode_mem_fraction": ${DECODE_MEM_FRACTION},
  "spec_algo": "${SPEC_ALGO}", "spec_num_steps": "${SPEC_NUM_STEPS}",
  "spec_eagle_topk": "${SPEC_EAGLE_TOPK}", "spec_num_draft_tokens": "${SPEC_NUM_DRAFT_TOKENS}",
  "enable_eplb": ${DECODE_ENABLE_EPLB}, "ep_num_redundant_experts": "${DECODE_EP_REDUNDANT_EXPERTS}",
  "eplb_rebalance_iters": "${DECODE_EPLB_REBALANCE_ITERS}", "prefill_enable_hicache": ${PREFILL_ENABLE_HICACHE},
  "context_length": ${PD_CONTEXT_LENGTH}, "decode_max_total_tokens": ${DECODE_MAX_TOTAL_TOKENS:-262144},
  "router_url": "http://${P4_IP}:${P2_ROUTER_PORT}"
}
CFG

echo "[$(date '+%F %T')] Launching 4P4D ($GROUP_NAME, SPEC=${SPEC_ALGO:-none}) on P=${P1_NODE},${P2_NODE},${P3_NODE},${P4_NODE} D=${D_LIST}"

# P1: owns Ascend Config Store
srun --nodes=1 --ntasks=1 --cpus-per-task=128 --nodelist="$P1_NODE" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/p1" PREFILL_RANK=0 PD_SKIP_ASCEND_STORE_CREATE=0 LAUNCH_ROUTER=0 \
    /usr/bin/python3 "$ROOT/scripts/gate/run_prefill_multi_node.py" \
    > "$RUN/p1/srun.log" 2>&1 &
P1_PID=$!

# Wait briefly so P1 binds config store cleanly before P2/P3/P4 start connecting
sleep 3

# P2 & P3: pure Prefill workers (skip config store creation)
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

# P4: Prefill worker + shared 4P1D Router
srun --nodes=1 --ntasks=1 --cpus-per-task=128 --nodelist="$P4_NODE" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/p4" PREFILL_RANK=3 PD_SKIP_ASCEND_STORE_CREATE=1 LAUNCH_ROUTER=1 \
    /usr/bin/python3 "$ROOT/scripts/gate/run_prefill_multi_node.py" \
    > "$RUN/p4/srun.log" 2>&1 &
P4_PID=$!

# 4-node Decode group (TP64/DP4/EP64 + DPA)
srun --nodes=4 --ntasks=4 --ntasks-per-node=1 --cpus-per-task=128 --nodelist="$D_LIST" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/decode" PD_EP_SIZE="$DECODE_EP" PD_MAX_TOTAL_TOKENS="${DECODE_MAX_TOTAL_TOKENS:-262144}" PD_MAX_RUNNING_REQUESTS="${DECODE_MAX_RUNNING_REQUESTS:-256}" \
    /usr/bin/python3 "$ROOT/scripts/gate/run_decode_group_node.py" \
    > "$RUN/decode/srun.log" 2>&1 &
D_PID=$!

cleanup() {
    echo "[$(date '+%F %T')] Stopping 4P4D workers..."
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
        echo "[$(date '+%F %T')] 4P4D READY! Router reports 4 healthy prefill + 1 healthy decode (EP64)."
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

echo "[$(date '+%F %T')] Starting 4P4D Decode 5s NPU hardware telemetry..."
if [[ -f "$ROOT/scripts/telemetry/npu_telemetry_collector.py" ]]; then
    srun --overlap --nodes=4 --ntasks=4 --ntasks-per-node=1 --nodelist="$D_LIST" \
        bash -c '/usr/bin/python3 "'"$ROOT"'/scripts/telemetry/npu_telemetry_collector.py" --out "'"$RUN"'/bench/hardware_metrics_$(hostname -s).jsonl" --interval 5 --stop-file "'"$RUN"'/control/stop-all"' \
        > "$RUN/bench/telemetry.log" 2>&1 &
fi

echo "[$(date '+%F %T')] Starting 4P4D benchmark suite ($GROUP_NAME)..."
SUITE_ARGS=(
    --router "$ROUTER_URL"
    --p1 "http://${P1_IP}:${SERVICE_PORT}"
    --p2 "http://${P2_IP}:${SERVICE_PORT}"
    --decode "http://${D0_IP}:${SERVICE_PORT}"
    --extra-endpoints "p3=http://${P3_IP}:${SERVICE_PORT},p4=http://${P4_IP}:${SERVICE_PORT}"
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
if [[ "${RECORD_EP_HOTSPOT:-0}" == "1" ]]; then
    echo "[$(date '+%F %T')] Starting L3 EP expert distribution recorder on Decode master..."
    curl -sS -X POST "http://${D0_IP}:${SERVICE_PORT}/start_expert_distribution_record" -H "Content-Type: application/json" -d '{}' > "$RUN/bench/ep_record_start.json" 2>&1 || true
fi
/usr/bin/python3 "$ROOT/scripts/bench/run_2p2d_suite.py" "${SUITE_ARGS[@]}" > "$RUN/bench/suite.log" 2>&1
RC=$?
if [[ "${RECORD_EP_HOTSPOT:-0}" == "1" ]]; then
    echo "[$(date '+%F %T')] Dumping and stopping L3 EP expert distribution recorder..."
    curl -sS -X POST "http://${D0_IP}:${SERVICE_PORT}/dump_expert_distribution_record" -H "Content-Type: application/json" -d '{}' > "$RUN/bench/ep_record_dump.json" 2>&1 || true
    curl -sS -X POST "http://${D0_IP}:${SERVICE_PORT}/stop_expert_distribution_record" -H "Content-Type: application/json" -d '{}' > "$RUN/bench/ep_record_stop.json" 2>&1 || true
fi
echo "[$(date '+%F %T')] Benchmark suite finished with exit code $RC"
exit $RC
