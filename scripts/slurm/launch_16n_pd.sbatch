#!/bin/bash
#SBATCH --partition=npu
#SBATCH --job-name=glm53-16n-pd
#SBATCH --nodes=16
#SBATCH --ntasks=16
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=npu:8
#SBATCH --exclude=npu02
#SBATCH --time=06:00:00
#SBATCH --mem=850G
#SBATCH --output=runs/launch_driver/bench-%j.log

set -uo pipefail
ulimit -n 65536 2>/dev/null || true

GROUP_NAME="${GROUP_NAME:-H1_16n_rr}"
P_COUNT="${P_COUNT:-8}"
D_GROUP_COUNT="${D_GROUP_COUNT:-4}"
DECODE_NODES_PER_GROUP="${DECODE_NODES_PER_GROUP:-2}"
DPA_FLAG="${DPA_FLAG:-1}"
DECODE_DP="${DECODE_DP:-$DECODE_NODES_PER_GROUP}"
DECODE_TP="${DECODE_TP:-$((DECODE_NODES_PER_GROUP * 16))}"
DECODE_EP="${DECODE_EP:-$((DECODE_NODES_PER_GROUP * 16))}"

TOTAL_D_NODES=$((D_GROUP_COUNT * DECODE_NODES_PER_GROUP))
if (( P_COUNT < 2 || D_GROUP_COUNT < 1 || P_COUNT + TOTAL_D_NODES != 16 )); then
    echo "ERROR: Invalid 16-node split P_COUNT=$P_COUNT D_GROUP_COUNT=$D_GROUP_COUNT DECODE_NODES_PER_GROUP=$DECODE_NODES_PER_GROUP"
    exit 1
fi

ROOT="${WORKDIR:-/workspace/ascend-moe-disagg}"
TS=$(date +%Y%m%dT%H%M)
RUN="$ROOT/runs/${TS}_${GROUP_NAME}_job${SLURM_JOB_ID}"

mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
if [[ "${#NODES[@]}" -ne 16 ]]; then
    echo "ERROR: Expected 16 nodes, got ${#NODES[@]}: ${NODES[*]}"
    exit 1
fi

resolve_ip() {
    getent ahostsv4 "$1" | awk 'NR==1 {print $1}'
}

P_NODES=("${NODES[@]:0:$P_COUNT}")
P_IPS=()
for n in "${P_NODES[@]}"; do
    P_IPS+=("$(resolve_ip "$n")")
done

D_ALL_NODES=("${NODES[@]:$P_COUNT:$TOTAL_D_NODES}")
D_ALL_IPS=()
for n in "${D_ALL_NODES[@]}"; do
    D_ALL_IPS+=("$(resolve_ip "$n")")
done

D_GROUP_LISTS=()
D_MASTER_IPS=()
for ((g = 0; g < D_GROUP_COUNT; g++)); do
    off=$((g * DECODE_NODES_PER_GROUP))
    grp=("${D_ALL_NODES[@]:$off:$DECODE_NODES_PER_GROUP}")
    D_GROUP_LISTS+=("$(IFS=,; echo "${grp[*]}")")
    D_MASTER_IPS+=("${D_ALL_IPS[$off]}")
done
D_ALL_LIST=$(IFS=,; echo "${D_ALL_NODES[*]}")

P1_IP="${P_IPS[0]}"
P_LAST_NODE="${P_NODES[$((P_COUNT - 1))]}"
P_LAST_IP="${P_IPS[$((P_COUNT - 1))]}"
D0_IP="${D_MASTER_IPS[0]}"

export WORK="$ROOT"
export MODEL="${MODEL_PATH:-/models/GLM-5.3-w8a8}"
export P1_IP="$P1_IP"
export PF_IP="$P1_IP"
export PREFILL_IPS="$(IFS=,; echo "${P_IPS[*]}")"
export DECODE_IPS="$(IFS=,; echo "${D_MASTER_IPS[*]}")"
export DC_IP="$D0_IP"

PORT_OFF=$((SLURM_JOB_ID % 1000))
export STORE_URL="tcp://${P1_IP}:$((30000 + PORT_OFF))"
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
export PD_DECODE_NODES="$DECODE_NODES_PER_GROUP"
export PD_DECODE_TP="$DECODE_TP"
export PD_DECODE_DP="$DECODE_DP"
export PD_DECODE_MOE_DP=1
export PD_SKIP_GATE_SMOKE=1
export PD_BOOTSTRAP_TIMEOUT=1800
export PD_WAITING_TIMEOUT=1800
export PD_DPA="$DPA_FLAG"
export SPEC_ALGO="${SPEC_ALGO:-}"
export SPEC_NUM_STEPS="${SPEC_NUM_STEPS:-}"
export SPEC_EAGLE_TOPK="${SPEC_EAGLE_TOPK:-}"
export SPEC_NUM_DRAFT_TOKENS="${SPEC_NUM_DRAFT_TOKENS:-}"
if [[ -n "$SPEC_ALGO" ]]; then
    export PD_CONTEXT_LENGTH="${PD_CONTEXT_LENGTH:-33024}"
    export PD_MAX_TOTAL_TOKENS="${PREFILL_MAX_TOTAL_TOKENS:-34816}"
    export PREFILL_MEM_FRACTION="${PREFILL_MEM_FRACTION:-0.88}"
    DEFAULT_DECODE_TOKENS=$((114688 * DECODE_NODES_PER_GROUP / 2))
else
    export PD_CONTEXT_LENGTH="${PD_CONTEXT_LENGTH:-32768}"
    export PD_MAX_TOTAL_TOKENS="${PREFILL_MAX_TOTAL_TOKENS:-40960}"
    export PREFILL_MEM_FRACTION="${PREFILL_MEM_FRACTION:-0.90}"
    DEFAULT_DECODE_TOKENS=$((131072 * DECODE_NODES_PER_GROUP / 2))
fi
DEFAULT_MAX_REQS=$((64 * DECODE_DP))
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
export DECODE_MAX_TOTAL_TOKENS="${DECODE_MAX_TOTAL_TOKENS:-$DEFAULT_DECODE_TOKENS}"
export DECODE_MAX_RUNNING_REQUESTS="${DECODE_MAX_RUNNING_REQUESTS:-$DEFAULT_MAX_REQS}"
export NNODES="$DECODE_NODES_PER_GROUP"
export TP_SIZE="$DECODE_TP"
export DP_SIZE="$DECODE_DP"
export DPA="$DPA_FLAG"

DEFAULT_ANCHORS="A1_8k1k:8192:1024:64:64;A1_8k1k:8192:1024:128:128;A1_8k1k:8192:1024:256:256;A4_16k1k:16384:1024:128:128;A5_4k4k:4096:4096:128:128"
ANCHORS_SPEC="${ANCHORS_SPEC:-$DEFAULT_ANCHORS}"

mkdir -p "$RUN/control" "$RUN/meta" "$RUN/bench"
for ((p = 1; p <= P_COUNT; p++)); do
    mkdir -p "$RUN/p${p}/logs"
done
for ((g = 0; g < D_GROUP_COUNT; g++)); do
    mkdir -p "$RUN/decode${g}/logs"
done

ROUTER_URL="http://${P_LAST_IP}:${P2_ROUTER_PORT}"

/usr/bin/python3 - <<PYCFG
import json
cfg = {
    "job_id": "${SLURM_JOB_ID}",
    "group": "${GROUP_NAME}",
    "topology": f"${P_COUNT}P + ${D_GROUP_COUNT}xEP${DECODE_EP}",
    "prefill_nodes": "${P_NODES[*]}".split(),
    "prefill_ips": "${P_IPS[*]}".split(),
    "decode_nodes": "${D_ALL_NODES[*]}".split(),
    "decode_ips": "${D_MASTER_IPS[*]}".split(),
    "decode_groups": [g.split(",") for g in "${D_GROUP_LISTS[*]}".split()],
    "decode_tp": ${DECODE_TP},
    "decode_dp": ${DECODE_DP},
    "decode_ep": ${DECODE_EP},
    "dpa": ${DPA_FLAG},
    "decode_enable_graph": ${DECODE_ENABLE_GRAPH},
    "decode_graph_max_bs": ${DECODE_GRAPH_MAX_BS},
    "decode_graph_bs_list": "${DECODE_GRAPH_BS_LIST}",
    "decode_mem_fraction": ${DECODE_MEM_FRACTION},
    "prefill_enable_radix_cache": ${PREFILL_ENABLE_RADIX_CACHE},
    "router_policy": "${P2_ROUTER_POLICY}",
    "router_prefill_policy": "${P2_ROUTER_PREFILL_POLICY}",
    "router_decode_policy": "${P2_ROUTER_DECODE_POLICY}",
    "spec_algo": "${SPEC_ALGO}",
    "spec_num_steps": "${SPEC_NUM_STEPS}",
    "spec_eagle_topk": "${SPEC_EAGLE_TOPK}",
    "spec_num_draft_tokens": "${SPEC_NUM_DRAFT_TOKENS}",
    "context_length": ${PD_CONTEXT_LENGTH},
    "decode_max_total_tokens_per_group": ${DECODE_MAX_TOTAL_TOKENS},
    "decode_max_running_requests_per_group": ${DECODE_MAX_RUNNING_REQUESTS},
    "router_url": "${ROUTER_URL}",
}
open("${RUN}/meta/config.json", "w", encoding="utf-8").write(json.dumps(cfg, indent=2) + "\n")
PYCFG

echo "[$(date '+%F %T')] Launching 16N PD ($GROUP_NAME: ${P_COUNT}P + ${D_GROUP_COUNT}xEP${DECODE_EP}, SPEC=${SPEC_ALGO:-none}, RADIX=${PREFILL_ENABLE_RADIX_CACHE}) P=${P_NODES[*]} D=${D_ALL_LIST}"

WORKER_PIDS=()
STOP_DIRS=()

# P1: owns Ascend Config Store
srun --nodes=1 --ntasks=1 --cpus-per-task=128 --nodelist="${P_NODES[0]}" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/p1" PREFILL_RANK=0 PD_SKIP_ASCEND_STORE_CREATE=0 LAUNCH_ROUTER=0 \
    /usr/bin/python3 "$ROOT/scripts/gate/run_prefill_multi_node.py" \
    > "$RUN/p1/srun.log" 2>&1 &
WORKER_PIDS+=($!)
STOP_DIRS+=("$RUN/p1")

sleep 3

# P2..PN (last P launches shared Router)
for ((idx = 1; idx < P_COUNT; idx++)); do
    pnum=$((idx + 1))
    is_router=0
    if (( idx == P_COUNT - 1 )); then
        is_router=1
    fi
    srun --nodes=1 --ntasks=1 --cpus-per-task=128 --nodelist="${P_NODES[$idx]}" --gres=npu:8 --export=ALL \
        env RUN_DIR="$RUN/p${pnum}" PREFILL_RANK="$idx" PD_SKIP_ASCEND_STORE_CREATE=1 LAUNCH_ROUTER="$is_router" \
        /usr/bin/python3 "$ROOT/scripts/gate/run_prefill_multi_node.py" \
        > "$RUN/p${pnum}/srun.log" 2>&1 &
    WORKER_PIDS+=($!)
    STOP_DIRS+=("$RUN/p${pnum}")
done

# Decode groups 0..D_GROUP_COUNT-1 (keep dist_port below Linux ephemeral range 32768..60999)
DIST_PORT_BASES=(25000 26000 27000 29000 22000 23000)
if (( D_GROUP_COUNT > ${#DIST_PORT_BASES[@]} )); then
    echo "ERROR: D_GROUP_COUNT=$D_GROUP_COUNT exceeds DIST_PORT_BASES capacity (${#DIST_PORT_BASES[@]})"
    exit 1
fi
for ((g = 0; g < D_GROUP_COUNT; g++)); do
    dist_port=$((DIST_PORT_BASES[g] + PORT_OFF))
    mip="${D_MASTER_IPS[$g]}"
    srun --nodes="$DECODE_NODES_PER_GROUP" --ntasks="$DECODE_NODES_PER_GROUP" --ntasks-per-node=1 --cpus-per-task=128 --nodelist="${D_GROUP_LISTS[$g]}" --gres=npu:8 --export=ALL \
        env RUN_DIR="$RUN/decode${g}" DECODE_GROUP_RANK="$g" DC_IP="$mip" DIST_INIT_ADDR="${mip}:${dist_port}" \
        PD_EP_SIZE="$DECODE_EP" PD_MAX_TOTAL_TOKENS="$DECODE_MAX_TOTAL_TOKENS" PD_MAX_RUNNING_REQUESTS="$DECODE_MAX_RUNNING_REQUESTS" \
        /usr/bin/python3 "$ROOT/scripts/gate/run_decode_group_node.py" \
        > "$RUN/decode${g}/srun.log" 2>&1 &
    WORKER_PIDS+=($!)
    STOP_DIRS+=("$RUN/decode${g}")
done

cleanup() {
    echo "[$(date '+%F %T')] Stopping 16N PD workers..."
    for d in "${STOP_DIRS[@]}"; do
        touch "$d/stop"
    done
    touch "$RUN/control/stop-all"
    sleep 10
    kill "${WORKER_PIDS[@]}" 2>/dev/null || true
    wait "${WORKER_PIDS[@]}" 2>/dev/null || true
}
trap cleanup EXIT

EXPECTED_STATUS="${P_COUNT},${D_GROUP_COUNT}"
READY=0
for i in $(seq 1 480); do
    for pid in "${WORKER_PIDS[@]}"; do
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
    if [[ "$STATUS" == "$EXPECTED_STATUS" ]]; then
        echo "[$(date '+%F %T')] 16N PD READY! Router reports $STATUS healthy workers."
        READY=1
        break
    fi
    if (( i % 6 == 0 )); then
        echo "[$(date '+%F %T')] Waiting for 16N PD ready (iter=$i/480, healthy_p,d=$STATUS, target=$EXPECTED_STATUS)..."
    fi
    sleep 10
done

if [[ "$READY" -ne 1 ]]; then
    echo "[$(date '+%F %T')] ERROR: Timed out waiting for 16N PD ready."
    exit 1
fi

echo "[$(date '+%F %T')] Starting 16N Decode 5s NPU hardware telemetry..."
if [[ -f "$ROOT/scripts/telemetry/npu_telemetry_collector.py" ]]; then
    srun --overlap --nodes="$TOTAL_D_NODES" --ntasks="$TOTAL_D_NODES" --ntasks-per-node=1 --nodelist="$D_ALL_LIST" \
        bash -c '/usr/bin/python3 "'"$ROOT"'/scripts/telemetry/npu_telemetry_collector.py" --out "'"$RUN"'/bench/hardware_metrics_$(hostname -s).jsonl" --interval 5 --stop-file "'"$RUN"'/control/stop-all"' \
        > "$RUN/bench/telemetry.log" 2>&1 &
fi

EXTRA_EPS=()
for ((idx = 2; idx < P_COUNT; idx++)); do
    EXTRA_EPS+=("p$((idx + 1))=http://${P_IPS[$idx]}:${SERVICE_PORT}")
done
for ((g = 1; g < D_GROUP_COUNT; g++)); do
    EXTRA_EPS+=("decode${g}=http://${D_MASTER_IPS[$g]}:${SERVICE_PORT}")
done
EXTRA_EP_STR=$(IFS=,; echo "${EXTRA_EPS[*]}")

echo "[$(date '+%F %T')] Starting 16N PD benchmark suite ($GROUP_NAME)..."
SUITE_ARGS=(
    --router "$ROUTER_URL"
    --p1 "http://${P_IPS[0]}:${SERVICE_PORT}"
    --p2 "http://${P_IPS[1]}:${SERVICE_PORT}"
    --decode "http://${D_MASTER_IPS[0]}:${SERVICE_PORT}"
    --extra-endpoints "$EXTRA_EP_STR"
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
