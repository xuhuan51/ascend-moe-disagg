#!/bin/bash
#SBATCH --partition=npu
#SBATCH --job-name=glm53-2p2d-A
#SBATCH --nodes=4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=npu:8
#SBATCH --exclude=npu02
#SBATCH --time=06:00:00
#SBATCH --mem=850G
#SBATCH --output=/nfs2/ustc/experiments/glm53-2p2d-ep32-dpa-agentx-20261221/runs/launch_driver/bench-%j.log

set -uo pipefail

GROUP_NAME="A_2x_ep16"
ROOT=/nfs2/ustc/experiments/glm53-2p2d-ep32-dpa-agentx-20261221
TS=$(date +%Y%m%dT%H%M)
RUN="$ROOT/runs/${TS}_${GROUP_NAME}_job${SLURM_JOB_ID}"

mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
if [[ "${#NODES[@]}" -ne 4 ]]; then
    echo "ERROR: Expected 4 nodes, got ${#NODES[@]}: ${NODES[*]}"
    exit 1
fi
P1_NODE="${NODES[0]}"
P2_NODE="${NODES[1]}"
D1_NODE="${NODES[2]}"
D2_NODE="${NODES[3]}"

resolve_ip() {
    getent ahostsv4 "$1" | awk 'NR==1 {print $1}'
}
P1_IP=$(resolve_ip "$P1_NODE")
P2_IP=$(resolve_ip "$P2_NODE")
D1_IP=$(resolve_ip "$D1_NODE")
D2_IP=$(resolve_ip "$D2_NODE")

export WORK="$ROOT"
export MODEL=/nfs/models/GLM-5.3-w8a8
export P1_IP="$P1_IP"
export PF_IP="$P1_IP"
export P2_IP="$P2_IP"
export DC_IP="$D1_IP"
export DC2_IP="$D2_IP"
export STORE_URL="tcp://${P1_IP}:36464"
export SERVICE_PORT=24964
export BOOT_PORT=28964
export ROUTER_PORT=31966
export P2_ROUTER_PORT=31967
export P2_PROMETHEUS_PORT=32967
export P2_ROUTER_POLICY=round_robin

export PD_EP_SIZE=16
export PD_KEEP_ALIVE=1
export PD_CONTEXT_LENGTH=32768
export PD_SKIP_GATE_SMOKE=1
export PD_BOOTSTRAP_TIMEOUT=1800
export PD_WAITING_TIMEOUT=1800
export PD_MAX_TOTAL_TOKENS="${PD_MAX_TOTAL_TOKENS:-49152}"
export PD_MAX_RUNNING_REQUESTS=8
export DECODE_ENABLE_GRAPH="${DECODE_ENABLE_GRAPH:-1}"
export DECODE_GRAPH_MAX_BS="${DECODE_GRAPH_MAX_BS:-16}"
export DECODE_GRAPH_BS_LIST="${DECODE_GRAPH_BS_LIST:-16}"
export DECODE_MEM_FRACTION="${DECODE_MEM_FRACTION:-0.90}"
export DECODE_EXPERT_RECORDER_MODE="${DECODE_EXPERT_RECORDER_MODE:-}"
export DECODE_EXPERT_BALANCEDNESS_MODE="${DECODE_EXPERT_BALANCEDNESS_MODE:-off}"
export RUN_POST_PROBES="${RUN_POST_PROBES:-1}"

mkdir -p "$RUN/control" "$RUN/meta" "$RUN/p1/logs" "$RUN/p2/logs" "$RUN/d1/logs" "$RUN/d2/logs" "$RUN/bench"
cat <<CFG > "$RUN/meta/config.json"
{
  "job_id": "${SLURM_JOB_ID}",
  "group": "${GROUP_NAME}",
  "p1_node": "${P1_NODE}", "p1_ip": "${P1_IP}",
  "p2_node": "${P2_NODE}", "p2_ip": "${P2_IP}",
  "d1_node": "${D1_NODE}", "d1_ip": "${D1_IP}",
  "d2_node": "${D2_NODE}", "d2_ip": "${D2_IP}",
  "decode_mode": "2x_independent_TP16_EP16_DPA_off",
  "decode_enable_graph": ${DECODE_ENABLE_GRAPH}, "decode_graph_max_bs": ${DECODE_GRAPH_MAX_BS},
  "decode_graph_bs_list": "${DECODE_GRAPH_BS_LIST}", "decode_mem_fraction": ${DECODE_MEM_FRACTION},
  "context_length": ${PD_CONTEXT_LENGTH}, "max_total_tokens": ${PD_MAX_TOTAL_TOKENS},
  "router_url": "http://${P2_IP}:${P2_ROUTER_PORT}"
}
CFG

touch "$RUN/p1/decode-ready"
touch "$RUN/d1/decode-rank1-ready" "$RUN/d2/decode-rank1-ready"
echo "$D1_NODE" > "$RUN/d1/decode-node1-host.txt"
echo "$D2_NODE" > "$RUN/d2/decode-node1-host.txt"

echo "[$(date '+%F %T')] Launching Group A (2P + 2xEP16 D) on P1=$P1_NODE($P1_IP) P2=$P2_NODE($P2_IP) D1=$D1_NODE($D1_IP) D2=$D2_NODE($D2_IP)"

srun --nodes=1 --ntasks=1 --cpus-per-task=128 --nodelist="$P1_NODE" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/p1" /usr/bin/python3 "$ROOT/scripts/gate/run_prefill_node_npu03.py" \
    > "$RUN/p1/srun.log" 2>&1 &
P1_PID=$!

srun --nodes=1 --ntasks=1 --cpus-per-task=128 --nodelist="$P2_NODE" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/p2" /usr/bin/python3 "$ROOT/scripts/gate/run_prefill2_node_a.py" \
    > "$RUN/p2/srun.log" 2>&1 &
P2_PID=$!

srun --nodes=1 --ntasks=1 --cpus-per-task=128 --nodelist="$D1_NODE" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/d1" NNODES=1 TP_SIZE=16 DP_SIZE=1 DPA=0 PD_EP_SIZE=16 DIST_INIT_ADDR="${D1_IP}:37464" \
    /usr/bin/python3 "$ROOT/scripts/gate/run_decode_group_node.py" \
    > "$RUN/d1/srun.log" 2>&1 &
D1_PID=$!

srun --nodes=1 --ntasks=1 --cpus-per-task=128 --nodelist="$D2_NODE" --gres=npu:8 --export=ALL \
    env RUN_DIR="$RUN/d2" NNODES=1 TP_SIZE=16 DP_SIZE=1 DPA=0 PD_EP_SIZE=16 DIST_INIT_ADDR="${D2_IP}:37464" \
    /usr/bin/python3 "$ROOT/scripts/gate/run_decode_group_node.py" \
    > "$RUN/d2/srun.log" 2>&1 &
D2_PID=$!

cleanup() {
    echo "[$(date '+%F %T')] Stopping Group A 2P2D workers..."
    touch "$RUN/p1/stop" "$RUN/p2/stop" "$RUN/d1/stop" "$RUN/d2/stop" "$RUN/control/stop-all"
    sleep 10
    kill "$P1_PID" "$P2_PID" "$D1_PID" "$D2_PID" 2>/dev/null || true
    wait "$P1_PID" "$P2_PID" "$D1_PID" "$D2_PID" 2>/dev/null || true
}
trap cleanup EXIT

ROUTER_URL="http://${P2_IP}:${P2_ROUTER_PORT}"
READY=0
for i in $(seq 1 480); do
    if ! kill -0 "$P1_PID" 2>/dev/null || ! kill -0 "$P2_PID" 2>/dev/null || ! kill -0 "$D1_PID" 2>/dev/null || ! kill -0 "$D2_PID" 2>/dev/null; then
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
    if [[ "$STATUS" == "2,2" ]]; then
        echo "[$(date '+%F %T')] Group A 2P2D READY! Router reports 2 healthy prefill + 2 healthy decode."
        READY=1
        break
    fi
    if (( i % 6 == 0 )); then
        echo "[$(date '+%F %T')] Waiting for Group A 2P2D ready (iter=$i/480, healthy_p,d=$STATUS)..."
    fi
    sleep 10
done

if [[ "$READY" -ne 1 ]]; then
    echo "[$(date '+%F %T')] ERROR: Timed out waiting for Group A ready."
    exit 1
fi

echo "[$(date '+%F %T')] Starting Group A Decode 5s NPU hardware telemetry..."
if [[ -f "$ROOT/scripts/telemetry/npu_telemetry_collector.py" ]]; then
    srun --overlap --nodes=2 --ntasks=2 --ntasks-per-node=1 --nodelist="${D1_NODE},${D2_NODE}" \
        bash -c '/usr/bin/python3 "'"$ROOT"'/scripts/telemetry/npu_telemetry_collector.py" --out "'"$RUN"'/bench/hardware_metrics_$(hostname -s).jsonl" --interval 5 --stop-file "'"$RUN"'/control/stop-all"' \
        > "$RUN/bench/telemetry.log" 2>&1 &
fi

echo "[$(date '+%F %T')] Starting benchmark suite ($GROUP_NAME)..."
/usr/bin/python3 "$ROOT/scripts/run_2p2d_suite.py" \
    --router "$ROUTER_URL" \
    --p1 "http://${P1_IP}:${SERVICE_PORT}" \
    --p2 "http://${P2_IP}:${SERVICE_PORT}" \
    --decode "http://${D1_IP}:${SERVICE_PORT}" \
    --workload "$ROOT/workloads/agentx-32k-selected-5plays.jsonl" \
    --out-dir "$RUN/bench" \
    --group "$GROUP_NAME" \
    --agentx-max-duration-s 7200 \
    > "$RUN/bench/suite.log" 2>&1
RC=$?
echo "[$(date '+%F %T')] Group A benchmark suite finished with exit code $RC"
if [[ "$RC" -eq 0 && "$RUN_POST_PROBES" == "1" ]]; then
    if [[ -f "$ROOT/scripts/telemetry/ep_balance_probe.py" ]]; then
        echo "[$(date '+%F %T')] Running independent EP balance probe window..."
        /usr/bin/python3 "$ROOT/scripts/telemetry/ep_balance_probe.py" \
            --router "$ROUTER_URL" --decode "http://${D1_IP}:${SERVICE_PORT}" \
            --workload "$ROOT/workloads/agentx-32k-selected-5plays.jsonl" \
            --num-requests 16 --concurrency 4 --max-tokens 64 \
            --out "$RUN/bench/ep_balance_probe.json" >> "$RUN/bench/suite.log" 2>&1 || true
    fi
    if [[ -f "$ROOT/scripts/telemetry/trace_probe.py" ]]; then
        echo "[$(date '+%F %T')] Running independent 8-step Decode trace probe window..."
        /usr/bin/python3 "$ROOT/scripts/telemetry/trace_probe.py" \
            --router "$ROUTER_URL" --decode "http://${D1_IP}:${SERVICE_PORT}" \
            --num-steps 8 --concurrency 4 \
            --out "$RUN/bench/trace_probe.json" >> "$RUN/bench/suite.log" 2>&1 || true
    fi
fi
exit $RC
