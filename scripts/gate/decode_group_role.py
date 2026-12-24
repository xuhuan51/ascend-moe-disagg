import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

run = Path('/tmp/pd-study') / os.environ['RUN_BASENAME']
logs = run / 'logs'
rank = int(os.environ['NODE_RANK'])
host = os.environ['ROLE_IP']
port = os.environ['SERVICE_PORT']
endpoint = f'http://{host}:{port}'
opener = build_opener(ProxyHandler({}))
child = None
router_child = None


def write_json(name, value):
    final = run / name
    temp = final.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(final)


def get(url, timeout=3):
    request = Request(url)
    with opener.open(request, timeout=timeout) as response:
        return response.read().decode()


def check_child():
    if child is not None and child.poll() is not None:
        raise RuntimeError(f'SGLang process exited with {child.returncode}')
    if (run / 'failed').exists():
        raise RuntimeError('decode peer failed')


def wait_for(check, label, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        check_child()
        try:
            if check():
                return
        except (OSError, ValueError):
            pass
        time.sleep(2)
    raise TimeoutError(label)


pd_role = os.environ.get('PD_ROLE', 'decode').strip() or 'decode'
is_nonpd = (pd_role == 'nonpd')
deepep_mode = 'auto' if is_nonpd else 'low_latency'
command = [
    sys.executable, '-m', 'sglang.launch_server',
    '--model-path', '/mnt',
    '--served-model-name', 'glm53-ep32-gate',
    '--host', host,
    '--port', port,
    '--device', 'npu',
    '--attention-backend', 'ascend',
    '--quantization', 'modelslim',
    '--trust-remote-code',
    '--dtype', 'bfloat16',
    '--nnodes', os.environ['NNODES'],
    '--node-rank', str(rank),
    '--dist-init-addr', os.environ['DIST_INIT_ADDR'],
    '--tp-size', os.environ['TP_SIZE'],
    '--dp-size', os.environ['DP_SIZE'],
    '--moe-dp-size', '1',
    '--ep-size', os.environ['PD_EP_SIZE'],
    '--context-length', os.environ.get('PD_CONTEXT_LENGTH', '4096'),
    '--chunked-prefill-size', os.environ.get('PD_CHUNKED_PREFILL_SIZE', '4096'),
    '--max-running-requests', os.environ.get('PD_MAX_RUNNING_REQUESTS', '4'),
    '--max-total-tokens', os.environ.get('PD_MAX_TOTAL_TOKENS', '8192'),
    '--mem-fraction-static', os.environ.get('DECODE_MEM_FRACTION', '0.90'),
    '--disable-shared-experts-fusion',
    '--moe-a2a-backend', 'deepep',
    '--deepep-mode', deepep_mode,
    '--skip-server-warmup', '--watchdog-timeout', '2400',
    '--enable-metrics',
]
if os.environ.get('ENABLE_RADIX_CACHE', '0') != '1':
    command.append('--disable-radix-cache')
if not is_nonpd:
    command.extend([
        '--disaggregation-mode', 'decode',
        '--disaggregation-transfer-backend', 'ascend',
        '--disaggregation-bootstrap-port', os.environ['BOOT_PORT'],
    ])
if os.environ.get('DECODE_ENABLE_GRAPH', '0') == '1':
    command.append('--disable-prefill-cuda-graph')
    tp_val = int(os.environ['TP_SIZE'])
    dp_val = int(os.environ['DP_SIZE'])
    attn_tp = tp_val // dp_val if os.environ['DPA'] == '1' else tp_val
    max_bs = max(int(os.environ.get('DECODE_GRAPH_MAX_BS', str(attn_tp))), attn_tp)
    if max_bs % attn_tp != 0:
        max_bs = ((max_bs + attn_tp - 1) // attn_tp) * attn_tp
    command.extend(['--cuda-graph-max-bs-decode', str(max_bs)])
    raw_bs = os.environ.get('DECODE_GRAPH_BS_LIST', '').strip()
    if raw_bs and raw_bs.lower() != 'auto':
        bs_vals = [int(x) for x in re.split(r'[,:\s]+', raw_bs) if x.strip().isdigit()]
        bs_vals = sorted({b for b in bs_vals if b > 0 and b <= max_bs and b % attn_tp == 0})
        if not bs_vals:
            bs_vals = [max_bs]
        command.append('--cuda-graph-bs-decode')
        command.extend(str(b) for b in bs_vals)
else:
    command.append('--disable-cuda-graph')

rec_mode = os.environ.get('DECODE_EXPERT_RECORDER_MODE', '').strip()
if rec_mode:
    command.extend(['--expert-distribution-recorder-mode', rec_mode])
rec_buf = os.environ.get('DECODE_EXPERT_RECORDER_BUFFER_SIZE', '').strip()
if rec_buf:
    command.extend(['--expert-distribution-recorder-buffer-size', rec_buf])
bal_mode = os.environ.get('DECODE_EXPERT_BALANCEDNESS_MODE', 'off').strip()
if bal_mode and bal_mode != 'off':
    command.extend(['--expert-balancedness-report-mode', bal_mode])
if os.environ.get('DECODE_ENABLE_EPLB', '0') == '1':
    command.append('--enable-eplb')
red_exp = os.environ.get('DECODE_EP_REDUNDANT_EXPERTS', '').strip()
if red_exp and red_exp != '0':
    command.extend(['--ep-num-redundant-experts', red_exp])
eplb_iters = os.environ.get('DECODE_EPLB_REBALANCE_ITERS', '').strip()
if eplb_iters:
    command.extend(['--eplb-rebalance-num-iterations', eplb_iters])
eplb_algo = os.environ.get('DECODE_EPLB_ALGORITHM', '').strip()
if eplb_algo:
    command.extend(['--eplb-algorithm', eplb_algo])
init_loc = os.environ.get('DECODE_INIT_EXPERT_LOCATION', '').strip()
if init_loc:
    command.extend(['--init-expert-location', init_loc])
if os.environ['DPA'] == '1':
    command.append('--enable-dp-attention')
spec_algo = os.environ.get('SPEC_ALGO', '').strip()
if spec_algo:
    command.extend(['--speculative-algorithm', spec_algo])
    if os.environ.get('SPEC_NUM_STEPS', '').strip():
        command.extend(['--speculative-num-steps', os.environ['SPEC_NUM_STEPS'].strip()])
    if os.environ.get('SPEC_EAGLE_TOPK', '').strip():
        command.extend(['--speculative-eagle-topk', os.environ['SPEC_EAGLE_TOPK'].strip()])
    if os.environ.get('SPEC_NUM_DRAFT_TOKENS', '').strip():
        command.extend(['--speculative-num-draft-tokens', os.environ['SPEC_NUM_DRAFT_TOKENS'].strip()])

write_json(f'{pd_role}-node{rank}-command.json', {
    'command': command,
    'node': os.uname().nodename,
    'pd_role': pd_role,
    'node_rank': rank,
    'nnodes': int(os.environ['NNODES']),
    'tp_size': int(os.environ['TP_SIZE']),
    'dp_size': int(os.environ['DP_SIZE']),
    'ep_size': int(os.environ['PD_EP_SIZE']),
    'dpa': os.environ['DPA'] == '1',
    'dist_init_addr': os.environ['DIST_INIT_ADDR'],
})

try:
    log_path = logs / f'{pd_role}-node{rank}.log'
    with log_path.open('w') as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
    print(f'EP32_START role={pd_role} node={os.uname().nodename} rank={rank} endpoint={endpoint}', flush=True)

    if rank == 0:
        def master_ready():
            return json.loads(get(endpoint + '/model_info')).get('served_model_name') == 'glm53-ep32-gate'

        wait_for(master_ready, 'master model_info', 7200)
        response = json.loads(get(endpoint + '/model_info'))
        (run / f'{pd_role}-rank0-ready').touch()
        nnodes_val = int(os.environ['NNODES'])
        for peer_r in range(1, nnodes_val):
            wait_for(lambda r=peer_r: (run / f'{pd_role}-rank{r}-ready').exists(), f'rank {peer_r} process readiness', 180)
        metrics = get(endpoint + '/metrics', timeout=20)
        (logs / f'{pd_role}-rank0-metrics.prom').write_text(metrics)
        peers = [
            (run / f'{pd_role}-node{r}-host.txt').read_text().strip()
            for r in range(1, nnodes_val)
            if (run / f'{pd_role}-node{r}-host.txt').exists()
        ]
        write_json(f'{pd_role}-group-ready.json', {
            'model_info': response,
            'pd_role': pd_role,
            'node_rank_0': os.uname().nodename,
            'peer_nodes': peers,
            'endpoint': endpoint,
            'dpa': os.environ['DPA'] == '1',
            'tp_size': int(os.environ['TP_SIZE']),
            'dp_size': int(os.environ['DP_SIZE']),
            'ep_size': int(os.environ['PD_EP_SIZE']),
        })
        if is_nonpd and os.environ.get('LAUNCH_NONPD_ROUTER', '0') == '1':
            worker_urls = [u.strip() for u in os.environ.get('NONPD_WORKER_URLS', '').split(',') if u.strip()]
            if not worker_urls:
                worker_urls = [endpoint]
            for wurl in worker_urls:
                wait_for(
                    lambda u=wurl: json.loads(get(u + '/model_info')).get('served_model_name') == 'glm53-ep32-gate',
                    f'nonpd worker {wurl}',
                    7200,
                )
            router_port = os.environ['ROUTER_PORT']
            router_url = f'http://{host}:{router_port}'
            router_cmd = [
                sys.executable, '-m', 'sglang_router.launch_router',
                '--worker-urls', *worker_urls,
                '--host', host,
                '--port', router_port,
                '--model-path', '/mnt',
                '--policy', os.environ.get('NONPD_ROUTER_POLICY', 'round_robin'),
                '--prometheus-port', os.environ.get('NONPD_PROMETHEUS_PORT', '32966'),
            ]
            if os.environ.get('P2_ROUTER_DISABLE_CB', '0') == '1':
                router_cmd.append('--disable-circuit-breaker')
            with (logs / 'router-nonpd.log').open('w') as rlog:
                router_child = subprocess.Popen(router_cmd, stdout=rlog, stderr=subprocess.STDOUT, start_new_session=True)
            wait_for(
                lambda: len([w for w in json.loads(get(router_url + '/workers')).get('workers', []) if w.get('is_healthy')]) == len(worker_urls),
                'nonpd router workers',
                300,
            )
            (run / 'router-ready').touch()
        (run / 'gate-ready').touch()
    else:
        (run / f'{pd_role}-node{rank}-host.txt').write_text(os.uname().nodename)
        wait_for(lambda: (run / f'{pd_role}-rank0-ready').exists(), 'rank 0 readiness', 7200)
        (run / f'{pd_role}-rank{rank}-ready').touch()

    while not (run / 'stop').exists():
        check_child()
        time.sleep(2)
except BaseException as error:
    write_json(f'decode-failure-rank{rank}.json', {'error': repr(error)})
    (run / 'failed').touch()
    raise
finally:
    for proc in (router_child, child):
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
