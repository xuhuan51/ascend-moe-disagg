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
    '--disable-radix-cache',
    '--moe-a2a-backend', 'deepep',
    '--deepep-mode', 'low_latency',
    '--skip-server-warmup', '--watchdog-timeout', '2400',
    '--enable-metrics',
    '--disaggregation-mode', 'decode',
    '--disaggregation-transfer-backend', 'ascend',
    '--disaggregation-bootstrap-port', os.environ['BOOT_PORT'],
]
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
bal_mode = os.environ.get('DECODE_EXPERT_BALANCEDNESS_MODE', 'off').strip()
if bal_mode and bal_mode != 'off':
    command.extend(['--expert-balancedness-report-mode', bal_mode])
if os.environ['DPA'] == '1':
    command.append('--enable-dp-attention')

write_json(f'decode-node{rank}-command.json', {
    'command': command,
    'node': os.uname().nodename,
    'node_rank': rank,
    'nnodes': int(os.environ['NNODES']),
    'tp_size': int(os.environ['TP_SIZE']),
    'dp_size': int(os.environ['DP_SIZE']),
    'ep_size': int(os.environ['PD_EP_SIZE']),
    'dpa': os.environ['DPA'] == '1',
    'dist_init_addr': os.environ['DIST_INIT_ADDR'],
})

try:
    log_path = logs / f'decode-node{rank}.log'
    with log_path.open('w') as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
    print(f'EP32_START node={os.uname().nodename} rank={rank} endpoint={endpoint}', flush=True)

    if rank == 0:
        def master_ready():
            return json.loads(get(endpoint + '/model_info')).get('served_model_name') == 'glm53-ep32-gate'

        wait_for(master_ready, 'master model_info', 7200)
        response = json.loads(get(endpoint + '/model_info'))
        (run / 'decode-rank0-ready').touch()
        nnodes_val = int(os.environ['NNODES'])
        for peer_r in range(1, nnodes_val):
            wait_for(lambda r=peer_r: (run / f'decode-rank{r}-ready').exists(), f'rank {peer_r} process readiness', 180)
        metrics = get(endpoint + '/metrics', timeout=20)
        (logs / 'decode-rank0-metrics.prom').write_text(metrics)
        peers = [
            (run / f'decode-node{r}-host.txt').read_text().strip()
            for r in range(1, nnodes_val)
            if (run / f'decode-node{r}-host.txt').exists()
        ]
        write_json('decode-group-ready.json', {
            'model_info': response,
            'node_rank_0': os.uname().nodename,
            'peer_nodes': peers,
            'endpoint': endpoint,
            'dpa': os.environ['DPA'] == '1',
            'tp_size': int(os.environ['TP_SIZE']),
            'dp_size': int(os.environ['DP_SIZE']),
            'ep_size': int(os.environ['PD_EP_SIZE']),
        })
        (run / 'gate-ready').touch()
    else:
        (run / f'decode-node{rank}-host.txt').write_text(os.uname().nodename)
        wait_for(lambda: (run / 'decode-rank0-ready').exists(), 'rank 0 readiness', 7200)
        (run / f'decode-rank{rank}-ready').touch()

    while not (run / 'stop').exists():
        check_child()
        time.sleep(2)
except BaseException as error:
    write_json(f'decode-failure-rank{rank}.json', {'error': repr(error)})
    (run / 'failed').touch()
    raise
finally:
    if child is not None and child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
