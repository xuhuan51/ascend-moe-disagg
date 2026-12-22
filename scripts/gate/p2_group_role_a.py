import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

run = Path('/tmp/pd-study') / os.environ['RUN_BASENAME']
logs = run / 'logs'
logs.mkdir(parents=True, exist_ok=True)
role_ip = os.environ['ROLE_IP']
port = os.environ['SERVICE_PORT']
p1_url = f"http://{os.environ['P1_IP']}:{port}"
p2_url = f"http://{os.environ['P2_IP']}:{port}"
decode_url = f"http://{os.environ['DC_IP']}:{port}"
decode2_url = f"http://{os.environ['DC2_IP']}:{port}"
router_url = f"http://{os.environ['P2_IP']}:{os.environ['P2_ROUTER_PORT']}"
opener = build_opener(ProxyHandler({}))
children = []


def write_json(name, value):
    final = run / name
    temp = final.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(final)


def request(url, value=None, timeout=5):
    body = None if value is None else json.dumps(value).encode()
    req = Request(url, data=body, headers={'Content-Type': 'application/json'})
    with opener.open(req, timeout=timeout) as response:
        return response.read().decode()


def start(name, command, environment=None):
    with (logs / name).open('w') as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                 env=environment, start_new_session=True)
    children.append(child)
    return child


def check_children():
    if (run / 'failed').exists():
        raise RuntimeError('P2 peer marked failure')
    for child in children:
        if child.poll() is not None:
            raise RuntimeError(f'child {child.pid} exited with {child.returncode}')


def wait_for(check, label, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        check_children()
        try:
            if check():
                return
        except (OSError, URLError, ValueError):
            pass
        time.sleep(2)
    raise TimeoutError(label)


server = [
    sys.executable, '-m', 'sglang.launch_server',
    '--model-path', '/mnt',
    '--served-model-name', 'glm53-pd-smoke',
    '--host', role_ip,
    '--port', port,
    '--device', 'npu',
    '--attention-backend', 'ascend',
    '--quantization', 'modelslim',
    '--trust-remote-code',
    '--dtype', 'bfloat16',
    '--tp-size', '16',
    '--ep-size', '16',
    '--context-length', os.environ.get('PD_CONTEXT_LENGTH', '4096'),
    '--chunked-prefill-size', os.environ.get('PD_CHUNKED_PREFILL_SIZE', '4096'),
    '--max-running-requests', os.environ.get('PD_MAX_RUNNING_REQUESTS', '4'),
    '--max-total-tokens', os.environ.get('PD_MAX_TOTAL_TOKENS', '8192'),
    '--mem-fraction-static', os.environ.get('PREFILL_MEM_FRACTION', '0.90'),
    '--disable-shared-experts-fusion',
    '--disable-radix-cache',
    '--disable-cuda-graph',
    '--moe-a2a-backend', 'deepep',
    '--deepep-mode', 'normal',
    '--skip-server-warmup', '--watchdog-timeout', '2400',
    '--enable-metrics',
    '--disaggregation-mode', 'prefill',
    '--disaggregation-transfer-backend', 'ascend',
    '--disaggregation-bootstrap-port', os.environ['BOOT_PORT'],
]
write_json('prefill2-command.json', {
    'command': server,
    'role_ip': role_ip,
    'store_url': os.environ['ASCEND_MF_STORE_URL'],
    'router_url': router_url,
    'decode_url': decode_url,
})

try:
    server_environment = os.environ.copy()
    server_environment['PYTHONPATH'] = '/tmp/pd-study/python_override:' + server_environment.get('PYTHONPATH', '')
    server_environment['PD_SKIP_ASCEND_STORE_CREATE'] = '1'
    start('prefill2.log', server, server_environment)
    wait_for(lambda: json.loads(request(p2_url + '/model_info')).get('served_model_name') == 'glm53-pd-smoke',
             'P2 model_info', 7200)
    (run / 'prefill2-ready').touch()
    print(f'GLM_P2_READY node={os.uname().nodename} endpoint={p2_url}', flush=True)

    router = [
        sys.executable, '-m', 'sglang_router.launch_router', '--pd-disaggregation',
        '--host', os.environ['P2_IP'],
        '--port', os.environ['P2_ROUTER_PORT'],
        '--model-path', '/mnt',
        '--policy', os.environ['P2_ROUTER_POLICY'],
        '--prometheus-port', os.environ['P2_PROMETHEUS_PORT'],
        '--prefill', p1_url, os.environ['BOOT_PORT'],
        '--prefill', p2_url, os.environ['BOOT_PORT'],
        '--decode', decode_url,
        '--decode', decode2_url,
    ]
    start('router-two-prefill.log', router)

    def workers_ready():
        workers = json.loads(request(router_url + '/workers'))['workers']
        healthy = [worker for worker in workers if worker.get('is_healthy')]
        prefills = [worker for worker in healthy if worker.get('worker_type') == 'prefill']
        decodes = [worker for worker in healthy if worker.get('worker_type') == 'decode']
        urls = {worker['url'] for worker in prefills}
        return len(prefills) == 2 and len(decodes) == 2 and urls == {p1_url, p2_url}

    wait_for(workers_ready, 'two Prefill workers and one Decode worker', 10800)
    workers = json.loads(request(router_url + '/workers'))
    write_json('workers-two-prefill.json', workers)

    (run / 'router-ready').touch()

    if os.environ.get('PD_SKIP_GATE_SMOKE') != '1':
        prompts = [
            'One plus one equals',
            'Complete the sequence: red, blue, green,',
            'In one short sentence, explain why water freezes.',
            'Read this text: ' + ' A cat sits on the mat.' * 48 + ' Summarize it.',
        ]
        before = {}
        for name, endpoint in (('prefill1', p1_url), ('prefill2', p2_url), ('decode', decode_url)):
            raw = request(endpoint + '/metrics', timeout=10)
            before[name] = raw
            (logs / f'{name}-metrics-before.prom').write_text(raw)

        results = []
        for number, prompt in enumerate(prompts):
            result = json.loads(request(router_url + '/generate', {
                'text': prompt,
                'sampling_params': {'temperature': 0, 'max_new_tokens': 16},
                'stream': False,
            }, timeout=240))
            info = result.get('meta_info', {})
            if info.get('completion_tokens', 0) <= 0 or not result.get('text', '').strip():
                raise RuntimeError(f'empty generation response for request {number}')
            results.append({
                'request': number,
                'http': 200,
                'prompt_tokens': info.get('prompt_tokens'),
                'completion_tokens': info.get('completion_tokens'),
                'text': result['text'],
            })
            print(f"GLM_P2_ROUTER_GENERATION request={number} prompt={info.get('prompt_tokens')} output={info.get('completion_tokens')}", flush=True)

        for name, endpoint in (('prefill1', p1_url), ('prefill2', p2_url), ('decode', decode_url)):
            raw = request(endpoint + '/metrics', timeout=10)
            (logs / f'{name}-metrics-after.prom').write_text(raw)

        with (run / 'requests-two-prefill.jsonl').open('w') as out:
            for item in results:
                out.write(json.dumps(item, ensure_ascii=False) + '\n')
        write_json('pass-two-prefill.json', {
            'model': 'GLM-5.3-W8A8',
            'prefill_nodes': [os.environ['P1_IP'], os.environ['P2_IP']],
            'decode_nodes': [
                {'node': 'npu21', 'node_rank': 0},
                {'node': 'npu22', 'node_rank': 1},
            ],
            'prefill_tp': 16,
            'prefill_ep': 16,
            'decode_tp': 32,
            'decode_dp': 2,
            'decode_ep': 32,
            'decode_dpa': True,
            'worker_health': workers,
            'requests': results,
            'kv_metrics_note': 'Raw per-endpoint Prometheus snapshots are saved. Decode KV transfer counter must be checked against the observed successful requests.',
        })
        (run / 'two-prefill-pass').touch()
        print('GLM_2P_EP32_DPA_PASS requests=4', flush=True)

    while not (run / 'stop').exists():
        check_children()
        time.sleep(2)
except BaseException as error:
    write_json('p2-failure.json', {'error': repr(error)})
    (run / 'failed').touch()
    raise
finally:
    for child in reversed(children):
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
