import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

SOURCE = Path('/nfs2/ustc/q397-mindstudio/aisimulate-397b-bf16-20261124/agentx-32k-full393.jsonl')
ROOT = Path('/nfs2/ustc/experiments/glm53-2p2d-ep32-dpa-agentx-20261221')
SELECTED_ORDINALS = (13, 32, 84, 116, 287)
EXPECTED_SOURCE_SHA256 = '1e7f616fe32808edc3a05db18694b92fdaab735fcdfd4857757ecffebf5a04f8'
SUBSET = ROOT / 'workloads' / 'agentx-32k-selected-5plays.jsonl'
MANIFEST = ROOT / 'workloads' / 'agentx-32k-selected-5plays.manifest.json'

source_hash = hashlib.sha256()
subset_hash = hashlib.sha256()
all_requests = 0
all_edges = 0
all_plays = set()
selected = {ordinal: {'play_id': None, 'requests': 0, 'input_tokens': 0,
                      'output_tokens': 0, 'dependency_edges': 0,
                      'first_not_before_ms': None, 'last_not_before_ms': None,
                      'request_ids': set(), 'dependencies': []}
            for ordinal in SELECTED_ORDINALS}

with SOURCE.open('rb') as source, SUBSET.open('wb') as out:
    for raw in source:
        source_hash.update(raw)
        record = json.loads(raw)
        if 'request_id' not in record:
            if not selected[SELECTED_ORDINALS[0]]['requests']:
                out.write(raw)
                subset_hash.update(raw)
            continue

        all_requests += 1
        all_edges += len(record.get('dependencies', []))
        ordinal = int(record['source_play_ordinal'])
        all_plays.add(record['play_id'])
        if ordinal not in selected:
            continue

        stats = selected[ordinal]
        if stats['play_id'] not in (None, record['play_id']):
            raise RuntimeError(f'ordinal {ordinal} maps to multiple play IDs')
        stats['play_id'] = record['play_id']
        stats['requests'] += 1
        stats['input_tokens'] += int(record['input_length'])
        stats['output_tokens'] += int(record['output_length'])
        stats['dependency_edges'] += len(record.get('dependencies', []))
        stats['request_ids'].add(record['request_id'])
        timestamp = float(record.get('not_before_ms', 0.0))
        stats['first_not_before_ms'] = timestamp if stats['first_not_before_ms'] is None else min(stats['first_not_before_ms'], timestamp)
        stats['last_not_before_ms'] = timestamp if stats['last_not_before_ms'] is None else max(stats['last_not_before_ms'], timestamp)
        stats['dependencies'].extend(record.get('dependencies', []))
        out.write(raw)
        subset_hash.update(raw)

source_sha256 = source_hash.hexdigest()
if source_sha256 != EXPECTED_SOURCE_SHA256:
    raise RuntimeError(f'source digest changed: {source_sha256}')

for ordinal, stats in selected.items():
    if not stats['requests']:
        raise RuntimeError(f'missing selected play {ordinal}')
    missing = [dep.get('request_id') for dep in stats['dependencies']
               if dep.get('request_id') not in stats['request_ids']]
    if missing:
        raise RuntimeError(f'play {ordinal} has {len(missing)} out-of-play dependencies')

play_summary = []
for ordinal in SELECTED_ORDINALS:
    stats = selected[ordinal]
    play_summary.append({key: value for key, value in stats.items()
                         if key not in ('request_ids', 'dependencies')})

manifest = {
    'schema': 'glm53_agentx_shape_replay_manifest_v1',
    'source': str(SOURCE),
    'source_size_bytes': SOURCE.stat().st_size,
    'source_sha256': source_sha256,
    'source_request_records': all_requests,
    'source_play_count': len(all_plays),
    'source_dependency_edges': all_edges,
    'source_context_sum_limit_observed': 32766,
    'source_has_explicit_output_truncated_field': False,
    'selected_source_play_ordinals': list(SELECTED_ORDINALS),
    'selected_plays': play_summary,
    'selected_request_records': sum(item['requests'] for item in play_summary),
    'selected_dependency_edges': sum(item['dependency_edges'] for item in play_summary),
    'selected_input_tokens': sum(item['input_tokens'] for item in play_summary),
    'selected_output_tokens': sum(item['output_tokens'] for item in play_summary),
    'subset_path': str(SUBSET),
    'subset_sha256': subset_hash.hexdigest(),
    'prompt_material': 'trace contains request shape and metadata, not original prompt text; generate exact-length token sequences with the GLM tokenizer',
    'arrival_policy': 'preserve not_before_ms within each selected play; overlay selected play timelines from t=0; time_scale=1.0',
}
MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({key: manifest[key] for key in (
    'source_request_records', 'source_play_count', 'source_dependency_edges',
    'source_sha256', 'selected_source_play_ordinals', 'selected_request_records',
    'selected_dependency_edges', 'selected_input_tokens', 'selected_output_tokens',
    'subset_sha256')}, indent=2))
