"""Verify two fixed-runtime prefix probes against their recorded byte artifacts."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_probe(folder):
    root = Path(folder)
    wrapper = json.loads((root / 'fixed_runtime_probe.json').read_text(encoding='utf-8'))
    prefix = json.loads((root / 'prefix_probe.json').read_text(encoding='utf-8'))
    status = json.loads((root / 'status.json').read_text(encoding='utf-8'))
    for value in (wrapper, prefix):
        assert value['report_sha256'] == digest({k: v for k, v in value.items() if k != 'report_sha256'})
        assert value['complete'] and value['query_gt_loaded'] is False and value['source_verified_after']
    assert status['status'] == 'completed' and status['returncode'] in (0, 2)
    assert wrapper['base_report_file_sha256'] == file_sha(root / 'prefix_probe.json')
    assert wrapper['base_report_sha256'] == prefix['report_sha256']
    assert wrapper['cleanup'] == {'constructor_restored': True, 'install_count': 1, 'errors': []}
    before, after, removed = (wrapper[k] for k in
        ('runtime_state_before', 'runtime_state_after_forward', 'runtime_state_after_remove'))
    for state in (before, after, removed):
        assert state['state_sha256'] == digest({k: v for k, v in state.items() if k != 'state_sha256'})
        assert state['identity_sha256'] == digest(state['identity'])
        assert not state['poisoned'] and not state['failures']
        assert not state['identity']['synthetic_cpu_backend']
    assert before['identity'] == after['identity'] == removed['identity']
    assert after['calls'] == 46 and len(after['per_key']) == 6
    assert not removed['installed'] and before['installed'] and after['installed']
    assert all(row['calls'] > 0 and row['calls'] == row['cache_verified_calls']
               and row['constructor_candidates'] == 1 for row in after['per_key'])
    for key in ('features_sha256', 'base_logits_sha256', 'first4096_sha256'):
        assert prefix['first'][key] == prefix['second'][key]
    for key in ('first', 'second'):
        row = prefix[key]
        assert row['rng_restored']
        assert file_sha(root / row['features_file']) == row['features_file_sha256']
    assert (root / prefix['first']['features_file']).read_bytes() == (root / prefix['second']['features_file']).read_bytes()
    return root, wrapper, prefix, status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--first', required=True)
    ap.add_argument('--second', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    ar, a, pa, sa = read_probe(args.first)
    br, b, pb, sb = read_probe(args.second)
    assert sa['worker_pid'] != sb['worker_pid'] and sa['child_pid'] != sb['child_pid']
    assert a['binding'] == b['binding']
    assert a['runtime_state_after_forward']['identity'] == b['runtime_state_after_forward']['identity']
    for key in ('source_state_sha256', 'source_backbone_sha256', 'scene', 'fragment',
                'fragment_input_sha256', 'fragment_points', 'raw_points', 'prepared_points'):
        assert pa[key] == pb[key], key
    for key in ('features_sha256', 'base_logits_sha256', 'first4096_sha256'):
        assert pa['first'][key] == pb['first'][key], key
    assert (ar / pa['first']['features_file']).read_bytes() == (br / pb['first']['features_file']).read_bytes()
    result = dict(schema='fixed_spconv_prefix_comparison_v1', passed=True,
        scope='First fragment only; not the required whole-scene/multi-scene production acceptance.',
        query_gt_loaded=False, runtime_identity_sha256=a['runtime_state_after_forward']['identity_sha256'],
        binding=a['binding'], scene=pa['scene'], source_state_sha256=pa['source_state_sha256'],
        source_backbone_sha256=pa['source_backbone_sha256'],
        feature_sha256=pa['first']['features_sha256'], base_logits_sha256=pa['first']['base_logits_sha256'],
        first4096_sha256=pa['first']['first4096_sha256'],
        historical_feature_exact=[pa['historical_feature_exact'], pb['historical_feature_exact']],
        processes=[dict(worker_pid=s['worker_pid'], child_pid=s['child_pid']) for s in (sa, sb)],
        evidence=[dict(path=str(root), wrapper_file_sha256=file_sha(root / 'fixed_runtime_probe.json'),
                       prefix_file_sha256=file_sha(root / 'prefix_probe.json'),
                       status_file_sha256=file_sha(root / 'status.json')) for root in (ar, br)])
    result['report_sha256'] = digest(result)
    with Path(args.out).open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps({k: result[k] for k in ('passed', 'scope', 'historical_feature_exact', 'report_sha256')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
