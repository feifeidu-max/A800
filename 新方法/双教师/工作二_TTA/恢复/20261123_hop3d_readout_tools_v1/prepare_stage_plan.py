"""Prepare one explicitly requested stage plan from already sealed prerequisites."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v1')
PYTHON = '/chencen005/users/duqifei/work2_recovery_20261118_v1/envs/pointcept/bin/python'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verified_run(folder, key, stage, seed):
    path = folder / 'seal.json'
    seal = json.loads(path.read_text())
    if (seal.get('status'), seal.get('key'), seal.get('stage'), seal.get('seed')) != ('complete', key, stage, seed):
        raise ValueError('prerequisite stage identity mismatch: ' + str(folder))
    for relative, digest in seal['files'].items():
        if '..' in Path(relative).parts or Path(relative).is_absolute():
            raise ValueError('invalid sealed member')
        if sha(folder / relative) != digest:
            raise ValueError('sealed prerequisite mismatch: ' + relative)
    return sha(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', required=True, choices=('strict', 'smoke', 'support', 'select', 'query', 'evaluate'))
    p.add_argument('--keys', required=True)
    p.add_argument('--seed', type=int, choices=(20261106, 20261107), default=20261106)
    p.add_argument('--gpu', type=int, choices=(1, 7), default=7)
    p.add_argument('--attempt', type=int, default=1)
    p.add_argument('--prerequisite-attempt', type=int, default=1)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    ledger = json.loads((ROOT / 'plans_v1/source_ledger.json').read_text())
    keys = a.keys.split(',') if a.keys != 'all' else sorted(ledger['entries'])
    if not keys or set(keys) - set(ledger['entries']) or len(keys) != len(set(keys)) or a.attempt < 1:
        raise ValueError('invalid stage key list or attempt')
    if a.stage != 'query' and a.seed != 20261106:
        raise ValueError('non-query stage requires fixed support seed')
    items = []
    for key in keys:
        if a.stage == 'strict':
            continue
        name = '%s_%s_s%d_a%d' % (key, a.stage, a.seed, a.attempt)
        dest = ROOT / 'runs' / name
        if a.stage == 'evaluate':
            entry = ROOT / 'tools_v1/hop3d_readout_evaluate.py'
            argv = [PYTHON, '-I', '-B', str(entry), '--key', key, '--out-dir', str(dest)]
            for suffix, seed in (('a', 20261106), ('b', 20261107)):
                folder = ROOT / 'runs' / ('%s_query_s%d_a%d' % (key, seed, a.prerequisite_attempt))
                digest = verified_run(folder, key, 'query', seed)
                argv.extend(['--prediction-dir-' + suffix, str(folder), '--prediction-seal-' + suffix, digest])
        else:
            entry = ROOT / 'tools_v1/hop3d_readout_run.py'
            argv = [PYTHON, '-I', '-B', str(entry), '--key', key, '--stage', a.stage,
                    '--seed', str(a.seed), '--out-dir', str(dest)]
            if a.stage != 'select':
                argv.extend(['--gpu', str(a.gpu)])
            if a.stage in ('select', 'query'):
                before = 'support' if a.stage == 'select' else 'select'
                folder = ROOT / 'runs' / ('%s_%s_s20261106_a%d' % (key, before, a.prerequisite_attempt))
                digest = verified_run(folder, key, before, 20261106)
                argv.extend(['--input-dir', str(folder), '--input-seal-sha256', digest])
        items.append({'key': key, 'argv': argv, 'entry_sha256': sha(entry), 'expected_output': str(dest)})
    if a.stage == 'strict':
        entry = ROOT / 'tools_v1/strict_load_check.py'
        dest = ROOT / 'reports' / ('strict_load_all_a%d.json' % a.attempt)
        argv = [PYTHON, '-I', '-B', str(entry), '--manifest', str(ROOT / 'plans_v1/manifest.json'),
                '--out', str(dest), '--keys', ','.join(keys)]
        items.append({'key': 'strict_all', 'argv': argv, 'entry_sha256': sha(entry), 'expected_output': str(dest)})
    plan = {'stage': a.stage, 'gpu': None if a.stage in ('strict', 'select', 'evaluate') else a.gpu,
            'seed': a.seed, 'automatic_next_stage': False, 'items': items,
            'manifest_sha256': sha(ROOT / 'plans_v1/manifest.json'), 'maximum_preexisting_mib': 1024}
    out = Path(a.out)
    if out.parent != ROOT / 'plans_v1' or not out.is_absolute():
        raise ValueError('plan must be a new file in plans_v1')
    with out.open('x', encoding='utf-8') as stream:
        json.dump(plan, stream, ensure_ascii=False, indent=2)
    print(json.dumps({'plan': str(out), 'stage': a.stage, 'items': len(items), 'gpu': plan['gpu'],
                      'sha256': sha(out)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
