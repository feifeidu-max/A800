#!/usr/bin/env python3
"""Run the fixed E4 mechanisms on all verified HOP3D training-support banks."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time


HOP = Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')
KEYS = tuple(f'{ds}_k5_r{i}' for ds in ('sc200', 'scpp') for i in range(1, 6))


def module(name):
    p = Path(__file__).resolve().with_name(name + '.py')
    spec = importlib.util.spec_from_file_location(name, p)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj, hashlib.sha256(p.read_bytes()).hexdigest()


def publish(path, obj):
    payload = (json.dumps(obj, ensure_ascii=True, allow_nan=False, indent=2) + '\n').encode('ascii')
    with path.open('xb') as handle:
        handle.write(payload)
    return hashlib.sha256(payload).hexdigest()


def main():
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise RuntimeError('invoke with -I -B')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '2'
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--keys', choices=KEYS, nargs='+', default=KEYS)
    a = p.parse_args()
    if len(set(a.keys)) != len(a.keys):
        raise RuntimeError('duplicate bank')
    out = a.out.resolve()
    if not str(out).startswith('/chencen005/users/duqifei/hcis_fedfold_'):
        raise RuntimeError('new evidence must stay on the authorized work disk')
    loader, ls = module('fed_baselines')
    dp, ds = module('dp_readout')
    archive = loader.hop3d_report(HOP)
    out.mkdir(mode=0o700)
    results = []
    for key in a.keys:
        start = time.perf_counter()
        bank, ident, ref = loader.hop3d_snapshot(HOP, key, archive[key])
        x, y, rooms, _, k = loader.validate(bank)
        if ref is not None or ident['role'] != 'train_support' or k not in (30, 57):
            raise RuntimeError('unexpected trusted support identity')
        pack, detailed = dp.evaluate(x, y, rooms, bank['row_ids'], ident, None, None, k, 256)
        row_dir = out / key
        row_dir.mkdir(mode=0o700)
        with (row_dir / 'readouts.npz').open('xb') as stream:
            dp.np.savez(stream, **pack)
        detailed.update(schema='hcis_fedfold_e4_multi_support_v1', status='completed', privacy_scope=dp.scope(),
                        no_query_data=True, no_gpu=True, key=key, mechanism_sha256=ds, loader_sha256=ls,
                        readout_npz_sha256=hashlib.sha256((row_dir / 'readouts.npz').read_bytes()).hexdigest(),
                        wall_seconds=time.perf_counter() - start)
        sha = publish(row_dir / 'summary.json', detailed)
        results.append({'key': key, 'classes': k, 'rows': len(y), 'sha256': sha,
                        'wall_seconds': detailed['wall_seconds']})
        print(f'{key}: E4 completed in {detailed["wall_seconds"]:.2f}s', flush=True)
    publish(out / 'batch_seal.json', {'schema': 'hcis_fedfold_e4_multi_support_seal_v1', 'status': 'complete',
                                     'mechanism_sha256': ds, 'loader_sha256': ls, 'records': results,
                                     'evaluation_scope': 'fixed held-out authorized training rooms; not query HM'})


if __name__ == '__main__':
    main()
