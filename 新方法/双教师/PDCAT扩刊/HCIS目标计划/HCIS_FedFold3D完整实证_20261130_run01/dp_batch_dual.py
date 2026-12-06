#!/usr/bin/env python3
"""Apply the fixed E4 mechanism to four additional sealed dual-teacher registrations."""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import time


def load(name):
    p = Path(__file__).resolve().with_name(name + '.py')
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise RuntimeError('invoke with -I -B')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '2'
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--history', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    history = a.history.resolve(strict=True)
    common = load('dp_batch_hop3d')
    loader, loader_sha = common.module('fed_baselines')
    dp, dp_sha = common.module('dp_readout')
    a.out.mkdir()
    index = []
    for reg in (2, 3, 4, 5):
        start = time.perf_counter()
        bank, ident, ref = loader.dual_teacher_snapshot(history, reg)
        x, y, rooms, _, k = loader.validate(bank)
        if ref is not None or k != 57 or not ident['row_alignment_and_whitelist_verified'] or ident['role'] != 'train_support':
            raise RuntimeError('dual-teacher support role mismatch')
        pack, result = dp.evaluate(x, y, rooms, bank['row_ids'], ident, None, None, k, 256)
        key = f'sc200_k5_r{reg}'
        subdir = a.out / key
        subdir.mkdir()
        with (subdir / 'readouts.npz').open('xb') as out:
            dp.np.savez(out, **pack)
        result.update(schema='hcis_fedfold_e4_multi_support_v1', status='completed', privacy_scope=dp.scope(), key=key,
                      no_query_data=True, no_gpu=True, loader_sha256=loader_sha, mechanism_sha256=dp_sha,
                      readout_npz_sha256=hashlib.sha256((subdir / 'readouts.npz').read_bytes()).hexdigest(),
                      wall_seconds=time.perf_counter() - start)
        sha = common.publish(subdir / 'summary.json', result)
        index.append(dict(key=key, rows=len(y), summary_sha256=sha, seconds=result['wall_seconds']))
        print(f'{key}: E4 completed in {result["wall_seconds"]:.2f}s', flush=True)
    common.publish(a.out / 'batch_seal.json', dict(schema='hcis_fedfold_e4_multi_support_seal_v1',
                                                   status='complete', records=index, loader_sha256=loader_sha,
                                                   mechanism_sha256=dp_sha, no_query_data=True, no_gpu=True))


if __name__ == '__main__':
    main()
