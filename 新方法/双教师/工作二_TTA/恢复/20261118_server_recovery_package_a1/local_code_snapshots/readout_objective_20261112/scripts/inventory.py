"""Read-only asset/environment inventory for the new readout-objective experiment."""
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

UP = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_raw_four_settings_20261109')
OLD = Path('/chencen005/users/duqifei/work2_anchor_readout_20261111_v1')
PREV = Path('/chencen005/users/duqifei/work2_decision_repair_20261111_v2')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    import numpy as np
    import scipy
    import torch
    path = UP / 'bundle_v1/scannetpp_raw/common.py'
    spec = importlib.util.spec_from_file_location('readonly_seal', str(path))
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    result = {'numpy': np.__version__, 'scipy': scipy.__version__, 'torch': torch.__version__,
              'python': sys.version, 'cpu_count': os.cpu_count(), 'query_gt_read': False, 'assets': {}}
    for key in ('sc200_k5_r1', 'scpp_k5_r1'):
        bank_dir = (OLD / 'runs/sc200_k5_r1_support_s20261106_a5' if key.startswith('sc200') else
                    UP / 'runs/scpp_k5_r1_support_s20261106_a1')
        seal = common.verify_seal(bank_dir, sha(bank_dir / 'seal.json'))
        with np.load(str(bank_dir / 'bank.npz'), allow_pickle=False) as z:
            fields = {k: {'shape': list(z[k].shape), 'dtype': str(z[k].dtype)} for k in z.files}
            probability = np.asarray(z['p0'], dtype=np.float64)
            stats = {'p0_min': float(probability.min()), 'p0_zero': int((probability == 0).sum()),
                     'p0_row_mass_range': [float(probability.sum(1).min()), float(probability.sum(1).max())],
                     'feat_norm': [float(np.linalg.norm(z['feat'], axis=1).min()),
                                   float(np.linalg.norm(z['feat'], axis=1).max())],
                     'classes': int(len(np.unique(z['label']))), 'parents': int(len(np.unique(z['room'])))}
        result['assets'][key] = {'support_dir': str(bank_dir), 'support_seal_sha256': sha(bank_dir / 'seal.json'),
                                 'fields': fields, 'stats': stats, 'dumps': [], 'fits': []}
        for seed in (20261106, 20261107):
            fit = PREV / ('runs/%s_d12_fit2_s%d_a1' % (key, seed))
            fseal = common.verify_seal(fit, sha(fit / 'seal.json'))
            result['assets'][key]['fits'].append({'path': str(fit), 'seal_sha256': sha(fit / 'seal.json')})
            for scope in ('d12', 'c24'):
                pattern = ('%s_dump_s%d_a*' % (key, seed) if scope == 'd12' else
                           '%s_c24_dump_s%d_a*' % (key, seed))
                dirs = sorted([p for p in (OLD / 'runs').glob(pattern) if (p / 'seal.json').is_file()])
                if len(dirs) != 1:
                    raise ValueError('Need one sealed dump for ' + pattern)
                folder = dirs[0]
                seal = common.verify_seal(folder, sha(folder / 'seal.json'))
                result['assets'][key]['dumps'].append({'scope': scope, 'seed': seed, 'path': str(folder),
                                                       'seal_sha256': sha(folder / 'seal.json'),
                                                       'members': len(seal['files'])})
    output = Path(sys.argv[1])
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
