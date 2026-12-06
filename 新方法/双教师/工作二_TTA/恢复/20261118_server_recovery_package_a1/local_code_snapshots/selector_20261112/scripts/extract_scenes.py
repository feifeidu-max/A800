"""Extract multi-scale features for the scenes needed by one dataset/seed.

Resumable: each scene is written to its own npz; existing files are skipped so a
restart never redoes work and never overwrites.
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT_DIR = HERE.parent
sys.path.insert(0, str(ROOT_DIR / 'code_v1'))
import numpy as np
import multiscale

ROOT = HERE.parent


def main():
    key = sys.argv[1]
    seed = int(sys.argv[2])
    output = Path(sys.argv[3])
    bank_dir = Path(sys.argv[4])
    scene_list = Path(sys.argv[5])
    scope = sys.argv[6] if len(sys.argv) > 6 else 'd12'
    query_only = len(sys.argv) > 7 and sys.argv[7] == 'query_only'
    output.mkdir(parents=True, exist_ok=True)
    dataset = key.split('_')[0]
    extractor, entry, fio = multiscale.build(dataset, key)
    extractor.seed = seed
    with np.load(str(bank_dir / 'bank.npz'), allow_pickle=False) as z:
        support_scenes = sorted({str(s) for s in z['scene']})
    query_scenes = json.loads(scene_list.read_text(encoding='utf-8'))
    query_scenes = query_scenes['datasets'][dataset][scope]
    jobs = ([] if query_only else [('train', s) for s in support_scenes])
    jobs += [('val', s) for s in query_scenes]
    records = []
    for split, scene in jobs:
        target = output / (split + '_' + scene + '.npz')
        if target.is_file():
            records.append({'scene': scene, 'split': split, 'status': 'existing'})
            continue
        result = multiscale.extract(extractor, scene, split, fio)
        np.savez_compressed(str(target) + '.part.npz',
                            final=np.asarray(result['final'], dtype=np.float32),
                            early=np.asarray(result['early'], dtype=np.float32),
                            coord=np.asarray(result['coord'], dtype=np.float64))
        Path(str(target) + '.part.npz').rename(target)
        records.append({'scene': scene, 'split': split, 'status': 'done',
                        'final': list(result['final'].shape),
                        'early': list(result['early'].shape) if result['early'] is not None else None})
        print('extracted %s %s' % (split, scene), flush=True)
        with (output / 'progress.json').open('w', encoding='utf-8') as stream:
            json.dump({'done': len(records), 'total': len(jobs), 'last': scene}, stream)
    with (output / 'summary.json').open('x', encoding='utf-8') as stream:
        json.dump({'key': key, 'seed': seed, 'scope': scope, 'jobs': records,
                   'support_scenes': len(support_scenes),
                   'query_scenes': len(query_scenes)}, stream, indent=2)
    print('extract complete', len(records), 'scenes', flush=True)


if __name__ == '__main__':
    main()
