"""A0 census: how often does each point get visited by the official fragments?

CPU-only geometry preparation; the frozen model is never loaded and no label is
read.  For a few scenes it reports the 1 cm representative axis, the fragment
visit histogram, and how many raw points share a representative.
"""
import argparse
import contextlib
import importlib.util
import json
import random
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np


@contextlib.contextmanager
def geometry_rng(seed):
    """Replicate the extractor's numpy/python seeding without loading the model."""
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)

BUNDLE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
              'work2_raw_four_settings_20261109/bundle_v1')
LEDGER = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
              'work2_raw_four_settings_20261109/plans_v1/source_ledger.json')


def load_feature_io():
    spec = importlib.util.spec_from_file_location(
        '_census_fio', str(BUNDLE / 'scannetpp_raw' / 'feature_io.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--scenes', required=True)
    parser.add_argument('--registration', default='1')
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise RuntimeError('refuse existing output')
    fio = load_feature_io()
    ledger = json.loads(LEDGER.read_text(encoding='utf-8'))
    entry = ledger['entries']['scpp_k5_r%s' % args.registration]
    extractor = fio.FrozenExtractor(entry['config_path'], entry['checkpoint_path'],
                                    device='cuda:0', seed=20261106)
    report = {'registration': args.registration, 'scenes': {}, 'query_gt_read': False,
              'model_loaded': False}
    for item in [s.strip() for s in args.scenes.split(',') if s.strip()]:
        scene, _, split = item.partition(':')
        split = split or 'val'
        seed = fio.stable_seed(extractor.seed, split, scene)
        with geometry_rng(seed):
            dataset = extractor._dataset(split)
            prepared = dataset.prepare_test_data(dataset.scene_to_idx[scene])
            raw_coord = np.asarray(dataset.raw_coord)
            inverse = prepared.get('inverse')
            fragments = prepared.pop('fragment_list')
            if inverse is None:
                raise RuntimeError('scene has no 1cm inverse: %s' % scene)
            inverse = np.asarray(inverse)
            n_rep = int(inverse.max()) + 1
            counts = np.zeros(n_rep, dtype=np.int64)
            for fragment in fragments:
                index = np.asarray(fragment['index'])
                counts += np.bincount(index, minlength=n_rep)
            visits_raw = counts[inverse]
            hist = np.bincount(counts, minlength=int(counts.max()) + 1)
            rows = {
                'raw_points': int(len(raw_coord)),
                'representatives': n_rep,
                'fragments': int(len(fragments)),
                'raw_per_rep': float(len(raw_coord)) / n_rep,
                'visit_histogram': {int(k): int(v) for k, v in enumerate(hist) if v},
                'raw_points_with_multiple_visits': int((visits_raw > 1).sum()),
                'raw_fraction_multiple_visits': float((visits_raw > 1).mean()),
                'rep_points_with_multiple_visits': int((counts > 1).sum()),
                'rep_fraction_multiple_visits': float((counts > 1).mean()),
                'min_visits': int(counts.min()),
                'max_visits': int(counts.max()),
            }
            report['scenes'][scene] = rows
            print('[census] %s raw=%d rep=%d frag=%d multi_raw=%.4f multi_rep=%.4f max=%d'
                  % (scene, rows['raw_points'], n_rep, rows['fragments'],
                     rows['raw_fraction_multiple_visits'],
                     rows['rep_fraction_multiple_visits'], rows['max_visits']), flush=True)
            del prepared, raw_coord, inverse, fragments, counts, visits_raw
    with out.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
