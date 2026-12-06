#!/usr/bin/env python3
"""N9 fixed top8 candidate contract/coverage only; no new semantic method."""
import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_name] = '4'
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import threading
import time
import traceback
sys.dont_write_bytecode = True
import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

BANK_SHA = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
SOURCE_SHA = '3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920'
K, CHUNK, ROWS, CLASSES, BUDGET = 8, 256, 7135, 57, 60


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def physical_rooms(scenes):
    scenes = np.asarray(scenes)
    require(scenes.ndim == 1 and scenes.dtype.kind == 'U'
            and all(re.fullmatch(r'scene[0-9]{4}_[0-9]{2}', str(s)) for s in scenes), 'invalid scene identity')
    return np.asarray([str(s)[:9] for s in scenes])


def select_top8(features, scenes, check=lambda: None):
    """No label argument/access. Float64 copy L2; equal computed cosine -> bank row."""
    x = np.array(features, dtype=np.float64, order='C', copy=True)
    rooms = physical_rooms(scenes)
    require(x.ndim == 2 and x.shape == (len(rooms), 256) and np.isfinite(x).all(), 'invalid 256D features')
    norm = np.linalg.norm(x, axis=1)
    require(np.all(norm > 0), 'zero source feature')
    x /= norm[:, None]
    n = len(x)
    candidates, similarities = np.empty((n, K), np.int64), np.empty((n, K), np.float64)
    for start in range(0, n, CHUNK):
        check()
        stop = min(start + CHUNK, n)
        scores = x[start:stop] @ x.T
        scores[rooms[start:stop, None] == rooms[None, :]] = -np.inf
        require(np.all(np.isfinite(scores).sum(1) >= K), 'fewer than eight legal cross-room centers')
        boundary = np.partition(scores, n - K, axis=1)[:, n - K]
        for local, row in enumerate(range(start, stop)):
            ids = np.flatnonzero(scores[local] >= boundary[local])
            ordered = np.lexsort((ids, -scores[local, ids]))[:K]
            selected = ids[ordered]
            candidates[row], similarities[row] = selected, scores[local, selected]
        check()
    require(np.all(rooms[candidates] != rooms[:, None]) and np.isfinite(similarities).all(), 'same physical room selected')
    return candidates, similarities


def load_identity(bank, source, manifest):
    with np.load(bank, allow_pickle=False) as archive:
        require(set(archive.files) == {'scene', 'point_id', 'coord', 'feat', 'label', 'patch'}, 'bank schema')
        identity = {key: archive[key] for key in ('scene', 'point_id', 'coord')}  # label stays unopened.
    with np.load(source, allow_pickle=False) as archive:
        require(set(archive.files) == {'row_index', 'scene', 'point_id', 'coord', 'prob', 'feat'}, 'source schema')
        data = {key: archive[key] for key in archive.files}
    ids, coords, scenes = (identity[k] for k in ('point_id', 'coord', 'scene'))
    require(ids.dtype == np.int64 and ids.shape == scenes.shape == (ROWS,) and np.all(ids >= 0)
            and coords.dtype == np.float32 and coords.shape == (ROWS, 3) and np.isfinite(coords).all(), 'bank row schema')
    require(len(set(zip(scenes.tolist(), ids.tolist()))) == ROWS, 'duplicate (scene,point_id)')
    rooms = physical_rooms(scenes)
    require(len(np.unique(scenes)) == 237 and len(np.unique(rooms)) == 191, 'scan/physical-room inventory')
    require(np.array_equal(data['row_index'], np.arange(ROWS, dtype=np.int64)), 'source global row order')
    for key in identity:
        require(data[key].dtype == identity[key].dtype and data[key].shape == identity[key].shape
                and data[key].tobytes() == identity[key].tobytes(), 'source/bank row identity differs: ' + key)
    require(set(scenes.tolist()) == set(manifest['memory_scenes']), 'manifest scene inventory')
    require(all(manifest['physical_scene_by_scene'][str(s)] == str(r) for s, r in zip(scenes, rooms)), 'physical room mapping')
    require(data['feat'].dtype == np.float32 and data['feat'].shape == (ROWS, 256)
            and np.isfinite(data['feat']).all(), 'source feature schema')
    p = data['prob']
    require(p.dtype == np.float32 and p.shape == (ROWS, CLASSES) and np.isfinite(p).all()
            and np.all((p >= 0) & (p <= 1)) and np.allclose(p.sum(1), 1, atol=1e-5, rtol=0), 'source p0 schema')
    return identity, data


def verify_seal(out):
    seal = json.loads((out / 'candidate_seal.json').read_text(encoding='utf-8'))
    require(seal['status'] == 'sealed' and seal['labels_read'] is False and seal['k'] == K
            and set(seal['files']) == {'candidates.npz'}, 'candidate seal incomplete')
    require(sha(out / 'candidates.npz') == seal['files']['candidates.npz'], 'candidate file changed')
    return seal


def load_labels_after_seal(out, bank, manifest):
    verify_seal(out)  # The only label reader is after saved candidates are sealed and rehashed.
    require(sha(bank) == BANK_SHA, 'bank changed before authorized label read')
    with np.load(bank, allow_pickle=False) as archive:
        y, scenes = archive['label'], archive['scene']
    require(y.dtype.kind in 'iu' and y.shape == (ROWS,) and np.all((y >= 0) & (y < CLASSES)), 'legal label range')
    require(np.array_equal(np.unique(y), np.arange(CLASSES)), 'all 57 classes required')
    for scene in np.unique(scenes):
        require(set(y[scenes == scene].tolist()).issubset(set(manifest['allowed_labels_by_scene'][str(scene)])),
                'label outside legal scene/class registration')
    return y


def coverage(labels, scenes, candidates, class_names, check=lambda: None):
    y, rooms = np.asarray(labels), physical_rooms(scenes)
    require(candidates.shape == (len(y), K), 'fixed top8 shape')
    hit = np.any(y[candidates] == y[:, None], axis=1)
    by_class, by_room = [], []
    for c in range(CLASSES):
        check()
        mask, entries = y == c, []
        for room in np.unique(rooms[mask]):
            selected = mask & (rooms == room)
            entries.append(dict(room=str(room), queries=int(selected.sum()), hits=int(hit[selected].sum()),
                                trueclass_top8_recall=float(hit[selected].mean())))
        by_class.append(dict(class_id=c, class_name=class_names[c], queries=int(mask.sum()),
                             hits=int(hit[mask].sum()), rooms=len(entries), trueclass_top8_recall=float(hit[mask].mean()),
                             class_room_macro_recall=float(np.mean([v['trueclass_top8_recall'] for v in entries])),
                             per_room=entries))
    for room in np.unique(rooms):
        selected = rooms == room
        absent = np.setdiff1d(np.arange(CLASSES), np.unique(y[~selected])).tolist()
        by_room.append(dict(room=str(room), queries=int(selected.sum()), hits=int(hit[selected].sum()),
                            trueclass_top8_recall=float(hit[selected].mean()), eligible_classes_absent_after_exclusion=absent,
                            queried_classes=np.unique(y[selected]).tolist(),
                            class_macro_recall=float(np.mean([hit[selected & (y == c)].mean() for c in np.unique(y[selected])]))))
    return dict(trueclass_top8_recall=float(hit.mean()), trueclass_top8_hits=int(hit.sum()),
                trueclass_top8_misses=int((~hit).sum()), class_macro_recall=float(np.mean([v['trueclass_top8_recall'] for v in by_class])),
                class_room_macro_recall=float(np.mean([v['class_room_macro_recall'] for v in by_class])),
                per_class=by_class, per_physical_room=by_room)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('bank', 'manifest', 'source-support', 'out-dir'):
        parser.add_argument('--' + flag, required=True)
    args = parser.parse_args(argv)
    paths = {name: Path(getattr(args, name)).resolve() for name in ('bank', 'manifest', 'source_support')}
    out = Path(args.out_dir).resolve()
    require(not out.exists(), 'fresh output directory required; no overwrite')
    require(all(out != p and out not in p.parents and p not in out.parents for p in paths.values()), 'output overlaps inputs')
    out.mkdir(parents=True)
    started, lock, finished = time.monotonic(), threading.RLock(), threading.Event()
    def check():
        if time.monotonic() - started >= BUDGET:
            raise TimeoutError('fixed 60 second CPU budget exceeded')
    def expired():
        with lock:
            if finished.is_set():
                return
            try:
                write_json(out / 'timeout.json', dict(status='timeout', completed=False, elapsed_seconds=time.monotonic()-started))
            finally:
                os._exit(2)
    timer = threading.Timer(BUDGET, expired)
    timer.daemon = True
    timer.start()
    try:
        expected = dict(bank=BANK_SHA, manifest=MANIFEST_SHA, source_support=SOURCE_SHA)
        for name, path in paths.items():
            require(sha(path) == expected[name], 'fixed input SHA mismatch: ' + name)
        code = {name: sha(Path(__file__).with_name(name)) for name in ('candidate_probe.py', 'test_candidate_probe.py')}
        manifest = json.loads(paths['manifest'].read_text(encoding='utf-8'))
        require(manifest['status'] == 'completed' and manifest['control_memory_sha256'] == BANK_SHA
                and manifest['control_nodes'] == ROWS and manifest['num_classes'] == CLASSES
                and manifest['num_base'] == 12 and manifest['seed'] == 20261106, 'manifest contract')
        identity, source = load_identity(paths['bank'], paths['source_support'], manifest)
        check()
        selection_started = time.monotonic()
        with threadpool_limits(limits=4, user_api='blas'):
            threads = threadpool_info()
            require(bool(threads) and all(v['num_threads'] == 4 for v in threads if v['user_api'] == 'blas'), 'CPU4 BLAS required')
            candidates, similarities = select_top8(source['feat'], identity['scene'], check)
        selection_s = time.monotonic() - selection_started
        with (out / 'candidates.npz').open('xb') as stream:
            np.savez(stream, query_row=np.arange(ROWS, dtype=np.int64), candidate_row=candidates, sim=similarities,
                     source_p0=source['prob'], source_feat=source['feat'], **identity)
        candidate_sha = sha(out / 'candidates.npz')
        write_json(out / 'candidate_seal.json', dict(status='sealed', k=K, chunk=CHUNK, labels_read=False,
            files={'candidates.npz': candidate_sha}, input_sha256={str(paths[k]): v for k, v in expected.items()},
            source_sha256=code, selection_seconds=selection_s, feature_source='N7 complete-source same-forward 256D features',
            rule='float64 L2(copy) cosine; exclude all scans/classes in query physical room; ties by global bank row'))
        seal_sha = sha(out / 'candidate_seal.json')
        check()
        labels = load_labels_after_seal(out, paths['bank'], manifest)
        with np.load(out / 'candidates.npz', allow_pickle=False) as archive:
            saved_candidates = archive['candidate_row']
            require(np.array_equal(saved_candidates, candidates), 'saved candidates differ')
        result = coverage(labels, identity['scene'], saved_candidates, manifest['class_names'], check)
        for name, path in paths.items():
            require(sha(path) == expected[name], 'input changed during probe: ' + name)
        for name, digest in code.items():
            require(sha(Path(__file__).with_name(name)) == digest, 'source changed during probe')
        verify_seal(out)
        require(sha(out / 'candidate_seal.json') == seal_sha, 'seal changed after scoring')
        result.update(status='completed', diagnostic_only=True, method_success=False, formal_eligible=False,
            k=K, rows=ROWS, scans=237, physical_rooms=191, classes=CLASSES, labels_read_only_after_seal=True,
            candidate_seal_sha256=seal_sha, candidate_npz_sha256=candidate_sha, source_sha256=code,
            input_sha256={str(paths[k]): v for k, v in expected.items()}, cpu_threads=4, threadpools=threads,
            selection_seconds=selection_s, numpy_version=np.__version__, gpu_used=False, model_executed=False,
            new_raw_GT_read=False, selection_used_query_labels=False, source_encoder_seen=True, module_seen=True,
            exposure='All rows are the exposed legal training/registered support bank; this is module-seen and source-encoder-seen diagnostic.',
            limitations=['Coverage of fixed feature-selected centers only, not segmentation or geometric correspondence accuracy.',
                         'A true class absent from top8 does not by itself prove geometry invalid; no new method was scored.',
                         'No K/layer/temperature or output was selected using these labels.'])
        with lock:
            check()
            result['elapsed_seconds'] = time.monotonic() - started
            write_json(out / 'coverage.json', result)
            write_json(out / 'run.json', dict(status='completed', completed=True, budget_seconds=BUDGET,
                elapsed_seconds=time.monotonic()-started, coverage_sha256=sha(out/'coverage.json'), diagnostic_only=True))
            check()
            finished.set()
        print(json.dumps({k: result[k] for k in ('trueclass_top8_recall', 'class_macro_recall', 'class_room_macro_recall',
                                                'selection_seconds', 'elapsed_seconds', 'candidate_seal_sha256')}))
        return 0
    except Exception as error:
        with lock:
            write_json(out / 'failure.json', dict(status='timeout' if isinstance(error, TimeoutError) else 'failed',
                completed=False, elapsed_seconds=time.monotonic()-started, error=str(error), traceback=traceback.format_exc()))
            finished.set()
        raise
    finally:
        timer.cancel()


if __name__ == '__main__':
    sys.exit(main())
