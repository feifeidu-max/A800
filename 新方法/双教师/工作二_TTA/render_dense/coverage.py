#!/usr/bin/env python3
"""N20-B CPU-only fixed-camera support coverage; geometry seal precedes labels."""
import time
_ENTRY = time.monotonic()
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import threading
import traceback
import zipfile
import numpy as np
sys.dont_write_bytecode = True
ROWS, SCANS, ROOMS, CLASSES, BASE, INNER = 7135, 237, 191, 57, 12, 1200
BANK_SHA = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
RENDERER_SHA = '1399266aaabfe14dcfca28718ea6fc137c4645f1e50dec84c12729d71ce70063'
MUTABLE = {'summary.json', 'run.json', 'progress.json', 'snapshot_seal.json'}


def need(ok, message):
    if not bool(ok): raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''): h.update(block)
    return h.hexdigest()


def write(path, value, arrays=False, replace=False):
    path = Path(path); target = path.with_name(path.name + '.tmp') if replace else path
    if arrays: need(all(isinstance(v, np.ndarray) and v.dtype.kind != 'O' for v in value.values()), 'no-pickle NPZ arrays required')
    with target.open('xb' if arrays else 'x', **({} if arrays else {'encoding': 'utf-8'})) as stream:
        if arrays: np.savez(stream, **value)
        else: json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
        stream.flush(); os.fsync(stream.fileno())
    if replace: os.replace(target, path)


def append(path, value):
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, allow_nan=False) + '\n'); stream.flush(); os.fsync(stream.fileno())


class Terminal:
    def __init__(self, out, started=None):
        self.out, self.started = Path(out), time.monotonic() if started is None else started
        self.lock, self.expired, self.finished = threading.RLock(), threading.Event(), False
    def check(self):
        need(not self.finished, 'terminal already finished')
        if self.expired.is_set() or time.monotonic() - self.started >= INNER: raise TimeoutError('N20-B inner1200 budget exhausted')
    def progress(self, phase, index):
        with self.lock:
            self.check(); write(self.out/'progress.json', dict(status='running', phase=phase, index=index, total=SCANS,
                elapsed_seconds=time.monotonic()-self.started), replace=True)
    def expire(self, interrupt=None):
        with self.lock:
            if self.finished: return
            self.expired.set()
        if interrupt is None:
            import _thread
            interrupt = _thread.interrupt_main
        interrupt()
    def finish(self, result, error=None):
        with self.lock:
            if self.finished: return False
            if error is None:
                try: self.check(); verify_seal(self.out, 'snapshot_seal.json')
                except BaseException as problem: error = problem
            record = dict(result, status='timeout' if isinstance(error, TimeoutError) else 'failed' if error else 'completed',
                completed=error is None, decision='stop' if error else result['decision'], coverage_eligible=False if error else result['coverage_eligible'],
                method_success=False, automatic_next_stage=False, formal_eligible=False, semantic_evaluation=False,
                GT_read=False, p0_read=False, RGB_read=False, DINO_executed=False, phase='complete', index=SCANS if error is None else result.get('index', 0),
                total=SCANS, elapsed_seconds=time.monotonic()-self.started)
            if error is not None: record['primary_error'] = dict(type=type(error).__name__, message=str(error), traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
            failures = []
            for name in ('summary.json', 'run.json', 'progress.json'):
                try: write(self.out/name, record, replace=True)
                except BaseException as problem: failures.append(name + ': ' + repr(problem))
            if failures:
                record.update(status='failed', completed=False, decision='stop', coverage_eligible=False, secondary_errors=failures)
                for name in ('summary.json', 'run.json', 'progress.json'):
                    try: write(self.out/name, record, replace=True)
                    except BaseException as problem: print('secondary terminal write: '+repr(problem), file=sys.stderr)
            self.finished = True
            return bool(record['completed'])


def verify_seal(out, name):
    out = Path(out); receipt = json.loads((out/name).read_text(encoding='utf-8'))
    need(receipt['status'] == 'sealed' and set(receipt['files']).isdisjoint(MUTABLE | {name}), 'seal metadata')
    for member, digest in receipt['files'].items():
        need(Path(member).name == member and not (out/member).is_symlink() and sha(out/member) == digest, 'sealed artifact changed: '+member)
    return receipt


def renderer_module(path, expected):
    need(expected == RENDERER_SHA and not Path(path).is_symlink() and sha(path) == expected, 'frozen renderer SHA mismatch')
    spec = importlib.util.spec_from_file_location('_n20b_fixed_renderer', path); module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    need(module.WIDTH == 640 and module.HEIGHT == 480 and module.NEAR == .1 and
         np.array_equal(module.K, [[320.,0.,319.5],[0.,320.,239.5],[0.,0.,1.]]), 'fixed renderer geometry changed')
    return module


def bank_identity(path, meta):
    with np.load(path, allow_pickle=False) as bank:
        need(set(bank.files) == {'scene','point_id','coord','feat','patch','label'}, 'bank schema')
        identity = {key: bank[key] for key in ('scene','point_id','coord')}
    scene, ids, coord = (identity[k] for k in ('scene','point_id','coord'))
    need(scene.dtype.kind == 'U' and scene.shape == ids.shape == (ROWS,) and ids.dtype == np.int64 and np.all(ids >= 0) and
         coord.dtype == np.float32 and coord.shape == (ROWS,3) and np.isfinite(coord).all(), 'bank identity schema')
    need(all(re.fullmatch(r'scene\d{4}_\d{2}', str(s)) for s in scene) and len(set(zip(scene.tolist(),ids.tolist()))) == ROWS, 'unique authorized point identity')
    scenes = np.unique(scene); physical = meta['physical_scene_by_scene']
    need(len(scenes) == SCANS and set(scenes) == set(physical) == set(meta['allowed_labels_by_scene']) and
         all(physical[str(s)] == str(s)[:9] for s in scenes) and len(set(physical.values())) == ROOMS, 'manifest physical rooms/scans')
    need(meta['control_memory_sha256'] == BANK_SHA and meta['control_nodes'] == ROWS and meta['num_classes'] == CLASSES and meta['num_base'] == BASE, 'frozen manifest identity')
    classes = meta['classes']; need(len(classes) == len(meta['class_names']) == CLASSES, 'canonical class inventory')
    need(all(c['class_id'] == i and c['name'] == meta['class_names'][i] and c['is_base'] == (i < BASE) for i,c in enumerate(classes)) and
         len({c['raw_class_id'] for c in classes}) == CLASSES, 'canonical class/column/base order')
    identity['room'] = np.asarray([physical[str(s)] for s in scene]); return identity, scenes


def scene_geometry(renderer, coord, bank_coord, ids):
    need(coord.dtype == np.float32 and coord.ndim == 2 and coord.shape[1] == 3 and len(coord) > 0 and np.isfinite(coord).all(), 'coord must be finite float32[N,3]')
    need(ids.dtype == np.int64 and np.all((ids >= 0) & (ids < len(coord))), 'support point ID outside original scene')
    selected = coord[ids]; need(selected.dtype == bank_coord.dtype and selected.shape == bank_coord.shape and selected.tobytes() == bank_coord.tobytes(), 'bank/raw coordinate mismatch')


def render_support(renderer, coord, inverse, ids):
    projected, stats = renderer.project(coord, inverse, renderer.K, 640, 480, .1)
    # Dummy zeros only satisfy the original rasterizer signature; real color is never read or saved.
    raster = renderer.rasterize_sort(projected, np.zeros((len(coord),3), np.uint8), 640, 480)
    owner, depth = raster['owner_id'], raster['depth']; reference_owner, reference_depth = renderer.reference_zbuffer(projected, 640, 480)
    need(np.array_equal(owner, reference_owner) and np.array_equal(depth, reference_depth), 'independent two-zbuffer exact mismatch')
    valid = owner >= 0; v,u = np.nonzero(valid); lookup = np.full(len(coord), -1, np.int64); lookup[ids] = np.arange(len(ids))
    local = lookup[owner[valid]]; keep = local >= 0
    pairs = np.unique(np.column_stack((local[keep], (v[keep]//14)*46+u[keep]//14)), axis=0)
    counts = np.bincount(pairs[:,0], minlength=len(ids)).astype(np.int64)
    stats.update(valid_pixels=int(valid.sum()), visible_original_points=len(np.unique(owner[valid])), support_points=len(ids), visible_support_points=int((counts>0).sum()),
        owner_sha256=hashlib.sha256(owner.tobytes()).hexdigest(), depth_sha256=hashlib.sha256(depth.tobytes()).hexdigest(),
        two_zbuffers_exact=True, dummy_zero_rgb=True, real_RGB_read=False)
    return dict(visible_mask=counts>0, point_patch_count=counts, patch_offsets=np.r_[0,np.cumsum(counts)], patch_index=pairs[:,1].astype(np.int64)), stats


def labels_at(path):
    """All authorized support rows, only after geometry seal; no query/val labels."""
    with zipfile.ZipFile(path) as archive, archive.open('label.npy') as stream:
        version = np.lib.format.read_magic(stream); need(version in ((1,0),(2,0)), 'label NPY version')
        header = np.lib.format.read_array_header_1_0 if version == (1,0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = header(stream); need(shape == (ROWS,) and not fortran and dtype.kind in 'iu', 'authorized label schema')
        raw = stream.read(ROWS*dtype.itemsize); need(len(raw) == ROWS*dtype.itemsize, 'truncated support labels')
        labels = np.frombuffer(raw, dtype=dtype).astype(np.int64)
    need(np.all((labels >= 0) & (labels < CLASSES)), 'canonical support label range/ignore forbidden'); return labels


def inventory(labels, identity, visible, meta):
    need(labels.shape == visible.shape == (ROWS,) and visible.dtype == bool, 'inventory row alignment')
    for scene in np.unique(identity['scene']):
        need(set(map(int, labels[identity['scene'] == scene])).issubset(set(meta['allowed_labels_by_scene'][str(scene)])), 'unauthorized support label')
    need(np.array_equal(np.unique(labels), np.arange(CLASSES)), 'complete canonical support classes required')
    room_count = [len(np.unique(identity['room'][visible & (labels == c)])) for c in range(CLASSES)]
    missing = {str(room): sorted(set(range(CLASSES))-set(labels[visible & (identity['room'] != room)].tolist())) for room in np.unique(identity['room'])}
    passed = all(n >= 2 for n in room_count); deletion = all(not v for v in missing.values())
    need(passed == deletion, 'two-room/delete-one-room equivalence failed')
    return dict(coverage_eligible=passed, decision='coverage_pass' if passed else 'stop', visible_class_room_count=room_count,
        visible_class_point_count=np.bincount(labels[visible], minlength=CLASSES).tolist(), insufficient_classes=[c for c,n in enumerate(room_count) if n < 2],
        missing_classes_after_room_deletion={r:v for r,v in missing.items() if v}, inventory_only=True, semantic_evaluation=False)


def execute(args, terminal):
    started = time.perf_counter(); paths = {k: Path(getattr(args,k)).absolute() for k in ('renderer','bank','bank_manifest','protocol')}
    paths['worker'] = Path(__file__).absolute()
    need(args.bank_sha256 == BANK_SHA and args.bank_manifest_sha256 == MANIFEST_SHA, 'fixed bank/manifest SHA required')
    expected = dict(renderer=args.renderer_sha256, bank=BANK_SHA, bank_manifest=MANIFEST_SHA, protocol=args.protocol_sha256, worker=args.worker_sha256)
    need(all(isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v) for v in expected.values()), 'full SHA bindings required')
    def bind(path, digest=None):
        path = Path(path).absolute(); actual = sha(path)
        need(digest is None or actual == digest, 'input SHA mismatch: '+str(path)); need(str(path) not in inputs or inputs[str(path)] == actual, 'input changed: '+str(path))
        inputs[str(path)] = actual; return actual
    inputs = {}; [bind(paths[k],v) for k,v in expected.items()]
    renderer = renderer_module(paths['renderer'], args.renderer_sha256); meta = json.loads(paths['bank_manifest'].read_text(encoding='utf-8'))
    identity, scenes = bank_identity(paths['bank'], meta); inverse, poses = [], []
    for i,scene in enumerate(scenes):
        terminal.check(); path = Path(args.pose_root)/str(scene)/'pose/00000.txt'; digest = bind(path)
        t = np.loadtxt(path, dtype=np.float64); inv, checked = renderer.validate_camera(t); bind(path,digest)
        poses.append(t); inverse.append(inv); append(terminal.out/'poses.jsonl',dict(scene=str(scene), path=str(path), sha256=digest, checks=checked)); terminal.progress('poses',i+1)
    write(terminal.out/'poses.npz',dict(scene=scenes, camera_to_world=np.asarray(poses), world_to_camera=np.asarray(inverse)), arrays=True)
    count = np.zeros(ROWS,np.int64); members = [np.empty(0,np.int64) for _ in range(ROWS)]
    for i,scene in enumerate(scenes):
        terminal.check(); tick = time.perf_counter(); rows = np.flatnonzero(identity['scene'] == scene)
        path = Path(args.data_root)/'train'/str(scene)/'coord.npy'; digest = bind(path); coord = np.load(path, mmap_mode='r', allow_pickle=False)
        try:
            scene_geometry(renderer, coord, identity['coord'][rows], identity['point_id'][rows])
            local, stats = render_support(renderer, coord, inverse[i], identity['point_id'][rows])
            count[rows] = local['point_patch_count']
            for j,row in enumerate(rows): members[row] = local['patch_index'][local['patch_offsets'][j]:local['patch_offsets'][j+1]].copy()
            write(terminal.out/('scene_'+str(scene)+'.npz'),dict(row_index=rows, **local), arrays=True); bind(path,digest)
            stats.update(scene=str(scene), coord_path=str(path), coord_sha256=digest, seconds=time.perf_counter()-tick)
            append(terminal.out/'scene_statistics.jsonl',stats); terminal.progress('geometry',i+1)
        finally:
            if getattr(coord,'_mmap',None) is not None: coord._mmap.close()
            del coord
    visible = count > 0; coverage = dict(identity, row_index=np.arange(ROWS,dtype=np.int64), visible_mask=visible,
        point_patch_count=count, patch_offsets=np.r_[0,np.cumsum(count)], patch_index=np.concatenate(members))
    write(terminal.out/'coverage.npz',coverage,arrays=True)
    for path,digest in list(inputs.items()): terminal.check(); bind(path,digest)
    write(terminal.out/'input_identity.json',dict(input_sha256=inputs, code_inputs=expected, bank_members_read=['scene','point_id','coord'],
        color_read=False, labels_read=False, p0_read=False, geometry_rules='original fixed N6 00000 camera, 3x3 splat and exact depth/raw-ID competition',
        data_root=str(args.data_root),pose_root=str(args.pose_root)))
    names = sorted(p.name for p in terminal.out.iterdir() if p.name not in MUTABLE)
    write(terminal.out/'geometry_seal.json',dict(status='sealed',labels_read=False,scans_completed=len(scenes),inputs=expected,files={n:sha(terminal.out/n) for n in names}))
    terminal.check(); geometry = verify_seal(terminal.out,'geometry_seal.json'); need(geometry['scans_completed'] == SCANS, 'all geometry must be sealed before labels')
    bind(paths['bank'],BANK_SHA); terminal.progress('inventory',SCANS); labels = labels_at(paths['bank'])
    result = inventory(labels,identity,visible,meta); write(terminal.out/'inventory.json',result)
    write(terminal.out/'inventory.npz',dict(row_index=coverage['row_index'], label=labels, visible_mask=visible),arrays=True)
    bind(paths['bank'],BANK_SHA); verify_seal(terminal.out,'geometry_seal.json')
    write(terminal.out/'cost.json',dict(total_before_seal_seconds=time.perf_counter()-started, inner_budget_seconds=INNER,
        CPU_threads=4,GPU_used=False,raw_RGB_read=False,geometry_only=True))
    names = sorted(p.name for p in terminal.out.iterdir() if p.name not in MUTABLE)
    write(terminal.out/'snapshot_seal.json',dict(status='sealed',inputs=expected, geometry_seal_sha256=sha(terminal.out/'geometry_seal.json'),
        support_labels_read_after_geometry_seal=True,semantic_evaluation=False,files={n:sha(terminal.out/n) for n in names}))
    result.update(visible_support_points=int(visible.sum()),support_points=ROWS,scans=SCANS,physical_rooms=ROOMS,
        geometry_seal_sha256=sha(terminal.out/'geometry_seal.json'),snapshot_seal_sha256=sha(terminal.out/'snapshot_seal.json'))
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('renderer','renderer-sha256','bank','bank-sha256','bank-manifest','bank-manifest-sha256','data-root','pose-root','protocol','protocol-sha256','worker-sha256','out-dir'): p.add_argument('--'+key, required=True)
    return p


def main(argv=None):
    args = parser().parse_args(argv); need(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and all(os.environ.get(k) == '4' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')), 'CPU4, CUDA_VISIBLE_DEVICES empty required')
    out = Path(args.out_dir).absolute(); need(not out.exists(),'fresh output directory required'); out.mkdir(parents=True,exist_ok=False)
    terminal = Terminal(out,started=_ENTRY if argv is None else None); timer = threading.Timer(max(.001,INNER-(time.monotonic()-terminal.started)),terminal.expire); timer.daemon=True; timer.start()
    result,error = {},None
    try: terminal.check(); result=execute(args,terminal); terminal.check()
    except BaseException as problem:
        error = TimeoutError('N20-B inner1200 budget exhausted') if isinstance(problem,KeyboardInterrupt) and terminal.expired.is_set() else problem
        if error is not problem: error.__traceback__ = problem.__traceback__
    finally: timer.cancel(); completed=terminal.finish(result,error)
    return 0 if completed else 2 if terminal.expired.is_set() or isinstance(error,TimeoutError) else 1


if __name__ == '__main__': raise SystemExit(main())
