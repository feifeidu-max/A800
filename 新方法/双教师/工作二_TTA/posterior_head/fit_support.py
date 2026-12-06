#!/usr/bin/env python3
"""N11 restricted-head single-fold engineering cost only; never score held labels.

Whole-room train CE: class mass 1 (total 57), room/point balanced, divided by
actual visit counts inside the frozen operator. No OOF loop or automatic next stage.
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[_key] = '4'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re
import sys
import threading
import time
import zipfile
import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

ROWS, SCANS, ROOMS, CLASSES, BUDGET = 7135, 237, 191, 57, 1800
LAPLACE_SHA = 'c693d3ae44fa39b47368b94ca1ebcca42a7f789ca565d6e41be539467964d835'
BANK_SHA = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
BASIS_SHA = '48d4c10328ed489e552d756b68ee91cdc0744d51827e514fd92ad6b35213778d'
ROOT_FILES = {'runtime.json', 'state.json', 'input_identity.json', 'head_state.npz', 'basis.npz'}
KEYS = {'projected_base', 'projected_novel', 'source_logits', 'bank_row_index', 'fragment_index', 'point_id',
        'local_index', 'visit_count', 'selected_bank_row_index', 'selected_point_id', 'selected_visit_count', 'source_prob'}
BRANCHES = ('source', 'same_MAP', 'diagonal_eta', 'joint')
SCIENCE = dict(model='restricted_eta92_source_anchor', base_dim=2, novel_dim=90, prior_precision=1.,
    class_mass=1., total_effective_weight=57., visit_weight='point_weight / actual_countvisits',
    maxiter=100, gtol=1e-6, ftol=1e-12, maxabs_gradient=1e-5, samples=128, sobol_seed=20261107,
    diagonal='diag(diag(full_MAP_covariance)) in the frozen eta basis')


def need(ok, message):
    if not bool(ok): raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''): h.update(block)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    temporary = path.with_name(path.name + '.tmp')
    try:
        with temporary.open('x', encoding='utf-8') as stream: json.dump(value, stream, indent=2, allow_nan=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists(): temporary.unlink()


def checked_files(root, files, check):
    for name, digest in files.items():
        check(); part = PurePosixPath(name); path = root
        need(not part.is_absolute() and '\\' not in name and ':' not in name
             and all(p not in ('', '.', '..') for p in name.split('/')), 'unsafe sealed path')
        need(not root.is_symlink(), 'symlink cache root')
        for piece in part.parts:
            path = path / piece; need(not path.is_symlink(), 'symlink sealed path')
        need(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest) and sha(path) == digest, 'sealed SHA mismatch: ' + name)


def labels_at(bank, mask):
    """Only selected label values are interpreted; ZIP may decompress skipped bytes."""
    selected = np.flatnonzero(mask)
    with zipfile.ZipFile(bank) as archive, archive.open('label.npy') as stream:
        version = np.lib.format.read_magic(stream)
        need(version in ((1, 0), (2, 0)), 'unsupported label header')
        header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, order, dtype = header(stream)
        need(shape == mask.shape and not order and dtype.kind in 'iu', 'bank label schema')
        start = stream.tell(); result = np.empty(len(selected), np.int64)
        cuts = np.r_[0, np.flatnonzero(np.diff(selected) != 1) + 1, len(selected)]
        for a, b in zip(cuts[:-1], cuts[1:]):
            if a == b: continue
            stream.seek(start + int(selected[a]) * dtype.itemsize)
            raw = stream.read(int(b-a) * dtype.itemsize); need(len(raw) == (b-a)*dtype.itemsize, 'truncated labels')
            result[a:b] = np.frombuffer(raw, dtype=dtype)
    need(np.all((result >= 0) & (result < CLASSES)), 'unauthorized train label')
    return result


def balanced_weights(labels, train_rooms):
    labels, train_rooms = np.asarray(labels), np.asarray(train_rooms)
    need(labels.shape == train_rooms.shape and labels.dtype.kind in 'iu', 'train label/room shape')
    weights = np.zeros(len(labels), np.float64); class_rooms = []
    for c in range(CLASSES):
        members = np.unique(train_rooms[labels == c]); need(len(members) > 0, 'class absent after whole-room exclusion')
        class_rooms.append(len(members))
        for room in members:
            mask = (labels == c) & (train_rooms == room); weights[mask] = 1. / (len(members) * int(mask.sum()))
        need(abs(float(weights[labels == c].sum()) - 1) <= 1e-12, 'class mass differs from one')
    need(abs(float(weights.sum()) - 57.) <= 1e-10, 'effective mass must be 57')
    return weights, class_rooms


def plan_fold(rooms, visit_rows):
    counts = np.bincount(visit_rows, minlength=len(rooms))
    need(len(counts) == len(rooms) and np.all(counts > 0), 'point visit coverage')
    totals = {str(room): int(counts[rooms == room].sum()) for room in np.unique(rooms)}
    held = min(totals, key=lambda room: (totals[room], room))
    return dict(held_room=held, held_visits=totals[held], train_visits=int(counts.sum())-totals[held],
                rule='minimum held-room visits; exact ties ascending physical room', room_visit_counts=totals)


def load_cache(args, check):
    cache = Path(args.cache_dir)
    need(sha(args.bank) == BANK_SHA and sha(args.bank_manifest) == MANIFEST_SHA, 'fixed bank identity')
    need(sha(cache/'seal.json') == args.cache_seal_sha256, 'explicit cache seal SHA mismatch')
    manifest, seal, summary = read(args.bank_manifest), read(cache/'seal.json'), read(cache/'summary.json')
    need(manifest['status'] == 'completed' and manifest['control_memory_sha256'] == BANK_SHA, 'bank manifest')
    with np.load(args.bank, allow_pickle=False) as source: identity = {k: source[k] for k in ('scene','point_id','coord')}
    scenes = sorted(set(identity['scene'].tolist())); rooms = np.asarray([str(s)[:9] for s in identity['scene']])
    need(len(rooms) == ROWS and len(scenes) == SCANS and len(np.unique(rooms)) == ROOMS
         and all(re.fullmatch(r'scene\d{4}_\d{2}', str(s)) for s in scenes), '7135/237/191 identity')
    expected = ROOT_FILES | {'scenes/%s/%s' % (s,n) for s in scenes for n in ('projected.npz','parity.json','seal.json')}
    need(len(expected) == 716 and set(seal['files']) == expected and seal['status'] == 'sealed'
         and seal['full_cache_completed'] is True and seal['labels_read'] is False, 'complete 716-file cache seal')
    need(summary['status'] == 'completed' and summary['completed'] is True and summary['full_cache_completed'] is True
         and summary['labels_read'] is False and summary['seal_sha256'] == args.cache_seal_sha256
         and summary['artifact_sha256'] == seal['files'], 'cache completed summary')
    checked_files(cache, seal['files'], check)
    state, info, runtime = (read(cache/n) for n in ('state.json','input_identity.json','runtime.json'))
    need(state['model_before'] == state['model_after'] == runtime['source_model_state'] == MODEL_SHA
         and state['parameters_and_buffers_unchanged'] is True and state['rng_backend_before'] == state['rng_backend_after'], 'model/state receipt')
    need(info['bank_geometry_only'] is True and info['labels_read'] is False and info['all_inputs_unchanged'] is True
         and info['scenes'] == scenes and info['point_rows_exactly_once'] == ROWS and seal['files']['basis.npz'] == BASIS_SHA, 'input/basis identity')
    proofs = {scene: read(cache/('scenes/'+scene+'/parity.json')) for scene in scenes}
    total = sum(p['selected_visits'] for p in proofs.values())
    data = dict(base=np.empty((total,12,2),np.float32), novel=np.empty((total,45,90),np.float32),
                z0=np.empty((total,57),np.float32), row=np.empty(total,np.int64), p0=np.empty((ROWS,57),np.float32))
    covered = np.zeros(ROWS,bool); offset = 0
    for scene in scenes:
        check(); proof = proofs[scene]; folder = cache/'scenes'/scene
        ss = read(folder/'seal.json')
        need(ss['status'] == 'sealed' and ss['labels_read'] is False and set(ss['files']) == {'projected.npz','parity.json'}
             and all(ss['files'][n] == seal['files']['scenes/'+scene+'/'+n] for n in ss['files']), 'scene seal binding')
        need(proof['passed'] is True and proof['labels_read'] is False and proof['model_before'] == proof['model_after'] == MODEL_SHA, 'scene proof')
        with np.load(folder/'projected.npz', allow_pickle=False) as archive:
            need(set(archive.files) == KEYS, 'twelve-field projected schema'); part = {k: archive[k] for k in archive.files}
        points = part['selected_bank_row_index']; rows = part['bank_row_index']; size = len(rows); stop = offset+size
        need(points.dtype == rows.dtype == np.int64 and np.array_equal(points,np.flatnonzero(identity['scene'] == scene))
             and np.array_equal(part['selected_point_id'],identity['point_id'][points]) and not covered[points].any(), 'selected bank identity')
        need(size == proof['selected_visits'] and size > 0 and np.all(np.isin(rows,points))
             and np.array_equal(part['point_id'],identity['point_id'][rows]), 'visit bank identity')
        need(part['selected_visit_count'].dtype == np.int32 and np.array_equal(np.bincount(rows,minlength=ROWS)[points],part['selected_visit_count']), 'visit counts')
        for target,key,shape in (('base','projected_base',(size,12,2)),('novel','projected_novel',(size,45,90)),('z0','source_logits',(size,57))):
            need(part[key].dtype == np.float32 and part[key].shape == shape and np.isfinite(part[key]).all(), 'projected shape/finite')
            data[target][offset:stop] = part[key]
        p0 = part['source_prob']; need(p0.dtype == np.float32 and p0.shape == (len(points),57) and np.isfinite(p0).all()
             and np.all((p0 >= 0)&(p0 <= 1)) and np.max(np.abs(p0.sum(1,dtype=np.float64)-1)) <= 1e-5, 'source p0')
        data['row'][offset:stop] = rows; data['p0'][points] = p0; covered[points] = True; offset = stop
    need(covered.all() and offset == total, 'full cache coverage')
    return data, rooms, identity, manifest, seal


def perform_cost(data, rooms, bank, manifest, operator, out, check):
    plan = plan_fold(rooms,data['row']); held = rooms == plan['held_room']; train = ~held
    train_rows, held_rows = np.flatnonzero(train), np.flatnonzero(held)
    np.savez(out/'split.npz', train_rows=train_rows, held_rows=held_rows)
    write(out/'split_seal.json',dict(plan=plan,files={'split.npz':sha(out/'split.npz')},labels_read=False,science=SCIENCE))
    check(); labels = labels_at(bank,train)  # Held label values are never interpreted.
    if manifest is not None:
        for scene in np.unique(manifest['scene'][train]):
            mask = manifest['scene'][train] == scene
            need(set(labels[mask]).issubset(set(manifest['allowed_labels_by_scene'][str(scene)])), 'train label authorization')
    weights, class_rooms = balanced_weights(labels,rooms[train])
    train_visit, held_visit = train[data['row']], held[data['row']]
    train_map, held_map = np.full(len(rooms),-1,np.int64), np.full(len(rooms),-1,np.int64)
    train_map[train_rows] = np.arange(len(train_rows)); held_map[held_rows] = np.arange(len(held_rows))
    training = tuple(data[k][train_visit] for k in ('base','novel','z0')) + (train_map[data['row'][train_visit]],)
    testing = tuple(data[k][held_visit] for k in ('base','novel','z0')) + (held_map[data['row'][held_visit]],)
    anchor = operator.posterior_predict(*testing,np.zeros(92),deadline_check=check)
    error = float(np.max(np.abs(anchor['prob']-data['p0'][held_rows])))
    need(error <= 1e-6 and np.array_equal(anchor['prob'].argmax(1),data['p0'][held_rows].argmax(1)), 'held eta0 aggregation parity')
    fitted = operator.fit_map(*training,labels,weights,1.,deadline_check=check)
    np.savez(out/'coefficients.npz',eta=fitted['eta'],hessian=fitted['hessian'],covariance=fitted['covariance'],train_weights=weights,train_rows=train_rows)
    predictions = [data['p0'][held_rows].astype(np.float64)]; timings = {}
    for name,cov,diagonal in (('same_MAP',None,False),('diagonal_eta',fitted['covariance'],True),('joint',fitted['covariance'],False)):
        started = time.perf_counter(); value = operator.posterior_predict(*testing,fitted['eta'],cov,diagonal=diagonal,deadline_check=check)
        predictions.append(value['prob']); timings[name] = dict(seconds=time.perf_counter()-started,samples=value['sample_count'])
    np.savez(out/'held_predictions.npz',branch=np.asarray(BRANCHES),prob=np.asarray(predictions),pred=np.asarray(predictions).argmax(2),bank_row=held_rows,room=rooms[held_rows])
    diagnostics = {k:v for k,v in fitted.items() if k not in ('eta','hessian','covariance')}
    write(out/'fit.json',dict(fit=diagnostics,plan=plan,science=SCIENCE,train_class_rooms=class_rooms,
        held_labels_read=False,held_scored=False,anchor_maxabs=error,prediction_timing=timings))
    return dict(plan=plan,fit=diagnostics,prediction_timing=timings,anchor_maxabs=error,
                train_points=len(train_rows),held_points=len(held_rows),train_class_rooms=class_rooms,
                dense_subset_array_bytes=sum(v.nbytes for v in training+testing))


class Terminal:
    def __init__(self,out):
        self.out,self.started,self.lock,self.finished = out,time.monotonic(),threading.RLock(),threading.Event()
    def check(self):
        if time.monotonic()-self.started >= BUDGET: raise TimeoutError('fixed CPU1800 budget exceeded')
    def fail(self,error):
        result=dict(status='timeout' if isinstance(error,TimeoutError) else 'failed',completed=False,decision='stop',
            held_labels_read=False,held_scored=False,method_success=False,formal_eligible=False,automatic_next_stage=False,error=str(error))
        for name in ('summary.json','run.json','progress.json'):
            try: write(self.out/name,result)
            except Exception as problem: print(str(problem),file=sys.stderr)
    def expire(self):
        with self.lock:
            if not self.finished.is_set():
                try: self.fail(TimeoutError('fixed CPU1800 budget exceeded'))
                finally: os._exit(124)
    def complete(self,result):
        with self.lock:
            self.check(); result.update(status='completed',completed=True,decision='cost_completed',elapsed_seconds=time.monotonic()-self.started)
            for name in ('summary.json','run.json','progress.json'): write(self.out/name,result)
            self.check(); self.finished.set()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache-dir','cache-seal-sha256','bank','bank-manifest','laplace-path','out-dir'): parser.add_argument('--'+name,required=True)
    parser.add_argument('--stage',choices=('cost',),default='cost'); args = parser.parse_args(argv)
    out = Path(args.out_dir).resolve(); protected = [Path(getattr(args,k)).resolve() for k in ('cache_dir','bank','bank_manifest','laplace_path')]
    need(not out.exists() and all(out != p and out not in p.parents and p not in out.parents for p in protected), 'fresh separate output required')
    out.mkdir(parents=True); terminal = Terminal(out); timer = threading.Timer(BUDGET,terminal.expire); timer.daemon = True; timer.start()
    try:
        helper = Path(args.laplace_path).resolve()
        need(os.environ.get('N11_LAPLACE_SHA256') == LAPLACE_SHA and sha(helper) == LAPLACE_SHA, 'frozen laplace env/SHA required')
        spec = importlib.util.spec_from_file_location('_n11_cost_laplace',helper); operator = importlib.util.module_from_spec(spec); spec.loader.exec_module(operator)
        write(out/'run.json',dict(status='running',stage='cost',held_labels_read=False))
        load_started = time.perf_counter(); data,rooms,identity,manifest,seal = load_cache(args,terminal.check)
        load_seconds = time.perf_counter()-load_started; manifest = dict(manifest,scene=identity['scene'])
        input_bytes = sum(v.nbytes for v in data.values()); inputs = dict(cache_seal_sha256=args.cache_seal_sha256,
            cache_summary_sha256=sha(Path(args.cache_dir)/'summary.json'),bank_sha256=BANK_SHA,bank_manifest_sha256=MANIFEST_SHA,
            laplace_sha256=LAPLACE_SHA,script_sha256=sha(__file__),basis_sha256=BASIS_SHA)
        with threadpool_limits(limits=4):
            pools = threadpool_info(); need(bool(pools) and all(p['num_threads'] == 4 for p in pools), 'CPU4 pools required')
            report = perform_cost(data,rooms,args.bank,manifest,operator,out,terminal.check)
        need(sha(args.bank) == BANK_SHA and sha(args.bank_manifest) == MANIFEST_SHA and sha(helper) == LAPLACE_SHA
             and sha(Path(args.cache_dir)/'seal.json') == args.cache_seal_sha256, 'input changed during cost')
        checked_files(Path(args.cache_dir),seal['files'],terminal.check)
        artifacts = {n:sha(out/n) for n in ('split.npz','split_seal.json','coefficients.npz','held_predictions.npz','fit.json')}
        write(out/'prediction_seal.json',dict(status='sealed',stage='cost',files=artifacts,inputs=inputs,science=SCIENCE,
            held_labels_read=False,held_scored=False,full_OOF_allowed=False,automatic_next_stage=False))
        report.update(stage='cost',science=SCIENCE,inputs=inputs,load_seconds=load_seconds,input_array_bytes=input_bytes,
            memory_measurement='array bytes only, not measured process peak',threadpools=pools,
            prediction_seal_sha256=sha(out/'prediction_seal.json'),held_labels_read=False,held_scored=False,
            training_labels_used=True,method_success=False,formal_eligible=False,automatic_next_stage=False,
            OOF_reuse_authorized=False,limitations=['Single structural fold cost, no held labels or efficacy metrics.',
                'ZIP may decompress skipped bytes; only training-side label values are interpreted.',
                'Reuse needs identical science, seeds, inputs and independently checked isolation; not granted here.'])
        terminal.complete(report); print(json.dumps(report,ensure_ascii=False)); return 0
    except Exception as error:
        with terminal.lock: terminal.fail(error); terminal.finished.set()
        print(str(error),file=sys.stderr); return 1
    finally: timer.cancel()


if __name__ == '__main__': raise SystemExit(main())
