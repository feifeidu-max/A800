#!/usr/bin/env python3
"""N9 fixed CPU support probe. Predictions are sealed before query-label scoring."""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_key] = '4'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re
import sys
import threading
import time
import zipfile
sys.dont_write_bytecode = True
import numpy as np

BANK_SHA = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
SOURCE_SHA = '3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920'
ROWS, SCANS, ROOMS, CLASSES, BUDGET = 7135, 237, 191, 57, 300
BRANCHES = ('source', 'descriptor_all', 'descriptor_qualified', 'rigid_main')

def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    try:
        with tmp.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def sealed(directory, name, digest, expected):
    root = Path(directory)
    require(re.fullmatch('[0-9a-f]{64}', digest or '') is not None, 'explicit seal SHA256 required')
    require(sha(root / name) == digest, 'seal SHA mismatch: ' + name)
    seal = read(root / name)
    require(seal['status'] == 'sealed' and seal['labels_read'] is False
            and set(seal['files']) == set(expected), 'seal status/file inventory mismatch')
    for relative, value in seal['files'].items():
        p = PurePosixPath(relative)
        require(not p.is_absolute() and '\\' not in relative and ':' not in relative
                and all(v not in ('', '.', '..') for v in relative.split('/')), 'unsafe sealed path')
        path = root / relative
        require(not root.is_symlink() and not path.is_symlink() and root.resolve() in path.resolve().parents,
                'sealed path escapes directory')
        require(re.fullmatch('[0-9a-f]{64}', value or '') and sha(path) == value, 'sealed file changed')
    return seal


def labels_at(bank, mask):
    """Interpret only selected authorized rows of the NPZ label member; no full y array."""
    selected = np.flatnonzero(mask)
    with zipfile.ZipFile(bank) as archive, archive.open('label.npy') as stream:
        version = np.lib.format.read_magic(stream)
        require(version in ((1, 0), (2, 0)), 'unsupported label NPY version')
        header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = header(stream)
        require(shape == mask.shape and not fortran and dtype.kind in 'iu', 'bank label schema')
        start = stream.tell()
        result = np.empty(len(selected), dtype=np.int64)
        boundaries = np.r_[0, np.flatnonzero(np.diff(selected) != 1) + 1, len(selected)]
        for a, b in zip(boundaries[:-1], boundaries[1:]):
            if a == b:
                continue
            stream.seek(start + int(selected[a]) * dtype.itemsize)
            raw = stream.read(int(b - a) * dtype.itemsize)
            require(len(raw) == (b - a) * dtype.itemsize, 'truncated labels')
            result[a:b] = np.frombuffer(raw, dtype=dtype)
    require(np.all((result >= 0) & (result < CLASSES)), 'unauthorized support label range')
    return result


def rooms_of(scene):
    require(scene.dtype.kind == 'U' and all(re.fullmatch(r'scene\d{4}_\d{2}', str(s)) for s in scene), 'scene IDs')
    return np.asarray([str(s)[:9] for s in scene])


def room_scores(train_labels, train_rooms, candidate_local, sim, eligible, passed):
    require(np.all(candidate_local >= 0) and np.all(candidate_local < len(train_labels)), 'candidate outside training mask')
    denominator = np.asarray([len(np.unique(train_rooms[train_labels == c])) for c in range(CLASSES)])
    require(np.all(denominator > 0), 'missing class after whole-room exclusion')
    scores = np.zeros((3, len(candidate_local), CLASSES), dtype=np.float64)
    d = np.clip((1 + sim) / 2, 0, 1)
    for query, candidates in enumerate(candidate_local):
        for branch, allowed in enumerate((np.ones(8, bool), eligible[query], eligible[query] & passed[query])):
            maxima = {}
            for j, row in enumerate(candidates):
                key = (int(train_labels[row]), str(train_rooms[row]))
                maxima[key] = max(maxima.get(key, 0.0), float(d[query, j]) if allowed[j] else 0.0)
            for (c, _), value in maxima.items():
                scores[branch, query, c] += value / denominator[c]
    require(np.all((scores >= 0) & (scores <= 1 + 1e-12)), 'evidence outside [0,1]')
    return scores


def fuse(p0, scores):
    result = np.broadcast_to(p0, (4,) + p0.shape).copy()
    for branch, evidence in enumerate(scores, 1):
        active = np.any(evidence != 0, axis=1)
        weighted = p0[active].astype(np.float64) * (1 + evidence[active])
        result[branch, active] = weighted / weighted.sum(axis=1, keepdims=True)
    return result


def evaluate(labels, rooms, pred, passed):
    results = []
    for branch in range(4):
        class_acc = [np.mean([np.mean(pred[branch, (labels == c) & (rooms == r)] == c)
                    for r in np.unique(rooms[labels == c])]) for c in range(CLASSES)]
        b, n = float(np.mean(class_acc[:12]) * 100), float(np.mean(class_acc[12:]) * 100)
        results.append(dict(B_A=b, N_A=n, H_A=2*b*n/(b+n) if b+n else 0., class_accuracy=class_acc))
    best = min((1, 2), key=lambda i: (-results[i]['H_A'], i))
    comparisons = {}
    for ref in (0, best):
        correct = (pred[3] == labels) & (pred[ref] != labels)
        damage = (pred[3] != labels) & (pred[ref] == labels)
        comparisons[BRANCHES[ref]] = dict(corrected=int(correct.sum()), damaged=int(damage.sum()),
            net_corrected=int(correct.sum()-damage.sum()))
    m, s = results[3], results[0]
    gates = dict(novel_gain=m['N_A']-s['N_A'] >= .5, harmonic_gain=m['H_A']-s['H_A'] >= .5,
        base_safe=m['B_A']-s['B_A'] >= -.3, versus_best_descriptor=m['H_A']-results[best]['H_A'] >= .3,
        net_source=comparisons['source']['net_corrected'] > 0,
        net_control=comparisons[BRANCHES[best]]['net_corrected'] > 0,
        cross_room_pass=bool(passed.any()), differs_from_best=bool(np.any(pred[3] != pred[best])))
    return dict(results={name: results[i] for i, name in enumerate(BRANCHES)}, best_control=BRANCHES[best],
        comparisons=comparisons, performance_gates=gates, performance_gates_passed=all(gates.values()),
        decision='continue_conditional' if all(gates.values()) else 'stop')


def load_inputs(args):
    require(sha(args.bank) == BANK_SHA and sha(args.bank_manifest) == MANIFEST_SHA, 'fixed bank identity mismatch')
    manifest = read(args.bank_manifest)
    cs = sealed(args.candidate_dir, 'candidate_seal.json', args.candidate_seal_sha256, ('candidates.npz',))
    expected = {'patches.npz', 'input_identity.json'} | {'scenes/%s/%s' % (s, f)
        for s in manifest['memory_scenes'] for f in ('context_rows.npz','commit.json')}
    xs = sealed(args.context_dir, 'context_seal.json', args.context_seal_sha256, expected)
    cm = read(Path(args.context_dir)/'manifest.json')
    require(cm['status']=='completed' and cm['completed'] is True and cm['completed_scenes']==SCANS
            and cm['rows']==ROWS and cm['labels_read'] is False, 'context incomplete')
    xi = read(Path(args.context_dir)/'input_identity.json')
    require(xi['bank_sha256']==BANK_SHA and xi['bank_manifest_sha256']==MANIFEST_SHA and xi['radius_m']==.3
            and xi['context_max']==32 and xi['labels_read'] is False, 'context input contract')
    require(cs['source_sha256']=={'candidate_probe.py':'3ca5aee2f854d070f9cc9118b474519da4c9a2db0d7636402b01ea1d4a64608b',
            'test_candidate_probe.py':'c7ebc51227213defea234d1a6e175ba926300e0479b6611f2619c55df9ff3a83'}
            and xi['script_sha256']=='d77ca6ed3890a8964579d806c78391524aac8ef8e116d134fda93244a4090268','producer code binding')
    require(cs['k'] == 8 and set(cs['input_sha256'].values()) == {BANK_SHA, MANIFEST_SHA, SOURCE_SHA}, 'candidate inputs')
    def npz(path):
        with np.load(path, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}
    cand, context = npz(Path(args.candidate_dir)/'candidates.npz'), npz(Path(args.context_dir)/'patches.npz')
    with np.load(args.bank, allow_pickle=False) as bank:
        identity = {key: bank[key] for key in ('scene', 'point_id', 'coord')}
    require(set(cand) == {'query_row','candidate_row','sim','source_p0','source_feat','scene','point_id','coord'}, 'candidate schema')
    for key in identity:
        require(cand[key].dtype == identity[key].dtype and cand[key].shape == identity[key].shape
                and cand[key].tobytes() == identity[key].tobytes(), 'candidate/bank identity: '+key)
    rooms = rooms_of(cand['scene'])
    require(len(rooms) == ROWS and len(np.unique(rooms)) == ROOMS and len(np.unique(cand['scene'])) == SCANS,
            'support inventory mismatch')
    require(np.array_equal(cand['query_row'], np.arange(ROWS)) and cand['query_row'].dtype == np.int64, 'query row order')
    ids, p0 = cand['candidate_row'], cand['source_p0']
    require(ids.dtype == np.int64 and ids.shape == (ROWS,8) and np.all((ids>=0)&(ids<ROWS))
            and np.all(np.diff(np.sort(ids,axis=1),axis=1)>0) and np.all(rooms[ids] != rooms[:,None]), 'candidate roomLOO')
    require(p0.dtype == np.float32 and p0.shape == (ROWS,CLASSES) and np.isfinite(p0).all()
            and np.all((p0>=0)&(p0<=1)) and np.allclose(p0.sum(1),1,atol=1e-5,rtol=0), 'source probability')
    require(cand['sim'].dtype == np.float64 and cand['sim'].shape == ids.shape and np.isfinite(cand['sim']).all()
            and np.all(np.abs(cand['sim'])<=1+1e-12), 'candidate cosine')
    require(manifest['control_memory_sha256'] == BANK_SHA and manifest['control_nodes'] == ROWS
            and manifest['num_classes'] == CLASSES and manifest['num_base'] == 12, 'manifest contract')
    context_contract(context,cand)
    return cand, context, rooms, manifest, cs, xs


def context_contract(context, cand):
    n = len(cand['scene']); p = context['valid_count']
    require(set(context)=={'bank_row','scene','center_point_id','coord','normal','point_id','valid_count',
                          'status','candidate_count','eligible'}, 'context NPZ schema')
    require(context['bank_row'].dtype==np.int64 and np.array_equal(context['bank_row'],np.arange(n))
            and np.array_equal(context['scene'],cand['scene'])
            and np.array_equal(context['center_point_id'],cand['point_id']), 'context bank identity')
    require(context['coord'].dtype==np.float32 and context['coord'].shape==(n,33,3)
            and context['normal'].dtype==np.float64 and context['normal'].shape==(n,33,3)
            and np.isfinite(context['coord']).all() and np.isfinite(context['normal']).all(), 'context tensors')
    require(context['coord'][:,0].tobytes()==cand['coord'].tobytes(), 'context center coord bytes')
    require(p.dtype==np.int32 and p.shape==(n,) and np.all((p>=1)&(p<=33))
            and context['point_id'].dtype==np.int64 and context['point_id'].shape==(n,33)
            and np.array_equal(context['point_id'][:,0],cand['point_id']), 'context count/point identity')
    status = context['status']
    require(status.dtype==np.int8 and status.shape==(n,) and np.all((status>=0)&(status<=3))
            and context['eligible'].dtype==bool and np.array_equal(context['eligible'],status==0)
            and np.all(p[status==0]>=6), 'context status/eligible mismatch')
    for i, size in enumerate(p):
        ids, xyz = context['point_id'][i,:size], context['coord'][i,:size].astype(np.float64)
        require(np.all(ids>=0) and len(np.unique(ids))==size and np.all(context['point_id'][i,size:]==-1)
                and len(np.unique(xyz,axis=0))==size and np.all(np.sum((xyz-xyz[0])**2,axis=1)<=.09+1e-12), 'context padding/radius')
        require(status[i]!=0 or np.all(np.any(context['normal'][i,:size]!=0,axis=1)), 'ok context zero normal')


def infer(args, cand, context, rooms, manifest, rigid, check, progress):
    n = len(rooms)
    eligible, passed = np.zeros((2,n,8), dtype=bool)
    residual = np.full((n,8), np.nan, dtype=np.float64)
    reasons, probabilities, descriptors = Counter(), np.empty((4,n,CLASSES), dtype=np.float32), {}
    for i in np.flatnonzero((context['status']==0)&context['eligible']&(context['valid_count']>=6)):
        check(); size=int(context['valid_count'][i])
        descriptors[int(i)] = rigid.describe_patch(context['coord'][i,:size],context['normal'][i,:size])
    for count, room in enumerate(np.unique(rooms)):
        check()
        trainmask = rooms != room  # Must precede any candidate-label access.
        train_rows, query = np.flatnonzero(trainmask), np.flatnonzero(~trainmask)
        train_y = labels_at(args.bank, trainmask)
        for scene in np.unique(cand['scene'][trainmask]):
            require(set(train_y[cand['scene'][trainmask] == scene]).issubset(set(manifest['allowed_labels_by_scene'][str(scene)])), 'support authorization')
        local = np.full(n,-1,np.int64); local[train_rows] = np.arange(len(train_rows))
        for q in query:
            check()
            for j, s in enumerate(cand['candidate_row'][q]):
                if q not in descriptors or int(s) not in descriptors:
                    reasons['invalid_context'] += 1
                    continue
                qp, sp = int(context['valid_count'][q]), int(context['valid_count'][s])
                result = rigid.validate_pair(context['coord'][q,:qp], context['normal'][q,:qp],
                                             context['coord'][s,:sp], context['normal'][s,:sp],
                                             qdescriptor=descriptors[q],sdescriptor=descriptors[int(s)])
                require(type(result['eligible']) is bool and type(result['main_pass']) is bool
                        and (not result['main_pass'] or result['eligible']), 'rigid flags invalid')
                eligible[q,j], passed[q,j] = result['eligible'], result['main_pass']
                values = np.asarray(result['residuals'],dtype=np.float64)
                require(not result['eligible'] or (values.shape==(3,) and np.isfinite(values).all()), 'rigid residual schema')
                require(result['control_pass'] is result['eligible'] and (not result['eligible'] or
                        result['main_pass']==bool(np.all(values<=.04))), 'rigid shared eligibility/threshold')
                if values.shape == (3,) and np.isfinite(values).all():
                    residual[q,j] = values.max()
                reasons[result['reason']] += 1
            if q % 128 == 0:
                progress('pairs', int(q), n)
        evidence = room_scores(train_y, rooms[trainmask], local[cand['candidate_row'][query]],
                               cand['sim'][query], eligible[query], passed[query])
        probabilities[:,query] = fuse(cand['source_p0'][query], evidence)
        progress('room_completed',count+1,len(np.unique(rooms)))
    return probabilities, dict(eligible=eligible, main_pass=passed, validation_max_residual=residual), dict(reasons)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bank','bank-manifest','candidate-dir','context-dir','rigid-path','out-dir',
                 'candidate-seal-sha256','context-seal-sha256'):
        parser.add_argument('--'+name,required=True)
    args = parser.parse_args(argv)
    out, started, lock, finished = Path(args.out_dir), time.monotonic(), threading.RLock(), threading.Event()
    require(not out.exists(), 'fresh output directory required')
    out.mkdir(parents=True)
    def check():
        if time.monotonic()-started >= BUDGET:
            raise TimeoutError('fixed CPU300 budget exceeded')
    def progress(phase,index,total):
        with lock:
            check()
            write(out/'progress.json',dict(status='running',phase=phase,index=index,total=total))
    def failure(error):
        errors=[]
        for name in ('run.json','progress.json','summary.json'):
            try:
                write(out/name,dict(status='timeout' if isinstance(error,TimeoutError) else 'failed', completed=False,
                    decision='incomplete',method_success=False,formal_eligible=False,unlock_locked_validation=False,error=str(error)))
            except Exception as problem: errors.append(name+': '+str(problem))
        if errors: print('terminal publication: '+'; '.join(errors),file=sys.stderr)
    def expired():
        with lock:
            if not finished.is_set():
                try: failure(TimeoutError('fixed CPU300 budget exceeded'))
                finally: os._exit(2)
    timer = threading.Timer(BUDGET,expired); timer.daemon=True; timer.start()
    try:
        cand, context, rooms, manifest, cs, xs = load_inputs(args)
        helper_sha = os.environ.get('N9_RIGID_SHA256','')
        require(helper_sha=='5fedc44b75ba4941f410f61810f6049f426f87e859c8d6a18148897dcd3d0ea3'
                and sha(args.rigid_path)==helper_sha, 'fixed rigid helper SHA required')
        spec = importlib.util.spec_from_file_location('_n9_fixed_rigid',args.rigid_path)
        rigid = importlib.util.module_from_spec(spec); spec.loader.exec_module(rigid)
        progress('infer',0,ROWS)
        prob, flags, reasons = infer(args,cand,context,rooms,manifest,rigid,check,progress)
        check()
        pred = prob.argmax(2).astype(np.int64)
        np.savez(out/'predictions.npz',branch=np.asarray(BRANCHES),prob=prob,pred=pred,query_row=cand['query_row'],
                 scene=cand['scene'],point_id=cand['point_id'],coord=cand['coord'])
        np.savez(out/'pair_receipts.npz',candidate_row=cand['candidate_row'],**flags)
        finite = flags['validation_max_residual'][np.isfinite(flags['validation_max_residual'])]
        write(out/'pair_summary.json',dict(reason_counts=reasons,eligible_pairs=int(flags['eligible'].sum()),
            passed_pairs=int(flags['main_pass'].sum()),residual_mean=float(finite.mean()) if finite.size else None,
            residual_nan_means='No finite three-point verification residual was produced.'))
        files = {name:sha(out/name) for name in ('predictions.npz','pair_receipts.npz','pair_summary.json')}
        seal = dict(status='sealed',files=files,predictions_before_query_label_evaluation=True,
            candidate_seal_sha256=args.candidate_seal_sha256,context_seal_sha256=args.context_seal_sha256,
            rigid_sha256=helper_sha,bank_sha256=BANK_SHA,manifest_sha256=MANIFEST_SHA,source_sha256=sha(__file__))
        write(out/'prediction_seal.json',seal)
        require(all(sha(out/name)==value for name,value in files.items()),'prediction seal changed')
        check()
        for directory,name,digest,receipt in ((args.candidate_dir,'candidate_seal.json',args.candidate_seal_sha256,cs),
                (args.context_dir,'context_seal.json',args.context_seal_sha256,xs)):
            sealed(directory,name,digest,receipt['files'])
        require(sha(args.bank)==BANK_SHA and sha(args.bank_manifest)==MANIFEST_SHA and sha(args.rigid_path)==helper_sha,'inputs changed')
        labels = labels_at(args.bank,np.ones(ROWS,bool))  # First query-label evaluation access.
        result = evaluate(labels,rooms,pred,flags['main_pass'])
        np.savez(out/'evaluation.npz',label=labels,pred=pred,room=rooms)
        result.update(status='completed',completed=True,prediction_seal_sha256=sha(out/'prediction_seal.json'),
            method_success=False,formal_eligible=False,unlock_locked_validation=False,cpu_threads=4,gpu_used=False,
            training_labels_used=True,query_labels_used_for_inference=False,query_labels_scored_after_seal=True,
            limitations=['Exposed support diagnostic, not scene IoU/HM; source encoder has seen support.',
                         'NPZ streaming interprets only training-side label values per whole-room fold.',
                         'Verification geometry participates in descriptors and eligibility; not independent heldout data.'])
        with lock:
            check()
            result['elapsed_seconds']=time.monotonic()-started
            for name in ('summary.json','run.json','progress.json'): write(out/name,result)
            check(); finished.set()
        return 0
    except Exception as error:
        with lock: failure(error); finished.set()
        raise
    finally:
        timer.cancel()


if __name__ == '__main__':
    sys.exit(main())
