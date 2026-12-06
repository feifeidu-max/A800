#!/usr/bin/env python3
"""One label-free, independently launched feature preprocessing parity probe."""
import time
ENTRY = time.monotonic()
import _thread
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import threading
import traceback

sys.dont_write_bytecode = True
import numpy as np

START_PYTHON_RNG = hashlib.sha256(repr(random.getstate()).encode('ascii')).hexdigest()
_start_numpy = np.random.get_state()
START_NUMPY_RNG = hashlib.sha256(_start_numpy[0].encode('ascii') + _start_numpy[1].tobytes() +
                                 repr(_start_numpy[2:]).encode('ascii')).hexdigest()
del _start_numpy

SCENE, SEED, POINTS = 'scene0552_01', 20261106, 91978
INNER, OUTER = 600, 630
FEE_SHA = '79c3043251e9ef13b15965bf8d84fb778885f3eddc0424baa0aa7161a5eba2d2'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
SELECTION_SHA = '9c0de884c63a433cba0a17ccee0bedb8fbdc6e69c1d178153f38f802fd35dcfa'
REFERENCE_SHA = 'f8fa7fb9642b21a702251ee0e99ba51879292ddc73108c82f55af3abd686c3ee'
REGISTRATION_SHA = 'b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945'
CALIBRATION_SHA = 'c7b34aafe9052b95abc27827980380b3a6541284efbc8ecccd3012b233020c44'
RIDGE_SHA = '6ee81b589a8abd71f1f407694c5f8a6b6081777dbbc450ad2cd24df7df3d1336'
BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
HISTORICAL = BASE / 'work2_feature_preprocess_cost_20261108/runs/cost_round2_raw_attempt1/predictions_scene0552_01.npz'
HISTORICAL_SHA = '3ef1aa967125c04684cb15bcae74da584b39127e73ef3b172fce3be60b6b31d6'
HISTORICAL_ROWS = (11485, 21982, 25804, 38166, 54282, 55558, 79136, 89625)
MEMBERS = ('source.npz', 'raw.npz', 'final.npz', 'input_identity.json', 'runtime.json', 'trace.json', 'cost.json')
FIXED = dict(plan='ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23',
    protocol='b2d615cec03eab83eb888563ebb9dfed093119bfbe73f2dc33564e7f88573f16',
    fee_worker=FEE_SHA, fee_reference='5c59abffa34994f8e3be3b2fcaa3320321afb3adf93eb7cc62335e359b790f67',
    full_reference='dc5a446d9a3485c8dba7fa1db3c7402aacd26ddf87b0a01391411a133b481ae9',
    full_worker='4f0ea92fa9cb7fa044d98a933529ed9ccac5e3a089e9c6fb43585c984d15b66f',
    adapter_worker='38761951d0d88af698c7a83178b9a51d4526611f5a7239677b1cd2c052e042ea',
    core='19c9cbe3a2b6140ecbbf2de1d03009cc2dbab8a9218ea7c3ed86f278c7456b39',
    cache_worker='6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c',
    extractor='1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360',
    config='4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2',
    checkpoint='9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65')


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def bind(path, digest):
    path = Path(path)
    need(path.is_file() and not path.is_symlink() and sha(path) == digest, 'SHA mismatch: ' + str(path))


def module_at(path, digest, name):
    bind(path, digest)
    spec = importlib.util.spec_from_file_location(name, str(Path(path).resolve()))
    need(spec is not None and spec.loader is not None, 'module import failed')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bind(path, digest)
    return module


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            need(key not in result, 'duplicate JSON key')
            result[key] = value
        return result
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream, object_pairs_hook=unique,
                         parse_constant=lambda x: (_ for _ in ()).throw(ValueError('invalid JSON number')))


def write_json(path, value, replace=False):
    path = Path(path)
    target = path.with_name(path.name + '.tmp') if replace else path
    with target.open('w' if replace else 'x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    if replace:
        os.replace(target, path)


def write_npz(path, arrays):
    need(all(isinstance(v, np.ndarray) and v.dtype.kind != 'O' for v in arrays.values()), 'unsafe NPZ')
    with Path(path).open('xb') as stream:
        np.savez(stream, **arrays); stream.flush(); os.fsync(stream.fileno())


def overlaps(a, b):
    a, b = Path(a).resolve(), Path(b).resolve()
    return a == b or a in b.parents or b in a.parents


def rng_fingerprint(torch, cuda=True):
    state = np.random.get_state()
    digest = lambda b: hashlib.sha256(b).hexdigest()
    return dict(python=digest(repr(random.getstate()).encode('ascii')),
        numpy=digest(state[0].encode('ascii') + state[1].tobytes() + repr(state[2:]).encode('ascii')),
        torch_cpu=digest(torch.get_rng_state().cpu().numpy().tobytes()),
        torch_cuda=digest(torch.cuda.get_rng_state(0).cpu().numpy().tobytes()) if cuda else None)


def backend_state(torch):
    return dict(python=sys.version, numpy=np.__version__, torch=str(torch.__version__), cuda=torch.version.cuda,
        cudnn_version=torch.backends.cudnn.version(), gpu_index=0, physical_gpu=7,
        gpu_name=torch.cuda.get_device_name(0), cpu_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(), default_dtype=str(torch.get_default_dtype()),
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
        cudnn_enabled=torch.backends.cudnn.enabled, cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        float32_matmul_precision=torch.get_float32_matmul_precision())


class Terminal:
    def __init__(self, out, probe, started):
        self.out, self.probe, self.started = out, probe, started
        self.expired, self.finished = threading.Event(), threading.Event()
        self.runtime, self.secondary = {}, []
        self.cost = dict(inner_budget_seconds=INNER, outer_budget_seconds=OUTER, scenes=[])
        self.forward_attempted = self.forward_completed = self.completed_scenes = 0
        self.source_forward_executed = False
        self.trace = dict(scene=SCENE, seed=SEED, fragments=[], query_labels_read=False)

    def check(self):
        if self.expired.is_set() or time.monotonic() - self.started >= INNER:
            self.expired.set()
            raise TimeoutError('parity inner wall budget exceeded')

    def expire(self):
        if self.finished.is_set(): return
        self.expired.set(); _thread.interrupt_main()
        if not self.finished.wait(10):
            try: write_json(self.out/'timeout.json', dict(status='timeout', cleanup_incomplete=True))
            finally: os._exit(2)


def raw_predict(query, selection, models, core, torch, check, device='cuda:0'):
    feat, p0 = query['feat'], query['prob']; n = len(p0)
    need(feat.dtype == np.float32 and feat.shape == (n, 256) and p0.dtype == np.float32 and p0.shape == (n, 57), 'raw axes')
    valid = np.isfinite(feat).all(axis=1)
    norm = np.zeros(n, dtype=np.float64)
    norm[valid] = np.linalg.norm(feat[valid].astype(np.float64), axis=1)
    valid &= np.isfinite(norm) & (norm > 0)
    idx = np.flatnonzero(valid); scores = np.zeros((n, 57), dtype=np.float64); prob = p0.copy()
    state = dict(variant='linear', coefficients=torch.as_tensor(models['raw_B'], dtype=torch.float64),
                 W=torch.as_tensor(models['W'], dtype=torch.float64))
    delta = None
    if len(idx):
        check()
        values = core.calibration.predict_scores(feat[idx], state, device=device, batch_size=1024)
        need(isinstance(values, np.ndarray) and values.dtype == np.float64 and values.shape == (len(idx), 57)
             and np.isfinite(values).all(), 'raw score schema')
        scores[idx] = values
        chosen = selection['variants']['raw']
        need(chosen['temperature'] == .06221638386260307 and chosen['alpha'] == .4, 'raw hyperparameters')
        mixed = core.calibration.newmix(p0[idx], values, chosen['temperature'], chosen['alpha'])
        need(mixed.dtype == np.float64 and mixed.shape == (len(idx), 57) and np.isfinite(mixed).all(), 'raw mix schema')
        prob[idx] = mixed.astype(np.float32)
        first = np.flatnonzero(valid[:min(16, n)])
        if len(first):
            check()
            cpu = core.calibration.predict_scores(feat[first], state, device='cpu', batch_size=1024)
            delta = float(np.max(np.abs(cpu - scores[first])))
            need(np.isfinite(delta), 'nonfinite CPU/GPU score discrepancy')
    need(np.array_equal(prob[~valid], p0[~valid]) and np.isfinite(scores).all(), 'invalid raw rows')
    return valid, scores, prob, prob.argmax(1).astype(np.uint8), delta


def save_source(out, query):
    write_npz(out/'source.npz', dict(scene=np.asarray(SCENE), point_id=query['point_id'],
                                      feat=query['feat'], prob=query['prob']))


def save_arrays(out, query, valid, scores, prob, pred):
    ids = query['point_id']
    write_npz(out/'raw.npz', dict(valid=valid, scores=scores))
    write_npz(out/'final.npz', dict(scene=np.asarray(SCENE), point_id=ids, prob=prob, pred=pred))


def load_reference(fee, ref, root, plan, selection_seal, check):
    path = ref.safe_path(root, 'prediction_seal.json'); bind(path, REFERENCE_SHA)
    seal = read_json(path)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed' and seal.get('stage') == 'full'
         and seal.get('seed') == SEED and seal.get('inputs') == fee.reference_inputs(selection_seal)
         and seal.get('branches') == list(fee.BRANCHES) and seal.get('selection_seal') == SELECTION_SHA
         and seal.get('query_labels_read') is False and seal.get('evaluation_performed') is False
         and seal.get('formal_eligible') is False and seal.get('no_full_probability_saved') is True, 'reference seal')
    rows = [r for r in seal['scene_predictions'] if r['scene'] == SCENE]
    planned = [r for r in plan['scenes'] if r['scene'] == SCENE]
    need(len(rows) == len(planned) == 1 and rows[0]['points'] == planned[0]['points'] == POINTS, 'reference scene')
    row = rows[0]; paths = dict(prediction='predictions_'+SCENE+'.npz', sample='sample_'+SCENE+'.npz', checks='checks_'+SCENE+'.json')
    need(row['paths'] == paths and set(row['sha256']) == set(paths), 'reference paths')
    members = {'input_identity.json', 'runtime.json', 'cost.json'} | set(paths.values())
    for key, name in paths.items(): need(seal['files'].get(name) == row['sha256'][key], 'reference member binding')
    for name in members: check(); bind(ref.safe_path(root, name), seal['files'][name])
    identity = read_json(ref.safe_path(root, 'input_identity.json'))
    runtime = read_json(ref.safe_path(root, 'runtime.json')); cost = read_json(ref.safe_path(root, 'cost.json'))
    need(identity.get('inputs') == fee.reference_inputs(selection_seal) and identity.get('inference_seed') == SEED
         and identity.get('query_labels_read') is False and identity.get('physical_gpu') == 1
         and runtime.get('physical_gpu') == 1 and cost.get('query_labels_read') is False
         and cost.get('source_model_forward_executed') is True, 'reference metadata')
    bind(path, REFERENCE_SHA)
    return seal, row, members


def compare_reference(fee, ref, root, row, query, prob, pred):
    arrays = {}
    for kind in ('prediction', 'sample'):
        path = ref.safe_path(root, row['paths'][kind]); bind(path, row['sha256'][kind])
        with np.load(path, allow_pickle=False) as data: arrays[kind] = {key: data[key] for key in data.files}
        bind(path, row['sha256'][kind])
    p, s = arrays['prediction'], arrays['sample']; ids = query['point_id']; n = len(ids)
    need(set(p) == {'scene','point_id','pred','branches'} and set(s) == {'scene','point_id','prob','branches'}
         and str(p['scene']) == str(s['scene']) == SCENE and tuple(p['branches']) == tuple(s['branches']) == fee.BRANCHES
         and p['point_id'].dtype == s['point_id'].dtype == np.int64 and np.array_equal(p['point_id'], ids)
         and np.array_equal(s['point_id'], ids[:16]) and p['pred'].dtype == np.uint8 and p['pred'].shape == (6, n)
         and s['prob'].dtype == np.float32 and s['prob'].shape == (6, 16, 57), 'reference arrays')
    path = ref.safe_path(root, row['paths']['checks']); bind(path, row['sha256']['checks'])
    checks = read_json(path); bind(path, row['sha256']['checks'])
    need(checks.get('full_probability_saved') is False and checks.get('source_model_forward_executed') is True
         and checks.get('query_labels_read') is False, 'reference checks')
    hashes = checks['probability_sha256']; result = {}
    for branch, values, predictions in (('source', query['prob'], query['prob'].argmax(1).astype(np.uint8)),
                                        ('original_linear', prob, pred)):
        index = fee.BRANCHES.index(branch); difference = np.flatnonzero(predictions != p['pred'][index])
        result[branch] = dict(reference_prediction_exact=bool(len(difference) == 0),
            reference_prediction_difference_count=int(len(difference)),
            reference_sample_exact=bool(values[:16].tobytes() == s['prob'][index].tobytes()),
            reference_probability_sha_exact=bool(fee.probability_sha(values) == hashes[branch]),
            probability_sha256=fee.probability_sha(values), reference_probability_sha256=hashes[branch])
    return result, p['pred'][fee.BRANCHES.index('original_linear')]


def historical_comparison(ref_pred, pred):
    bind(HISTORICAL, HISTORICAL_SHA)
    with np.load(HISTORICAL, allow_pickle=False) as data:
        need(set(data.files) == {'scene','point_id','pred','arm'} and str(data['scene']) == SCENE
             and str(data['arm']) == 'raw' and data['point_id'].dtype == np.int64
             and np.array_equal(data['point_id'], np.arange(len(pred), dtype=np.int64))
             and data['pred'].dtype == np.uint8 and data['pred'].shape == pred.shape, 'historical prediction')
        old = data['pred'].copy()
    bind(HISTORICAL, HISTORICAL_SHA)
    need(tuple(np.flatnonzero(old != ref_pred)) == HISTORICAL_ROWS, 'historical mismatch identity')
    return dict(sha256=HISTORICAL_SHA, rows=[dict(point_id=int(i), reference=int(ref_pred[i]),
        historical=int(old[i]), probe=int(pred[i]), probe_matches_historical=bool(pred[i] == old[i])) for i in HISTORICAL_ROWS])


def seal_output(out, probe, inputs, parity):
    files = {name: sha(out/name) for name in MEMBERS}
    seal = dict(schema_version=1, status='sealed', stage='parity', probe=probe, seed=SEED, scene=SCENE,
                inputs=inputs, files=files, query_labels_read=False, parity_passed=bool(parity))
    write_json(out/'probe_seal.json', seal)
    for name, digest in files.items(): bind(out/name, digest)
    need(read_json(out/'probe_seal.json') == seal, 'probe seal verification')
    return sha(out/'probe_seal.json')


def execute(args, terminal):
    out, check = terminal.out, terminal.check
    paths = {key: Path(getattr(args, key)) for key in FIXED}; paths['worker'] = Path(__file__).resolve()
    hashes = dict(FIXED, worker=args.worker_sha256)
    for key, path in paths.items():
        need(path.is_absolute() and not overlaps(out, path), 'input path / overlap')
        check(); bind(path, hashes[key])
    for path in (args.selection_dir, args.reference_prediction_dir, HISTORICAL):
        need(Path(path).is_absolute() and not overlaps(out, path), 'input directory / overlap')
    fee = module_at(paths['fee_worker'], FEE_SHA, '_parity_fee')
    fee_v2 = module_at(paths['fee_reference'], FIXED['fee_reference'], '_parity_fee_v2')
    full = module_at(paths['full_reference'], FIXED['full_reference'], '_parity_full')
    newfull = module_at(paths['full_worker'], FIXED['full_worker'], '_parity_newfull')
    ref = module_at(paths['cache_worker'], FIXED['cache_worker'], '_parity_cache')
    adapter = module_at(paths['adapter_worker'], FIXED['adapter_worker'], '_parity_adapter')
    plan = read_json(paths['plan']); rows = full.validate_plan(plan)
    selected = [r for r in rows if r['scene'] == SCENE]
    need(len(selected) == 1 and selected[0]['points'] == POINTS and not overlaps(out, plan['data_root']), 'plan scene')
    need(os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID' and os.environ.get('CUDA_VISIBLE_DEVICES') == '7', 'GPU7 environment')
    import torch
    terminal.torch = torch
    trace = terminal.trace
    trace['process_start_rng'] = dict(python=START_PYTHON_RNG, numpy=START_NUMPY_RNG,
                                      torch_cpu=None, torch_cuda=None)
    trace['torch_import_rng'] = rng_fingerprint(torch)
    baseline = backend_state(torch)
    with full.preserve_runtime(torch, terminal):
        with ref.runtime_scope(torch, terminal, device='cuda:0'):
            scope = backend_state(torch)
            core = module_at(paths['core'], FIXED['core'], '_parity_core')
            bind(core.calibration.__file__, CALIBRATION_SHA); bind(core.calibration._core.__file__, RIDGE_SHA)
            need(not overlaps(out, core.calibration.__file__) and not overlaps(out, core.calibration._core.__file__), 'dependency overlap')
            io = module_at(paths['extractor'], FIXED['extractor'], '_parity_io')
            selection, models, selection_seal = newfull.load_selection(args.selection_dir, adapter, ref, check)
            inputs = dict(hashes, selection_seal=SELECTION_SHA, selection_files=selection_seal['files'],
                          selection_inputs=selection_seal['inputs'], reference_prediction=REFERENCE_SHA)
            seal, record, members = load_reference(fee, ref, args.reference_prediction_dir, plan, selection_seal, check)
            bind(HISTORICAL, HISTORICAL_SHA)
            write_json(out/'input_identity.json', dict(inputs=inputs, inference_seed=SEED, physical_gpu=7,
                source_model_state_sha256=MODEL_SHA, historical_prediction_sha256=HISTORICAL_SHA,
                support_point_labels_read=False, support_registration_metadata_read=True, query_labels_read=False))
            extractor = io.FrozenExtractor(str(paths['config']), str(paths['checkpoint']), device='cuda:0', seed=SEED)
            need(extractor.support_manifest['sha256'] == REGISTRATION_SHA, 'registration identity')
            extractor._ensure_model()
            need(len(extractor.model.state_dict()) == 494 and not extractor.model.training
                 and all(not p.requires_grad for p in extractor.model.parameters()) and extractor.sha256_model() == MODEL_SHA,
                 'frozen model state')
            trace['model_built_rng'] = rng_fingerprint(torch)
            trace['dataset_before_rng'] = rng_fingerprint(torch)
            fee_v2.initialize_dataset(extractor, io, torch, terminal)
            trace['dataset_after_rng'] = rng_fingerprint(torch)
            need(trace['dataset_before_rng'] == trace['dataset_after_rng'], 'dataset changed outer RNG')
            row = selected[0]; trace['geometry_before'] = full.verify_geometry(row, ref, check)
            trace['model_before'] = extractor.sha256_model(); need(trace['model_before'] == MODEL_SHA, 'model before')
            trace['extraction_before_rng'] = rng_fingerprint(torch)
            def pre(_module, _args):
                check(); terminal.forward_attempted += 1; terminal.source_forward_executed = True
                trace['fragments'].append(dict(index=terminal.forward_attempted, rng_before=rng_fingerprint(torch)))
            def post(_module, _args, _output):
                terminal.forward_completed += 1
                trace['fragments'][-1]['rng_after'] = rng_fingerprint(torch)
            pre_hook = extractor.model.register_forward_pre_hook(pre); post_hook = extractor.model.register_forward_hook(post)
            try:
                with torch.no_grad(): extracted = extractor.extract_scene(SCENE, split='val')
            finally:
                active_error = sys.exc_info()[0] is not None
                pre_hook.remove(); post_hook.remove()
                for key, action in (('extraction_after_rng', lambda: rng_fingerprint(torch)),
                                    ('model_after', extractor.sha256_model),
                                    ('geometry_after', lambda: full.verify_geometry(row, ref, check))):
                    try:
                        trace[key] = action()
                    except BaseException as problem:
                        terminal.secondary.append(key + ': ' + repr(problem))
                if terminal.secondary and not active_error:
                    raise RuntimeError('post-extraction verification failed')
            need(trace['model_after'] == trace['model_before'] == MODEL_SHA and trace['geometry_before'] == trace['geometry_after'], 'source or geometry changed')
            query = full.validate_extraction(extracted, SCENE, SEED, io)
            need(len(query['point_id']) == POINTS and terminal.forward_completed == terminal.forward_attempted
                 == extracted['timings']['fragments'] > 0, 'fragment counts')
            ref.probability_gate(query['prob'], POINTS)
            save_source(out, query)
            valid, scores, prob, pred, delta = raw_predict(query, selection, models, core, torch, check)
            ref.probability_gate(prob, POINTS)
            need(np.isfinite(prob).all() and np.array_equal(pred, prob.argmax(1)), 'final probability')
            save_arrays(out, query, valid, scores, prob, pred)
            comparison, ref_pred = compare_reference(fee, ref, args.reference_prediction_dir, record, query, prob, pred)
            trace['reference'] = comparison
            trace['historical_eight'] = historical_comparison(ref_pred, pred)
            trace['extractor_checks'] = extracted['checks']; trace['extractor_timings'] = extracted['timings']
            trace['cpu_gpu_first16_score_max_abs'] = delta
            trace['cpu_gpu_first16_score_passed'] = None if delta is None else bool(delta <= 1e-8)
            trace['invalid_feature_count'] = int((~valid).sum())
            reference_ok = all(value[k] for value in comparison.values() for k in
                               ('reference_prediction_exact', 'reference_sample_exact', 'reference_probability_sha_exact'))
            parity = bool(reference_ok and (delta is None or delta <= 1e-8))
            terminal.completed_scenes = 1
            bind(core.calibration.__file__, CALIBRATION_SHA); bind(core.calibration._core.__file__, RIDGE_SHA)
    need(not terminal.secondary and terminal.source_forward_executed, 'runtime restoration / source forward')
    for key, path in paths.items(): check(); bind(path, hashes[key])
    bind(core.calibration.__file__, CALIBRATION_SHA); bind(core.calibration._core.__file__, RIDGE_SHA)
    fee.rebind_selection(args.selection_dir, selection_seal, ref, check)
    bind(ref.safe_path(args.reference_prediction_dir, 'prediction_seal.json'), REFERENCE_SHA)
    for name in members: check(); bind(ref.safe_path(args.reference_prediction_dir, name), seal['files'][name])
    bind(HISTORICAL, HISTORICAL_SHA)
    terminal.runtime.update(baseline=baseline, scope=scope, physical_gpu=7, inference_seed=SEED,
                            source_model_forward_executed=True, query_labels_read=False)
    terminal.cost.update(fit_count=0, closed_form_solve_count=0, temperature_fit_count=0, source_model_update_count=0,
        source_model_forward_executed=True, source_forward_attempted=terminal.forward_attempted,
        source_forward_fragment_calls=terminal.forward_completed, query_labels_read=False,
        elapsed_before_seal_seconds=time.monotonic()-terminal.started, diagnostic_not_formal_cost=True)
    write_json(out/'runtime.json', terminal.runtime); write_json(out/'trace.json', trace); write_json(out/'cost.json', terminal.cost)
    check(); digest = seal_output(out, args.probe, inputs, parity); check()
    return dict(probe_seal_sha256=digest, parity_passed=parity, scene_count=1)


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--probe', required=True, type=int, choices=(1, 2))
    for key in ('plan','protocol','worker-sha256','fee-worker','fee-reference','full-reference','full-worker',
                'adapter-worker','core','cache-worker','extractor','config','checkpoint','selection-dir',
                'reference-prediction-dir','out-dir'):
        ap.add_argument('--'+key, required=True)
    return ap


def main(argv=None):
    args = parser().parse_args(argv); out = Path(args.out_dir)
    need(out.is_absolute() and not out.exists(), 'fresh absolute output required')
    for key in FIXED: need(not overlaps(out, getattr(args, key)), 'output overlaps input')
    for path in (args.selection_dir, args.reference_prediction_dir, HISTORICAL, __file__):
        need(not overlaps(out, path), 'output overlaps input')
    out.mkdir(parents=True, exist_ok=False)
    terminal = Terminal(out, args.probe, ENTRY if argv is None else time.monotonic())
    timer = threading.Timer(max(.001, INNER-(time.monotonic()-terminal.started)), terminal.expire)
    timer.daemon = True; timer.start(); result = {}; error = None
    try:
        terminal.check(); result = execute(args, terminal); terminal.check()
    except BaseException as problem:
        error = TimeoutError('parity inner wall budget exceeded') if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set() else problem
        try:
            terminal.cost.update(partial=True, elapsed_seconds=time.monotonic()-terminal.started,
                query_labels_read=False, source_forward_attempted=terminal.forward_attempted,
                source_forward_fragment_calls=terminal.forward_completed)
            write_json(out/'failure_cost.json', terminal.cost)
            if not (out/'trace.json').exists(): write_json(out/'trace.json', terminal.trace)
        except BaseException as secondary: terminal.secondary.append('failure evidence: '+repr(secondary))
    finally:
        timer.cancel()
    ok = error is None and not terminal.secondary
    summary = dict(result, status='completed' if ok else 'timeout' if isinstance(error, TimeoutError) else 'failed',
        completed=ok, engineering_passed=ok, parity_passed=result.get('parity_passed', False),
        stage='parity', probe=args.probe, seed=SEED, scene=SCENE, scene_count=terminal.completed_scenes,
        fit_count=0, closed_form_solve_count=0, temperature_fit_count=0, source_model_update_count=0,
        source_model_forward_executed=terminal.source_forward_executed, source_forward_attempted=terminal.forward_attempted,
        source_forward_fragment_calls=terminal.forward_completed, query_labels_read=False, automatic_next_stage=False,
        elapsed_seconds=time.monotonic()-terminal.started, secondary_errors=terminal.secondary)
    if error is not None:
        summary['primary_error'] = dict(type=type(error).__name__, message=str(error),
            traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
    try:
        for name in ('summary.json','run.json','progress.json'): write_json(out/name, summary, replace=True)
    finally: terminal.finished.set()
    return 0 if ok else 2 if terminal.expired.is_set() or isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
