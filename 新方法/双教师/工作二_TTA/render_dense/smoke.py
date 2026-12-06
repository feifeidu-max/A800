#!/usr/bin/env python3
"""N20-A fixed-render dense visual features. No labels, p0, training or evaluation."""
import time
_ENTRY = time.monotonic()
import argparse
import contextlib
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import threading
import traceback
from types import ModuleType
import numpy as np

sys.dont_write_bytecode = True
INNER, POINTS, VISIBLE, VALID_PIXELS, TOKENS, EMBED = 180, 237895, 32845, 173507, 1610, 384
COMMIT = '7764ea0f912e53c92e82eb78a2a1631e92725fc8'
FIXED = dict(render_png='e7bba9f18ef8cc5a7881f25c6c4227998da124c5087dfabc2c0f7ba7139925c7',
    render_arrays='4acac1df5e85b0ae63e4a35d60242ebb208caaeb37ff91a72a3c96b1e7857383',
    camera='f89b726ff32e0f28e8d1317914d8b9fc9a2d3bfa6ae31c5c51ba7baa0b8ea015')
CONSTRUCTOR = dict(img_size=518, patch_size=14, in_chans=3, init_values=1.0, ffn_layer='mlp', block_chunks=0,
    num_register_tokens=4, interpolate_antialias=True, interpolate_offset=0.0, channel_adaptive=False,
    qkv_bias=True, proj_bias=True, ffn_bias=True, drop_path_rate=0.0, drop_path_uniform=False)
EXCLUDED = {'summary.json', 'run.json', 'progress.json', 'snapshot_seal.json'}
LIMITATIONS = [
    'The input is the original fixed N6 scene0392_00 / 00000 point-color rendering, not a new RGB-D observation.',
    'Only 32845 of 237895 original points are visible; hidden points have no exported feature.',
    'Point ownership preserves render identity, not exact surface or semantic correspondence.',
    'Points can share patch representations; holes, adjacent patches and full-image context affect DINO features.',
    'Public LVD-142M pretraining exposure cannot be guaranteed disjoint from the target data.',
    'The external checkpoint digest is computed_only, not a publisher-provided checksum.',
    'Engineering completion proves acquisition and mapping only; no support/validation labels, p0 or semantic evaluation are used.',
    'No 237-scene legal support readout, formal evaluation or research success is authorized by this worker.',
]


def need(ok, message):
    if not bool(ok):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def array(value):
    return value.detach().cpu().contiguous().numpy() if hasattr(value, 'detach') else np.asarray(value)


def pack_tree(value):
    arrays = {}
    def visit(item):
        if isinstance(item, dict):
            need(all(isinstance(k, str) for k in item), 'string state keys required')
            return {'dict': {k: visit(item[k]) for k in sorted(item)}}
        if isinstance(item, (tuple, list)):
            return {'tuple' if isinstance(item, tuple) else 'list': [visit(v) for v in item]}
        if item is None:
            return {'none': True}
        v = array(item)
        need(v.dtype.kind in 'biufcUS' and (v.dtype.kind not in 'fc' or np.isfinite(v).all()), 'nonfinite/object artifact')
        key = 'array_%05d' % len(arrays); arrays[key] = v
        return {'array': key, 'scalar': not isinstance(item, (np.ndarray, np.generic)) and not hasattr(item, 'detach')}
    structure = visit(value)
    arrays['_structure_json'] = np.asarray(json.dumps(structure, sort_keys=True, allow_nan=False))
    return arrays


def fingerprint(value):
    digest = hashlib.sha256()
    for key, v in sorted(pack_tree(value).items()):
        digest.update(key.encode()); digest.update(v.dtype.str.encode()); digest.update(str(v.shape).encode()); digest.update(v.tobytes())
    return digest.hexdigest()


def write_file(path, value, arrays=False, replace=False):
    path = Path(path); target = path.with_name(path.name + '.tmp') if replace else path
    if arrays:
        need(all(isinstance(v, np.ndarray) and v.dtype.kind != 'O' for v in value.values()), 'ordinary NPZ arrays only; no pickle')
    with target.open('xb' if arrays else 'x', **({} if arrays else {'encoding': 'utf-8'})) as stream:
        if arrays:
            np.savez(stream, **value)
        else:
            json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
        stream.flush(); os.fsync(stream.fileno())
    if replace:
        os.replace(target, path)


class Terminal:
    def __init__(self, out, budget=INNER, started=None):
        self.out, self.budget = Path(out), budget
        self.started = time.monotonic() if started is None else started
        self.lock, self.expired = threading.RLock(), threading.Event()
        self.finished, self.secondary, self.cost = False, [], {}

    def check(self):
        need(not self.finished, 'terminal already finished')
        if self.expired.is_set() or time.monotonic() - self.started >= self.budget:
            raise TimeoutError('N20-A inner180 budget exhausted')

    def put(self, name, value, arrays=False, cleanup=False):
        with self.lock:
            need(Path(name).name == name and name not in EXCLUDED, 'immutable artifact name')
            if not cleanup:
                self.check()
            write_file(self.out / name, value, arrays)

    def progress(self, phase, index):
        with self.lock:
            self.check(); write_file(self.out / 'progress.json', dict(status='running', phase=phase, index=index, total=4), replace=True)

    def expire(self, interrupt=None):
        with self.lock:
            if self.finished:
                return
            self.expired.set()
        if interrupt is None:
            import _thread
            interrupt = _thread.interrupt_main
        interrupt()

    def finish(self, result, error=None):
        with self.lock:
            if self.finished:
                return False
            if error is None:
                try:
                    self.check(); need(result.get('decision') == 'engineering_only', 'engineering-only result required'); verify_seal(self.out)
                except BaseException as problem:
                    error = problem
            ok = error is None and not self.secondary
            record = dict(result, status='completed' if ok else 'timeout' if isinstance(error, TimeoutError) else 'failed', completed=ok,
                decision='engineering_only' if ok else 'stop', engineering_passed=ok, method_success=False, formal_eligible=False,
                automatic_next_stage=False, labels_read=False, support_labels_read=False, query_labels_read=False,
                p0_read=False, semantic_evaluation=False, unlock_locked_validation=False,
                elapsed_seconds=time.monotonic() - self.started, secondary_errors=self.secondary.copy(), limitations=LIMITATIONS)
            if error is not None:
                record['primary_error'] = dict(type=type(error).__name__, message=str(error),
                    traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
            failures = []
            for name in ('summary.json', 'run.json', 'progress.json'):
                try:
                    write_file(self.out / name, record, replace=True)
                except BaseException as problem:
                    failures.append(name + ': ' + repr(problem))
            if failures:
                self.secondary.extend(failures)
                record.update(status='failed', completed=False, decision='stop', engineering_passed=False, secondary_errors=self.secondary.copy())
                for name in ('summary.json', 'run.json', 'progress.json'):
                    try:
                        write_file(self.out / name, record, replace=True)
                    except BaseException as problem:
                        print('terminal secondary failure: ' + repr(problem), file=sys.stderr, flush=True)
            self.finished = True
            return bool(record['completed'])


def verify_seal(out):
    out = Path(out); receipt = json.loads((out / 'snapshot_seal.json').read_text(encoding='utf-8'))
    need(receipt['status'] == 'sealed' and receipt['labels_read'] is False and receipt['p0_read'] is False, 'no-label snapshot metadata')
    need(set(receipt['files']).isdisjoint(EXCLUDED), 'mutable files in snapshot')
    for name, digest in receipt['files'].items():
        need(Path(name).name == name and not (out / name).is_symlink(), 'unsafe sealed path')
        need(sha(out / name) == digest, 'sealed artifact changed: ' + name)
    need({p.name for p in out.iterdir() if p.name not in EXCLUDED} == set(receipt['files']), 'unsealed artifact present')
    return receipt


def manifest_files(record):
    """Only the actual reviewed schema-v1 official package closure is accepted."""
    need(record.get('schema_version') == 1 and record.get('status') == 'completed' and record.get('reviewed') is True and
         record.get('commit') == COMMIT and record.get('repository') == 'https://github.com/facebookresearch/dinov2', 'reviewed pinned source manifest required')
    files = record['files']; allowed = record['allowed_files']; review = record['manual_review']
    need(len(files) == 12 and set(files) == set(allowed) == set(record['directory_inventory']['files']), 'exact reviewed twelve-file closure')
    need(review.get('tensor_only') is True and review.get('tensor_fallback_statically_available') is True and
         review.get('timm_import') is False and review.get('xformers_disabled_supported') is True, 'reviewed native Tensor fallback required')
    need(record['constructor'] == 'vit_small' and record['constructor_kwargs'] == CONSTRUCTOR, 'reviewed exact official constructor')
    result = {}
    for name, entry in files.items():
        need(entry.get('reviewed') is True and isinstance(entry.get('bytes'), int) and entry['bytes'] > 0, 'unreviewed/invalid source entry: ' + name)
        result[name] = entry['sha256']
    return result


def verify_source(root, manifest_path, manifest_sha):
    root, manifest_path = Path(root).absolute(), Path(manifest_path).absolute()
    need(not root.is_symlink() and root.is_dir() and not manifest_path.is_symlink(), 'source/manifest symlink forbidden')
    need(sha(manifest_path) == manifest_sha, 'source manifest SHA mismatch')
    record = json.loads(manifest_path.read_text(encoding='utf-8')); files = manifest_files(record)
    need(isinstance(files, dict) and len(files) > 0, 'reviewed exact source allowlist required')
    actual, directories = set(), set()
    for path in root.rglob('*'):
        need(not path.is_symlink() and not (hasattr(path, 'is_junction') and path.is_junction()), 'source contains symlink/junction: ' + str(path))
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
        elif path.is_dir():
            directories.add(path.relative_to(root).as_posix())
    need(actual == set(files), 'unreviewed/missing source files; exact allowlist required')
    if 'allowed_directories' in record:
        need(directories == set(record['allowed_directories']) == set(record['directory_inventory']['directories']), 'unreviewed source directory')
    for name, expected in files.items():
        need(isinstance(name, str) and name and '\\' not in name and ':' not in name and
             not name.startswith('/') and all(p not in ('', '.', '..') for p in name.split('/')), 'unsafe source member')
        need(re.fullmatch('[0-9a-f]{64}', expected) and sha(root / name) == expected, 'reviewed source file SHA mismatch: ' + name)
        if isinstance(record.get('files', {}).get(name), dict):
            need((root / name).stat().st_size == record['files'][name]['bytes'], 'source file byte count mismatch: ' + name)
    need('dinov2/models/vision_transformer.py' in files and 'dinov2/__init__.py' in files, 'real package constructor closure required')
    return record, files


def bind_inputs(paths, expected):
    actual = {key: sha(path) for key, path in paths.items()}
    need(actual == expected, 'fixed input/code/protocol SHA mismatch')
    return actual


def validate_render(arrays, png):
    need(set(arrays) == {'rgb', 'owner_id', 'depth', 'valid'}, 'render-only NPZ keys; no semantic data')
    rgb, owner, depth, valid = (arrays[k] for k in ('rgb', 'owner_id', 'depth', 'valid'))
    need(rgb.dtype == np.uint8 and rgb.shape == (480, 640, 3) and png.dtype == np.uint8 and png.shape == rgb.shape and
         png.tobytes() == rgb.tobytes(), 'PNG RGB/array exact identity')
    need(owner.dtype == np.int64 and depth.dtype == np.float64 and valid.dtype == bool and
         owner.shape == depth.shape == valid.shape == (480, 640), 'owner/depth/valid schema')
    need(np.array_equal(valid, owner >= 0) and np.array_equal(valid, np.isfinite(depth)), 'valid/owner/depth identity')
    need(np.all(owner[~valid] == -1) and np.all(np.isposinf(depth[~valid])) and np.all(rgb[~valid] == 0), 'invalid pixels must remain black/no owner')
    need(np.all((owner[valid] >= 0) & (owner[valid] < POINTS)) and np.all(depth[valid] > 0), 'original owner range/depth')
    need(int(valid.sum()) == VALID_PIXELS and len(np.unique(owner[valid])) == VISIBLE, 'fixed render visibility inventory')


def reference_mapping(owner, valid):
    v, u = np.nonzero(valid); point = owner[valid]; patch = (v // 14) * 46 + (u // 14)
    pairs = np.unique(np.column_stack((point, patch)), axis=0)
    ids, count = np.unique(pairs[:, 0], return_counts=True)
    return dict(visible_point_id=ids.astype(np.int64), patch_offsets=np.r_[0, np.cumsum(count)].astype(np.int64),
        patch_index=pairs[:, 1].astype(np.int64), point_patch_count=count.astype(np.int64),
        pair_point_row=np.repeat(np.arange(len(ids), dtype=np.int64), count), pair_point_id=pairs[:, 0].astype(np.int64),
        pair_patch_index=pairs[:, 1].astype(np.int64))


def mapping_gate(mapping, owner, valid):
    pack_tree(mapping); expected = reference_mapping(owner, valid)
    for key, value in expected.items():
        actual = array(mapping[key]); need(actual.dtype == value.dtype and actual.shape == value.shape and actual.tobytes() == value.tobytes(), 'independent mapping mismatch: ' + key)
    for key, expected_value in (('valid_pixel_count', VALID_PIXELS), ('visible_point_count', VISIBLE), ('num_points', POINTS),
                                ('pair_count', len(expected['patch_index'])), ('valid_patch_count', len(np.unique(expected['patch_index'])))):
        need(int(array(mapping[key])) == expected_value, 'mapping count: ' + key)
    return expected


def preprocess_gate(actual, rgb):
    need(isinstance(actual, np.ndarray) and actual.dtype == np.float32 and actual.shape == (1, 3, 490, 644) and
         actual.flags.c_contiguous and np.isfinite(actual).all(), 'FP32 NCHW blackpad image')
    padded = np.zeros((490, 644, 3), np.uint8); padded[:480, :640] = rgb
    mean, std = np.asarray((.485, .456, .406), np.float32), np.asarray((.229, .224, .225), np.float32)
    reference = np.ascontiguousarray(((padded.astype(np.float32) / np.float32(255.) - mean) / std).transpose(2, 0, 1)[None])
    need(actual.tobytes() == reference.tobytes(), 'fixed no-resize preprocessing mismatch')
    return dict(input_rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(), padded_rgb_sha256=hashlib.sha256(padded.tobytes()).hexdigest(),
        nchw_sha256=hashlib.sha256(actual.tobytes()).hexdigest(), padding_right=4, padding_bottom=10,
        resize=False, crop=False, black_rgb=[0, 0, 0], grid_rows=35, grid_cols=46, patch_order='official PatchEmbed.flatten(2).transpose(1,2); row major')


def load_mapper(path, expected):
    raw = Path(path).read_bytes(); need(hashlib.sha256(raw).hexdigest() == expected, 'mapping code changed before import')
    module = ModuleType('_n20_frozen_mapping'); module.__file__ = str(path)
    exec(compile(raw, str(path), 'exec'), module.__dict__)
    return module


def prepare(args, terminal):
    paths = {key: Path(getattr(args, key)).absolute() for key in ('source_manifest', 'checkpoint', 'render_png', 'render_arrays', 'camera', 'mapping', 'protocol')}
    paths['worker'] = Path(__file__).absolute()
    expected = dict(FIXED, source_manifest=args.source_manifest_sha256, checkpoint=args.checkpoint_sha256,
        mapping=args.mapping_sha256, protocol=args.protocol_sha256, worker=args.worker_sha256)
    need(all(isinstance(v, str) and re.fullmatch('[0-9a-f]{64}', v) for v in expected.values()), 'full fixed SHA bindings required')
    bind_inputs(paths, expected); record, files = verify_source(args.source_root, paths['source_manifest'], args.source_manifest_sha256)
    terminal.put('source_file_manifest.json', dict(source_root=str(Path(args.source_root).absolute()), source_manifest_sha256=args.source_manifest_sha256,
        commit=COMMIT, files=files, verified_exact_allowlist=True, original_manifest=record))
    with np.load(paths['render_arrays'], allow_pickle=False) as archive:
        need(set(archive.files) == {'rgb', 'owner_id', 'depth', 'valid'}, 'only four fixed render NPZ members')
        arrays = {key: archive[key] for key in ('rgb', 'owner_id', 'depth', 'valid')}
    from PIL import Image
    with Image.open(paths['render_png']) as image:
        need(image.mode == 'RGB', 'render PNG must already be RGB'); png = np.asarray(image).copy()
    validate_render(arrays, png); camera = json.loads(paths['camera'].read_text(encoding='utf-8'))
    need(camera['scene'] == 'scene0392_00' and str(camera['frame_id']) == '00000' and camera['width'] == 640 and camera['height'] == 480, 'fixed camera identity')
    mapper = load_mapper(paths['mapping'], args.mapping_sha256)
    tick = time.perf_counter(); mapping = mapper.build_mapping(arrays['owner_id'], arrays['valid'], num_points=POINTS)
    mapping_gate(mapping, arrays['owner_id'], arrays['valid']); processed = mapper.preprocess(arrays['rgb'])
    preprocess = preprocess_gate(processed, arrays['rgb']); terminal.cost['mapping_preprocess_seconds'] = time.perf_counter() - tick
    terminal.put('mapping.npz', {k: array(v) for k, v in mapping.items()}, True)
    terminal.put('preprocessed.npz', dict(nchw=processed), True); terminal.put('preprocess_identity.json', preprocess)
    terminal.put('input_identity.json', dict(inputs=expected, paths={k: str(v) for k, v in paths.items()}, constructor=CONSTRUCTOR,
        source_commit=COMMIT, checkpoint_sha_provenance='computed_only', labels_read=False, p0_read=False, limitations=LIMITATIONS))
    return dict(paths=paths, inputs=expected, source_files=files, source_record=record, source_root=Path(args.source_root).absolute(),
                mapper=mapper, mapping=mapping, processed=processed)


def rng_capture(torch, cuda=True):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch_cpu=torch.get_rng_state().clone(),
                torch_cuda=torch.cuda.get_rng_state(0).clone() if cuda else None)


def rng_restore(torch, value, cuda=True):
    random.setstate(value['python']); np.random.set_state(value['numpy']); torch.set_rng_state(value['torch_cpu'])
    if cuda:
        torch.cuda.set_rng_state(value['torch_cuda'], 0)


def backend_capture(torch):
    return dict(threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(), dtype=torch.get_default_dtype(),
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
        cudnn_enabled=torch.backends.cudnn.enabled, cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic, deterministic=torch.are_deterministic_algorithms_enabled(),
        warn_only=torch.is_deterministic_algorithms_warn_only_enabled())


def backend_restore(torch, value):
    torch.set_num_threads(value['threads']); torch.set_default_dtype(value['dtype'])
    torch.backends.cuda.matmul.allow_tf32 = value['matmul_tf32']
    for key, attr in (('cudnn_tf32', 'allow_tf32'), ('cudnn_enabled', 'enabled'), ('cudnn_benchmark', 'benchmark'), ('cudnn_deterministic', 'deterministic')):
        setattr(torch.backends.cudnn, attr, value[key])
    torch.use_deterministic_algorithms(value['deterministic'], warn_only=value['warn_only'])
    need(backend_capture(torch) == value, 'backend/intra restoration or interop preservation failed')


@contextlib.contextmanager
def runtime_scope(torch, terminal, device='cuda:0'):
    cuda = device.startswith('cuda'); backend, initial, primary = backend_capture(torch), None, None
    try:
        if cuda:
            need(os.environ.get('CUDA_VISIBLE_DEVICES') == '7' and torch.cuda.is_available() and torch.cuda.device_count() == 1, 'only physical GPU7 visible')
            need(all(os.environ.get(k) == '4' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')), 'CPU4 dispatch environment')
            need(os.environ.get('XFORMERS_DISABLED') == '1', 'official native Tensor fallback requires dispatch XFORMERS_DISABLED=1')
            torch.cuda.set_device(0); torch.cuda.init(); torch.cuda.reset_peak_memory_stats(0)
        initial = rng_capture(torch, cuda); terminal.put('rng_before.npz', pack_tree(initial), True)
        torch.set_num_threads(4); torch.set_default_dtype(torch.float32)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        random.seed(42); np.random.seed(42); torch.manual_seed(42)
        if cuda:
            torch.cuda.manual_seed(42)
        terminal.put('runtime.json', dict(torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
            device=device, physical_gpu=7 if cuda else None, dtype='float32', tf32=False, amp=False, cpu_threads=4,
            interop_threads=backend['interop_threads'], seed=42, inner_wall_seconds=180, outer_wall_seconds=210,
            xformers_disabled=os.environ.get('XFORMERS_DISABLED'), official_tensor_fallback=True))
        yield
    except BaseException as problem:
        primary = problem
        raise
    finally:
        errors = []
        if cuda:
            try:
                terminal.cost.update(peak_allocated_bytes=int(torch.cuda.max_memory_allocated(0)), peak_reserved_bytes=int(torch.cuda.max_memory_reserved(0)))
            except BaseException as problem:
                errors.append(('memory', problem))
        for name in ('rng', 'backend'):
            try:
                if name == 'rng' and initial is not None:
                    rng_restore(torch, initial, cuda); restored = rng_capture(torch, cuda)
                    need(fingerprint(initial) == fingerprint(restored), 'RNG restoration failed')
                    terminal.put('rng_restored.npz', pack_tree(restored), True, cleanup=True)
                if name == 'backend':
                    backend_restore(torch, backend); terminal.put('restoration.json', dict(rng_restored=initial is not None,
                        backend_restored=True, intra_threads_restored=True, interop_threads_unchanged=True), cleanup=True)
            except BaseException as problem:
                errors.append((name, problem))
        terminal.secondary.extend(name + ': ' + repr(problem) for name, problem in errors)
        if errors and primary is None:
            raise errors[0][1]


def tensor_record(value, torch):
    if value is None:
        return dict(is_none=True)
    need(isinstance(value, torch.Tensor), 'registered state must be Tensor or None')
    v = value.detach().cpu().contiguous()
    need(bool(torch.isfinite(v).all()), 'nonfinite registered model state')
    raw = v.reshape(-1).view(torch.uint8).numpy().tobytes()
    return dict(is_none=False, dtype=str(v.dtype), shape=list(v.shape), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def model_snapshot(model, torch):
    parameters, persistent, nonpersistent = {}, {}, {}
    for module_name, module in model.named_modules():
        prefix = module_name + '.' if module_name else ''
        for name, value in module._parameters.items():
            parameters[prefix + name] = tensor_record(value, torch)
        for name, value in module._buffers.items():
            target = nonpersistent if name in module._non_persistent_buffers_set else persistent
            target[prefix + name] = tensor_record(value, torch)
    return dict(parameters=parameters, persistent_buffers=persistent, nonpersistent_buffers=nonpersistent)


def state_gate(before, after):
    changes = {}
    for kind in ('parameters', 'persistent_buffers', 'nonpersistent_buffers'):
        names = sorted(set(before[kind]) | set(after[kind]))
        changed = {name: dict(before=before[kind].get(name), after=after[kind].get(name)) for name in names if before[kind].get(name) != after[kind].get(name)}
        if changed:
            changes[kind] = changed
    need(not changes, 'model state/cached buffer changed: ' + json.dumps(changes, sort_keys=True))
    return dict(parameters_unchanged=True, persistent_buffers_unchanged=True, nonpersistent_buffers_unchanged=True,
                nonpersistent_field_count=len(before['nonpersistent_buffers']))


def inspect_checkpoint(torch, path, terminal):
    state = torch.load(str(path), map_location='cpu', weights_only=True)
    need(isinstance(state, dict), 'safe checkpoint must be the actual flat state dictionary')
    metadata = {}; failures = []
    for key, value in state.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            failures.append(dict(key=str(key), type=type(value).__name__)); continue
        metadata[key] = tensor_record(value, torch)
    terminal.put('checkpoint_inspection.json', dict(weights_only=True, map_location='cpu', container_type=type(state).__name__,
        structure='flat_string_to_tensor', keys=sorted(metadata), key_count=len(state), tensor_count=len(metadata),
        element_count=sum(v.numel() for v in state.values() if isinstance(v, torch.Tensor)),
        tensors=metadata, non_tensor_entries=failures, checkpoint_sha256=sha(path), sha_provenance='computed_only'))
    need(len(state) > 0 and not failures, 'checkpoint is not a flat tensor state dictionary; no wrapper-key guessing or unsafe fallback')
    return state


def import_constructor(data):
    root = data['source_root']; trusted = Path.cwd().resolve()
    need(sys.flags.isolated == 1 and trusted != root.resolve() and root.resolve() not in trusted.parents,
         'Python -I from trusted working directory outside downloaded source required')
    need(not any(name == 'dinov2' or name.startswith('dinov2.') for name in sys.modules), 'DINO package preloaded before verified import')
    sys.path.insert(0, str(root))
    try:
        module = importlib.import_module('dinov2.models.vision_transformer')
        need(Path(module.__file__).resolve() == (root / 'dinov2/models/vision_transformer.py').resolve(), 'constructor module origin mismatch')
        return module.vit_small
    finally:
        sys.path.remove(str(root))


def verify_imports(data):
    imported = {}
    for name, module in list(sys.modules.items()):
        if name == 'dinov2' or name.startswith('dinov2.'):
            path = Path(module.__file__).absolute(); relative = path.relative_to(data['source_root']).as_posix()
            need(relative in data['source_files'] and sha(path) == data['source_files'][relative], 'unreviewed DINO import: ' + name)
            imported[name] = dict(file=relative, sha256=data['source_files'][relative])
    need(imported, 'official package was not actually imported')
    return imported


def token_gate(first, second):
    need(first.dtype == second.dtype == np.float32 and first.shape == second.shape == (1, TOKENS, EMBED) and
         np.isfinite(first).all() and np.isfinite(second).all(), 'finite FP32 x_norm_patchtokens[1,1610,384] required')
    difference = float(np.max(np.abs(first - second)))
    need(difference <= 1e-6, 'repeat inference maxabs >1e-6')
    return dict(passed=True, max_absolute=difference, tolerance=1e-6)


def pool_gate(tokens, mapping, actual):
    ids, offsets, patch = (array(mapping[k]) for k in ('visible_point_id', 'patch_offsets', 'patch_index'))
    actual = array(actual)
    need(actual.dtype == np.float32 and actual.shape == (len(ids), EMBED) and np.isfinite(actual).all(), 'finite visible-only FP32 features')
    reference = np.empty_like(actual)
    for start in range(0, len(ids), 2048):
        stop = min(start + 2048, len(ids)); a, b = int(offsets[start]), int(offsets[stop])
        selected = tokens[patch[a:b]].astype(np.float64)
        sums = np.add.reduceat(selected, offsets[start:stop] - a, axis=0)
        reference[start:stop] = (sums / np.diff(offsets[start:stop + 1])[:, None]).astype(np.float32)
    error = np.abs(actual.astype(np.float64) - reference.astype(np.float64))
    need(np.all(error <= 1e-6 + 1e-6 * np.abs(reference)), 'independent point-patch mean mismatch')
    return dict(passed=True, max_absolute=float(error.max(initial=0)), atol=1e-6, rtol=1e-6,
                visible_rows=len(ids), feature_bytes=int(actual.nbytes), hidden_feature_rows=0, extra_l2=False)


def run_model(data, terminal, torch):
    tick = time.perf_counter(); constructor = import_constructor(data)
    terminal.put('source_imports.json', verify_imports(data))
    model = constructor(**data['source_record']['constructor_kwargs'])
    weights = inspect_checkpoint(torch, data['paths']['checkpoint'], terminal)
    loaded = model.load_state_dict(weights, strict=True)
    need(not loaded.missing_keys and not loaded.unexpected_keys, 'strict state load must have zero missing/unexpected keys')
    del weights
    model = model.to(device='cuda:0', dtype=torch.float32).eval()
    need(all(not module.training for module in model.modules()) and all(p.dtype == torch.float32 for p in model.parameters()), 'entire model FP32 eval')
    torch.cuda.synchronize(0); terminal.cost['construct_safe_inspect_strict_load_seconds'] = time.perf_counter() - tick
    terminal.put('strict_load.json', dict(weights_only=True, strict=True, missing_keys=[], unexpected_keys=[],
        constructor_module='dinov2.models.vision_transformer', constructor='vit_small', kwargs=CONSTRUCTOR,
        architecture='dinov2_vits14_reg', patch_size=14, register_tokens=4, embedding_dimension=384, tensor_path_only=True))
    before = model_snapshot(model, torch); terminal.put('model_state_before.json', before)
    primary, tokens = None, []
    try:
        x = torch.as_tensor(data['processed'], dtype=torch.float32, device='cuda:0')
        with torch.inference_mode():
            for i in range(2):
                terminal.check(); torch.cuda.synchronize(0); tick = time.perf_counter()
                output = model.forward_features(x)
                torch.cuda.synchronize(0); terminal.cost['forward%d_seconds' % (i + 1)] = time.perf_counter() - tick
                need(isinstance(output, dict) and 'x_norm_patchtokens' in output, 'official forward_features patch-token dictionary')
                value = output['x_norm_patchtokens']
                need(isinstance(value, torch.Tensor) and value.dtype == torch.float32, 'plain Tensor FP32 patch output')
                cpu = value.detach().cpu().numpy().copy(); tokens.append(cpu)
                terminal.put('tokens_forward%d.npz' % (i + 1), dict(x_norm_patchtokens=cpu), True)
                del output, value
                terminal.progress('fixed_input_forward_complete', i + 2)
        repeat = token_gate(*tokens); tick = time.perf_counter()
        mapping_before = fingerprint(data['mapping']); visible = data['mapper'].pool_tokens(tokens[0][0], data['mapping'])
        need(fingerprint(data['mapping']) == mapping_before, 'pool_tokens mutated saved mapping')
        pooled = pool_gate(tokens[0][0], data['mapping'], visible)
        terminal.put('visible_features.npz', dict(point_id=array(data['mapping']['visible_point_id']).copy(), feature=array(visible).copy(),
            point_patch_count=array(data['mapping']['point_patch_count']).copy()), True)
        terminal.cost['pool_reference_save_seconds'] = time.perf_counter() - tick
        terminal.put('gates.json', dict(repeat=repeat, pooling=pooled, strict=True, weights_only=True, labels_read=False, p0_read=False))
        return dict(repeat=repeat, visible_points=len(visible), patch_tokens=TOKENS, embedding_dimension=EMBED)
    except BaseException as problem:
        primary = problem
        raise
    finally:
        try:
            after = model_snapshot(model, torch); terminal.put('model_state_after.json', after, cleanup=True)
            checked = state_gate(before, after); terminal.put('model_state_check.json', checked, cleanup=True)
        except BaseException as problem:
            if primary is None:
                raise
            terminal.secondary.append('model state cleanup: ' + repr(problem))


def gpu_statistics():
    result = subprocess.run(['nvidia-smi', '--id=7', '--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'],
        check=True, capture_output=True, text=True, timeout=3)
    return dict(csv=result.stdout.strip(), captured_unix=time.time(), columns=['index', 'uuid', 'memory_used_MiB', 'memory_total_MiB', 'utilization_percent'])


def execute(args, terminal):
    primary = None
    try:
        tick = time.perf_counter(); data = prepare(args, terminal); terminal.cost['input_source_mapping_prepare_seconds'] = time.perf_counter() - tick
        terminal.check(); tick = time.perf_counter()
        import torch
        terminal.cost['torch_import_seconds'] = time.perf_counter() - tick
        with runtime_scope(torch, terminal):
            terminal.put('gpu_before.json', gpu_statistics()); result = run_model(data, terminal, torch); terminal.put('gpu_after.json', gpu_statistics())
        terminal.check(); bind_inputs(data['paths'], data['inputs'])
        verify_source(data['source_root'], data['paths']['source_manifest'], args.source_manifest_sha256)
        terminal.cost.update(elapsed_before_seal_seconds=time.monotonic() - terminal.started,
            checkpoint_download_cost_included=False, cost_scope='preexisting fixed render, strict model load, two forward passes and point-patch pooling')
        terminal.put('cost.json', terminal.cost)
        files = sorted(p.name for p in terminal.out.iterdir() if p.name not in EXCLUDED)
        need(all((terminal.out / n).is_file() and not (terminal.out / n).is_symlink() for n in files), 'immutable files only')
        terminal.check(); write_file(terminal.out / 'snapshot_seal.json', dict(status='sealed', inputs=data['inputs'], source_files=data['source_files'],
            labels_read=False, p0_read=False, semantic_evaluation=False, files={n: sha(terminal.out / n) for n in files}))
        verify_seal(terminal.out); result.update(decision='engineering_only', snapshot_seal_sha256=sha(terminal.out / 'snapshot_seal.json'))
        return result
    except BaseException as problem:
        primary = problem
        raise
    finally:
        if primary is not None:
            try:
                terminal.cost.update(partial=True, elapsed_seconds=time.monotonic() - terminal.started); terminal.put('failure_cost.json', terminal.cost, cleanup=True)
            except BaseException as problem:
                terminal.secondary.append('failure cost: ' + repr(problem))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('source-root', 'source-manifest', 'source-manifest-sha256', 'checkpoint', 'checkpoint-sha256', 'render-png', 'render-arrays',
                'camera', 'mapping', 'mapping-sha256', 'protocol', 'protocol-sha256', 'worker-sha256', 'out-dir'):
        p.add_argument('--' + key, required=True)
    return p


def main(argv=None):
    args = parser().parse_args(argv); out = Path(args.out_dir).absolute()
    need(not out.exists(), 'fresh output directory required; prior attempts retained')
    out.mkdir(parents=True, exist_ok=False); terminal = Terminal(out, started=_ENTRY if argv is None else None)
    timer = threading.Timer(max(.001, INNER - (time.monotonic() - terminal.started)), terminal.expire); timer.daemon = True; timer.start()
    result, error = {}, None
    try:
        terminal.check(); result = execute(args, terminal); terminal.check()
    except BaseException as problem:
        if isinstance(problem, KeyboardInterrupt) and terminal.expired.is_set():
            error = TimeoutError('N20-A inner180 budget exhausted'); error.__traceback__ = problem.__traceback__
        else:
            error = problem
    finally:
        timer.cancel(); completed = terminal.finish(result, error)
    return 0 if completed else 2 if terminal.expired.is_set() or isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
