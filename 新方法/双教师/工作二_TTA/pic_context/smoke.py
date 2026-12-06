#!/usr/bin/env python3
"""N14-A sealed, GT-free PIC interface smoke; real runs are manual and GPU7 only."""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_key] = '4'
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import threading
import time
import traceback
from types import ModuleType
import uuid
import zipfile
import numpy as np
sys.dont_write_bytecode = True

BANK_SHA = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
SOURCE_SHA = 'bff46688fc080e39e7704be44d62cfb1b5b2edf57e2c7e96072117962e559c16'
PALETTE_SHA = 'd4dd661f9305ffdc287d7b903dbc868833143e48711e12c0727004b917aae6d8'
QUERY_SHA = '52ba1aa491768f1be8c479049b398a0c29a6ac988021f92ced4b9a3e7f0740c2'
CHECKPOINT_SHA = '56f7c801a4efea0fd670b2ac3bc22453f7a7d7b566a56244c82a61d2284b0315'
SUPPORT, QUERY, CLASSES = 'scene0078_02', 'scene0000_00', (1, 4, 6, 7, 8, 9)
ROWS, SUPPORT_N, QUERY_N, SAMPLE_N, INNER, OUTER = 7135, 379, 81369, 1024, 120, 150


def need(ok, message):
    if not bool(ok):
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def atomic(path, value, arrays=False):
    path = Path(path); tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('xb' if arrays else 'x', **({} if arrays else {'encoding': 'utf-8'})) as stream:
            if arrays:
                np.savez(stream, **value)
            else:
                json.dump(value, stream, indent=2, allow_nan=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


class Terminal:
    def __init__(self, out, budget=INNER):
        self.out, self.budget, self.started = Path(out), budget, time.monotonic()
        self.lock, self.finished, self.secondary, self.timings = threading.RLock(), False, [], {}

    def check(self):
        need(not self.finished, 'terminal already sealed; late work forbidden')
        if time.monotonic() - self.started >= self.budget:
            raise TimeoutError('fixed inner120 budget exceeded')

    def put(self, name, value, arrays=False):
        with self.lock:
            self.check(); atomic(self.out / name, value, arrays)

    def progress(self, phase, index, total):
        self.put('progress.json', dict(status='running', phase=phase, index=index, total=total))

    def finish(self, result, error=None):
        with self.lock:
            if self.finished:
                return False
            self.finished = True
            record = dict(result, status='timeout' if isinstance(error, TimeoutError) else 'failed' if error else 'completed',
                          completed=error is None, formal_eligible=False, query_labels_read=False,
                          elapsed_seconds=time.monotonic() - self.started, secondary_errors=self.secondary)
            if error is not None:
                detail = dict(type=type(error).__name__, message=str(error),
                    traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
                if 'primary_error' in record:
                    self.secondary.append('outer/secondary failure: ' + repr(detail))
                else:
                    record['primary_error'] = detail
            for name in ('summary.json', 'run.json', 'progress.json'):
                try:
                    atomic(self.out / name, record)
                except Exception as problem:
                    self.secondary.append(name + ': ' + type(problem).__name__ + ': ' + str(problem))
                    if error is None:
                        record.update(status='failed', completed=False)
            if self.secondary:
                try:
                    atomic(self.out / 'terminal_errors.json', record)
                except Exception as problem:
                    print('secondary terminal write: ' + repr(problem), file=sys.stderr, flush=True)
            return True

    def expire(self, hard_exit=os._exit):
        with self.lock:
            if self.finished:
                return
            self.finish({}, TimeoutError('fixed inner120 budget exceeded'))
            hard_exit(2)


def labels_at(bank, rows, count):
    """Only selected scalar labels are interpreted; ZIP skips may decompress other bytes."""
    rows = np.asarray(rows); order = np.argsort(rows); selected = rows[order]
    need(rows.dtype == np.int64 and rows.ndim == 1 and len(rows) > 0 and
         np.all((selected >= 0) & (selected < count)) and np.all(np.diff(selected) > 0), 'selected label rows')
    with zipfile.ZipFile(bank) as archive, archive.open('label.npy') as stream:
        version = np.lib.format.read_magic(stream); need(version in ((1, 0), (2, 0)), 'label format')
        header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = header(stream)
        need(shape == (count,) and not fortran and dtype.kind in 'iu', 'label schema')
        start = stream.tell(); result = np.empty(len(rows), np.int64)
        bounds = np.r_[0, np.flatnonzero(np.diff(selected) != 1) + 1, len(rows)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            stream.seek(start + int(selected[a]) * dtype.itemsize); raw = stream.read(int(b - a) * dtype.itemsize)
            need(len(raw) == (b - a) * dtype.itemsize, 'truncated selected labels')
            result[a:b] = np.frombuffer(raw, dtype=dtype)
    return result[np.argsort(order)]


def normalize(x):
    x = np.asarray(x, dtype=np.float64); need(x.ndim == 2 and x.shape[1] == 3 and np.isfinite(x).all(), 'finite XYZ')
    mean = x.mean(0); radius = float(np.linalg.norm(x - mean, axis=1).max())
    need(radius > 0 and np.isfinite(radius), 'nondegenerate unit ball')
    return ((x - mean) / radius).astype(np.float32), dict(mean=mean.tolist(), max_l2_radius=radius)


def prepare(a, terminal):
    need(a.checkpoint_sha256 == CHECKPOINT_SHA and a.checkpoint_key == 'base_model' and
         a.strip_module_prefix is True, 'inspected fixed checkpoint/key/prefix required')
    expected = dict(bank=BANK_SHA, bank_manifest=MANIFEST_SHA, source_model=SOURCE_SHA,
                    palette=PALETTE_SHA, adapter=a.adapter_sha256, checkpoint=CHECKPOINT_SHA,
                    query_coord=QUERY_SHA)
    need(all(isinstance(v, str) and len(v) == 64 and all(c in '0123456789abcdef' for c in v)
             for v in expected.values()), 'explicit full SHA256 bindings required')
    paths = {key: str(Path(getattr(a, key)).resolve()) for key in expected}
    paths['query_coord'] = str(Path(a.query_coord).resolve())
    identity = {key: sha(path) for key, path in paths.items()}
    need(all(identity[k] == v for k, v in expected.items()), 'asset SHA256 mismatch')
    meta = json.loads(Path(a.bank_manifest).read_text(encoding='utf-8'))
    need(meta['control_memory_sha256'] == BANK_SHA and meta['control_nodes'] == ROWS and
         meta['num_classes'] == 57 and meta['num_base'] == 12 and
         tuple(meta['allowed_labels_by_scene'][SUPPORT]) == CLASSES, 'frozen support authorization')
    with np.load(a.bank, allow_pickle=False) as bank:
        scene, point_id, coord = (bank[k] for k in ('scene', 'point_id', 'coord'))
    need(scene.shape == point_id.shape == (ROWS,) and coord.shape == (ROWS, 3) and
         point_id.dtype.kind in 'iu' and np.isfinite(coord).all(), 'bank identity schema')
    rows = np.flatnonzero(scene == SUPPORT).astype(np.int64)
    rows = rows[np.lexsort((rows, point_id[rows]))]
    need(len(rows) == SUPPORT_N and np.all(np.diff(point_id[rows]) > 0) and
         SUPPORT[:9] != QUERY[:9], 'support identity/split')
    raw = np.load(a.query_coord, mmap_mode='r', allow_pickle=False)
    need(isinstance(raw, np.ndarray) and raw.shape == (QUERY_N, 3) and raw.dtype.kind == 'f' and
         np.isfinite(raw).all() and len(raw) >= SAMPLE_N, 'raw coord-only query schema')
    ids = (np.arange(SAMPLE_N, dtype=np.int64) * len(raw)) // SAMPLE_N
    need(len(np.unique(ids)) == SAMPLE_N, 'distinct fixed query indices')
    sx, qx = coord[rows].copy(), np.asarray(raw[ids]).copy()
    terminal.put('identity.npz', dict(support_bank_row=rows, support_point_id=point_id[rows],
        support_coord=sx, query_raw_id=ids, query_coord=qx), True)
    terminal.put('split_identity_seal.json', dict(status='sealed', labels_interpreted=False,
        support_scene=SUPPORT, query_scene=QUERY, support_room=SUPPORT[:9], query_room=QUERY[:9],
        query_coord_only=True, query_raw_count=len(raw), inputs=identity, paths=paths,
        files={'identity.npz': sha(terminal.out / 'identity.npz')}))
    # The seal is durably written before this first interpretation of any bank labels.
    y = labels_at(a.bank, rows, ROWS)
    need(tuple(np.unique(y)) == CLASSES, 'selected support classes/authorization')
    palette = np.load(a.palette, allow_pickle=False)
    need(palette.shape == (50, 3) and palette.dtype.kind == 'f' and np.isfinite(palette).all(), 'fixed palette')
    sx, sn = normalize(sx); qx, qn = normalize(qx); six = palette[:6].astype(np.float32)
    code = np.searchsorted(np.asarray(CLASSES), y); target = six[code]
    terminal.put('normalization.json', dict(support=sn, query=qn, query_statistics='selected1024 input',
        label_to_palette=dict(zip(map(str, CLASSES), range(6))), sparse_distribution_shift=True))
    terminal.put('inputs.npz', dict(support_xyz=sx, support_label=y, support_palette_index=code,
        support_target=target, query_xyz=qx, palette=six), True)
    return dict(support=sx, query=qx, target=target, palette=six, ids=ids, raw=raw,
                normalization=qn, paths=paths, identity=identity)


def validate_pair(first, second, losses):
    need(first.shape == second.shape == (1, 2048, 3), 'rebuild shape must be [1,2048,3]')
    need(first.dtype == second.dtype == np.float32 and np.isfinite(first).all() and
         np.isfinite(second).all() and np.isfinite(losses).all(), 'finite FP32 predictions/losses')
    difference = float(np.max(np.abs(first - second)))
    need(difference <= 1e-6, 'query-placeholder isolation failed')
    return dict(passed=True, max_absolute_error=difference, tolerance=1e-6,
                loss_zero=float(losses[0]), loss_palette0=float(losses[1]), loss_equality_required=False)


def decode(colors, palette, centers, query):
    distance = ((colors.reshape(64, 32, 1, 3) - palette[None, None]) ** 2).sum(-1).mean(1)
    code = distance.argmin(1); nearest = ((query[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
    return dict(center_palette_index=code, center_class=np.asarray(CLASSES)[code],
                mean_palette_squared_distance=distance, sample_center_index=nearest,
                sample_class=np.asarray(CLASSES)[code[nearest]])


def state_snapshot(model, torch):
    result = {}
    for kind, items in (('parameter', model.named_parameters()), ('buffer', model.named_buffers())):
        for name, tensor in items:
            value = tensor.detach().cpu().contiguous()
            result[kind + ':' + name] = dict(shape=list(value.shape), dtype=str(value.dtype),
                sha256=hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
    return result


def rng_capture(torch):
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state(0)


def rng_restore(torch, value):
    random.setstate(value[0]); np.random.set_state(value[1]); torch.set_rng_state(value[2]); torch.cuda.set_rng_state(value[3], 0)


def rng_arrays(value):
    return dict(python=np.asarray(value[0][1], np.int64), python_version=np.asarray(value[0][0]),
        python_gauss_json=np.asarray(json.dumps(value[0][2])), numpy=value[1][1],
        numpy_meta_json=np.asarray(json.dumps([value[1][0], *value[1][2:]])),
        torch_cpu=value[2].cpu().numpy(), torch_cuda=value[3].cpu().numpy())


def run_model(a, data, terminal):
    import torch  # Deliberately delayed: CLI and all synthetic tests need no local torch.
    need(os.environ.get('CUDA_VISIBLE_DEVICES') == '7' and torch.cuda.is_available() and
         torch.cuda.device_count() == 1, 'CUDA_VISIBLE_DEVICES=7 and exactly one visible GPU required')
    backend = dict(threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
        dtype=torch.get_default_dtype(), matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32)
    initial = None; primary = None; before = None; model = None
    try:
        torch.set_num_threads(4); torch.set_default_dtype(torch.float32)
        torch.cuda.set_device(0); torch.cuda.init(); torch.cuda.reset_peak_memory_stats(0)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        initial = rng_capture(torch); terminal.put('rng_before.npz', rng_arrays(initial), True)
        random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed(42)
        raw = Path(a.adapter).read_bytes(); need(hashlib.sha256(raw).hexdigest() == a.adapter_sha256, 'adapter changed before import')
        adapter = ModuleType('_n14_verified_adapter'); adapter.__file__ = str(Path(a.adapter).resolve())
        exec(compile(raw, adapter.__file__, 'exec'), adapter.__dict__)
        tick = time.perf_counter(); model = adapter.build_model(a.source_model)
        loaded = adapter.strict_load(model, a.checkpoint, expected_sha256=a.checkpoint_sha256,
            state_key=a.checkpoint_key, strip_module_prefix=a.strip_module_prefix)
        need(not loaded.missing_keys and not loaded.unexpected_keys, 'strict state load result')
        model = model.to(device='cuda:0', dtype=torch.float32).eval()
        need(all(not module.training for module in model.modules()), 'model must be entirely eval')
        need(all(p.dtype == torch.float32 for p in model.parameters()), 'FP32 model parameters')
        torch.cuda.synchronize(); terminal.timings['construct_strictload_to_eval_seconds'] = time.perf_counter() - tick
        terminal.put('runtime.json', dict(torch=str(torch.__version__), cuda=torch.version.cuda, gpu_physical=7,
            device=torch.cuda.get_device_name(0), cpu_threads=4, seed=42, fp32=True, amp=False,
            checkpoint_key=a.checkpoint_key, strip_module_prefix=a.strip_module_prefix, strict_load=True,
            adapter_identity=getattr(model, 'adapter_identity', None), native_tie_contract='index0 FPS; distance/index KNN'))
        terminal.progress('strict_load_complete', 1, 4)
        before = state_snapshot(model, torch); terminal.put('state_before.json', before)
        tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device='cuda:0').unsqueeze(0)
        support, query, target = (tensor(data[k]) for k in ('support', 'query', 'target'))
        outputs, losses = [], []; forward_rng = rng_capture(torch)
        terminal.put('rng_forward_start.npz', rng_arrays(forward_rng), True)
        with torch.inference_mode():
            centers, center_idx = adapter.sample_farthest_points(query, K=64)
            _, neighbor_idx, _ = adapter.knn_points(centers, query, K=32, return_nn=False)
            ci, ni = center_idx[0].cpu().numpy(), neighbor_idx[0].cpu().numpy()
            terminal.put('geometry.npz', dict(center_sample_index=ci, center_raw_id=data['ids'][ci],
                center_xyz=centers[0].cpu().numpy(), geometry_knn_sample_index=ni,
                geometry_knn_raw_id=data['ids'][ni]), True)
            for tag, placeholder in (('zero', torch.zeros_like(query)),
                                     ('palette0', tensor(np.repeat(data['palette'][0][None], SAMPLE_N, axis=0)))):
                terminal.check(); rng_restore(torch, forward_rng); torch.cuda.synchronize(); tick = time.perf_counter()
                gt_unused, rebuilt, loss = model(support, query, target, placeholder)
                torch.cuda.synchronize(); terminal.timings['forward_' + tag + '_seconds'] = time.perf_counter() - tick
                need(rebuilt.dtype == torch.float32 and loss.numel() == 1, 'FP32 rebuild/scalar loss')
                prediction = rebuilt.detach().cpu().numpy(); value = float(loss.detach().cpu().item())
                terminal.put('prediction_' + tag + '.npz', dict(rebuild=prediction, loss=np.asarray(value)), True)
                terminal.put('rng_after_' + tag + '.npz', rng_arrays(rng_capture(torch)), True)
                outputs.append(prediction); losses.append(value); del gt_unused, rebuilt, loss
                terminal.progress('forward_' + tag + '_complete', len(outputs) + 1, 4)
            isolation = validate_pair(*outputs, losses); terminal.put('isolation.json', isolation)
            tick = time.perf_counter(); mapped = decode(outputs[0], data['palette'], centers[0].cpu().numpy(), data['query'])
            mapped.update(sample_raw_id=data['ids'], center_sample_index=ci, center_raw_id=data['ids'][ci])
            terminal.put('mapped.npz', mapped, True)
            if a.map_full_raw:
                labels = np.empty(len(data['raw']), np.int64); center_cpu = centers[0].cpu()
                for start in range(0, len(labels), 16384):
                    terminal.check(); x = (np.asarray(data['raw'][start:start + 16384], dtype=np.float64) -
                        data['normalization']['mean']) / data['normalization']['max_l2_radius']
                    x = torch.as_tensor(x, dtype=torch.float32)
                    nearest = (x[:, None] - center_cpu[None]).square().sum(-1).argmin(1).numpy()
                    labels[start:start + len(x)] = mapped['center_class'][nearest]
                terminal.put('full_raw_mapping.npz', dict(raw_id=np.arange(len(labels)), predicted_class=labels), True)
            terminal.timings['mapping_and_output_seconds'] = time.perf_counter() - tick
        return dict(isolation=isolation, center_count=64, mapped_sample_count=SAMPLE_N,
                    full_raw_mapping=a.map_full_raw, subset_classes=list(CLASSES), all57_deployed=False)
    except BaseException as problem:
        primary = problem; raise
    finally:
        for action in ('state', 'rng', 'backend', 'memory'):
            try:
                if action == 'state' and before is not None:
                    after = state_snapshot(model, torch); terminal.put('state_after.json', after)
                    terminal.put('state_check.json', dict(byte_identical=before == after, tensor_count=len(before)))
                    need(before == after, 'parameters/buffers changed during inference')
                if action == 'rng' and initial is not None:
                    rng_restore(torch, initial); restored = rng_capture(torch)
                    need(all(np.array_equal(rng_arrays(initial)[k], v) for k, v in rng_arrays(restored).items()), 'RNG restoration failed')
                    terminal.put('rng_restored.npz', rng_arrays(restored), True)
                if action == 'backend':
                    torch.set_num_threads(backend['threads']); torch.set_default_dtype(backend['dtype'])
                    torch.backends.cuda.matmul.allow_tf32 = backend['matmul_tf32']
                    torch.backends.cudnn.allow_tf32 = backend['cudnn_tf32']
                    restored = dict(threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                        dtype=torch.get_default_dtype(), matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                        cudnn_tf32=torch.backends.cudnn.allow_tf32)
                    terminal.put('backend_check.json', dict(restored=restored == backend,
                        before={k: str(v) if k == 'dtype' else v for k, v in backend.items()},
                        after={k: str(v) if k == 'dtype' else v for k, v in restored.items()}))
                    need(restored == backend, 'backend restoration failed')
                if action == 'memory':
                    terminal.timings.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                                            peak_reserved_bytes=torch.cuda.max_memory_reserved(0))
            except BaseException as problem:
                if primary is None:
                    primary = problem
                terminal.secondary.append(action + ': ' + repr(problem))
        if primary is not None and sys.exc_info()[0] is None:
            raise primary


def execute(a, terminal):
    tick = time.perf_counter(); error = None; data = None
    try:
        data = prepare(a, terminal); terminal.timings['bind_prepare_seconds'] = time.perf_counter() - tick
        result = run_model(a, data, terminal); terminal.check()
        need(all(sha(path) == data['identity'][key] for key, path in data['paths'].items()), 'input changed during run')
        terminal.timings['total_before_seal_seconds'] = time.perf_counter() - tick
        terminal.put('cost.json', terminal.timings)
        names = sorted(p.name for p in terminal.out.iterdir() if p.is_file() and p.name not in
                       ('launch.json', 'summary.json', 'run.json', 'progress.json', 'smoke_seal.json'))
        terminal.put('smoke_seal.json', dict(status='sealed', inputs=data['identity'], worker_sha256=sha(__file__),
            files={n: sha(terminal.out / n) for n in names}, query_labels_read=False,
            support_label_rows=SUPPORT_N, full57=False))
        result.update(smoke_seal_sha256=sha(terminal.out / 'smoke_seal.json'),
                      engineering_passed=True, method_success=False, phase='complete', index=4, total=4)
        return result
    except BaseException as problem:
        error = problem; raise
    finally:
        if data is not None and getattr(data['raw'], '_mmap', None) is not None:
            data['raw']._mmap.close()
        if error is not None:
            try:
                terminal.put('cost.json', dict(terminal.timings, elapsed_seconds=time.perf_counter() - tick))
            except Exception as secondary:
                terminal.secondary.append('cost: ' + repr(secondary))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('bank', 'bank-manifest', 'query-coord', 'palette', 'source-model', 'adapter',
                'checkpoint', 'checkpoint-sha256', 'out-dir'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--adapter-sha256', default=os.environ.get('PIC_ADAPTER_SHA256'))
    p.add_argument('--checkpoint-key', choices=('model', 'base_model'), required=True)
    p.add_argument('--strip-module-prefix', action=argparse.BooleanOptionalAction, required=True)
    p.add_argument('--map-full-raw', action='store_true', help='optional CPU chunk16384 nearest64 mapping, counted in120s')
    return p


def main(argv=None):
    a = parser().parse_args(argv); out = Path(a.out_dir).resolve()
    need(not out.exists(), 'fresh output required'); out.mkdir(parents=True)
    terminal = Terminal(out); timer = threading.Timer(INNER, terminal.expire); timer.daemon = True; timer.start()
    result, error = {}, None
    try:
        terminal.progress('identity_before_support_labels', 0, 4)
        result = execute(a, terminal); terminal.check()
    except BaseException as problem:
        error = problem
    finally:
        timer.cancel(); terminal.finish(result, error)
    return 2 if isinstance(error, TimeoutError) else 1 if error is not None or terminal.secondary else 0


if __name__ == '__main__':
    raise SystemExit(main())
