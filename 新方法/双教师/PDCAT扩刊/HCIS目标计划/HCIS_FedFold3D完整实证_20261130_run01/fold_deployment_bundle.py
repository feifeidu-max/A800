#!/usr/bin/env python3
"""E7 cold-start export and independent CPU reload of the frozen SC200 k5/r1 bundle.

The deployment loader requires the separately distributed manifest SHA-256 and
an installed, pinned Pointcept runtime. It never loads the training checkpoint
or instantiates the old segmentation head.
"""
import argparse
import ast
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from typing import NamedTuple

import numpy as np
import torch
from torch import nn


HOME = Path('/chencen005/users/duqifei')
REPO = HOME / 'work2_recovery_20261118_v1/repo'
DATA = Path('/chencen005/server_management/datasets/public/ScanNet200')
REPLAY = HOME / 'HCIS_light_replay_20261130_run01'
ORIGINAL = REPLAY / 'evidence/query_bundle_01'
STUDENT_SNAPSHOT = REPLAY / 'result/student_model_only.pt'
CHECKPOINT = HOME / ('from_home/fewshot/HOP3D/exp/scannet200/'
                     'dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth')
CHECKPOINT_PIN = dict(bytes=725584745, sha256='9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65')
STUDENT_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
FOLD_REFERENCE_SHA = 'ac69203b49039f87462ce3a7ce8c9241a013308e1ac02a416deaaf362d51123e'
HEAD_SOURCE = 'pointcept/models/default.py'
BACKBONE_SOURCE = 'pointcept/models/point_transformer_v3/point_transformer_v3m1_base.py'
SOURCE_PINS = {
    HEAD_SOURCE: '1e3b44e4ffc9404e02cccd5999584ebac2997bd7e8a3574a48488d64fb90128b',
    BACKBONE_SOURCE: '226b5876367e1f7a4ae789bd3ad8c1e2fde4406d88d3e07e685274fec74c8b0b',
    'pointcept/models/builder.py': '3339c87664b9c7b01449181ad3710de93cf3f8a4e775707aedc009d1681cc405',
    'pointcept/models/__init__.py': '9e57d5cc0ea4b41db08a41eabcfdb9de2caa948d6d0ed5bf3a5b12eb4f36e13e',
}
CONFIG, READOUT, REGISTRATION = 'config_inference.py', 'readout.npz', 'sc200_regis_5_10.txt'
BACKBONE, FOLD, MANIFEST = 'backbone.pt', 'folded_head.npz', 'manifest.json'
PINS = {
    CONFIG: dict(bytes=3042, sha256='b13a3f4b4580af8d296c9a282b87ae241f605939ff7ee5bcb4e0382a6ace2b06'),
    READOUT: dict(bytes=123076, sha256='5f47cc5134a332266529fa311ce70637168fd22ac6ff964b41ffcbd7300798e5'),
    REGISTRATION: dict(bytes=4965, sha256='b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945'),
}
DIM, BASE, NOVEL = 256, 12, 45
CLASSES, SEED = BASE + NOVEL, 20261130
HEAD_SHAPES = {'project': (DIM, CLASSES), 'pos': (CLASSES,), 'neg': (CLASSES,)}
REMOVED = {
    'base_proto': (BASE, DIM), 'novel_proto': (NOVEL, DIM),
    **{f'{head}.{i}.weight': shape for head in ('classifier', 'classifier_n')
       for i, shape in ((0, (DIM, DIM)), (2, (DIM, DIM)), (4, (1, DIM)))},
}
PROTOCOL = dict(dataset='sc200', k_shot=5, registration=1, base_classes=BASE,
                novel_classes=NOVEL, feature_dim=DIM, inference_seed=20261106)
SCHEMA = 'hcis_fedfold_e7_cold_start_v1'
HISTORICAL_STUDENT = {
    'bytes': 241830614, 'sha256': 'a8f7cb023c1e85aec0277f9bb752e246c74f6d964efeb790ecb333468147e116',
    'parameters': 60412928, 'evidence_sha256': '405d44f843ff5ba37a19c6839279ef215b1db71989851e88e5c4a78054010517',
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')


def sha(buffer):
    return hashlib.sha256(buffer).hexdigest()


def stream_sha(handle):
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
        digest.update(block)
    return digest.hexdigest()


def identity(path):
    with path.open('rb') as handle:
        return dict(bytes=os.fstat(handle.fileno()).st_size, sha256=stream_sha(handle))


def write_json(path, obj):
    with path.open('x', encoding='utf-8', newline='\n') as out:
        json.dump(obj, out, indent=2, allow_nan=False)
        out.write('\n')


def tensor_bytes(value):
    return memoryview(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())


def tensor_record(value):
    return dict(shape=list(value.shape), dtype=str(value.dtype), numel=value.numel(),
                tensor_bytes=value.numel() * value.element_size(), sha256=sha(tensor_bytes(value)))


def state_record(state):
    layout = [[key, str(value.dtype), list(value.shape)] for key, value in sorted(state.items())]
    digest = hashlib.sha256()
    for row in layout:
        # Same per-tensor metadata and byte order as FrozenExtractor.sha256_model().
        digest.update(sha(canonical(row)).encode('ascii'))
        digest.update(tensor_bytes(state[row[0]]))
    return dict(keys=len(layout), numel=sum(t.numel() for t in state.values()),
                tensor_bytes=sum(t.numel() * t.element_size() for t in state.values()),
                keys_sha256=sha(canonical([row[0] for row in layout])),
                keys_shapes_dtypes_sha256=sha(canonical(layout)), state_sha256=digest.hexdigest())


def check_layout(state, module):
    target = module.state_dict()
    require(state.keys() == target.keys() and all(isinstance(t, torch.Tensor) and t.device.type == 'cpu' and
            t.shape == target[k].shape and t.dtype == target[k].dtype for k, t in state.items()),
            'state keys, device, shapes or dtypes do not match the installed model')


def counts(module):
    params, buffers = dict(module.named_parameters()), dict(module.named_buffers())
    persisted = module.state_dict().keys()
    buffers = {k: t for k, t in buffers.items() if k in persisted}
    return dict(parameter_tensors=len(params), parameters=sum(t.numel() for t in params.values()),
                buffer_tensors=len(buffers), buffer_elements=sum(t.numel() for t in buffers.values()))


def model_config(path):
    # The sealed recipe is literal-only; no config execution or dataset constructor.
    values = {}
    for assignment in ast.parse(path.read_text(encoding='utf-8')).body:
        require(isinstance(assignment, ast.Assign) and len(assignment.targets) == 1 and
                isinstance(assignment.targets[0], ast.Name), 'expected a literal frozen recipe')
        values[assignment.targets[0].id] = ast.literal_eval(assignment.value)
    cfg = values['model']
    require((cfg['type'], cfg['backbone']['type'], cfg['backbone_out_channels'], cfg['num_base_classes'],
             cfg['num_novel_classes'], values['k_shot'], values['regis_train_list']) ==
            ('RegisTrainSegmentor', 'PT-v3m1', DIM, BASE, NOVEL, 5, ['regis1']), 'wrong frozen recipe')
    return cfg


def make_model(cfg, repo, backbone_only):
    repo = Path(repo).resolve(strict=True)
    for name, expected in SOURCE_PINS.items():
        require(identity(repo / name)['sha256'] == expected, f'unexpected installed runtime source: {name}')
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from pointcept.models import build_model

    model = build_model(cfg['backbone'] if backbone_only else cfg)
    require(Path(inspect.getfile(type(model))).resolve() == repo / (BACKBONE_SOURCE if backbone_only else HEAD_SOURCE),
            'Pointcept class resolved outside the pinned source')
    return model.eval().requires_grad_(False)


def read_weights(path, expected):
    # Hash and deserialize the same opened file; no unrestricted pickle loading.
    with path.open('rb') as handle:
        require(os.fstat(handle.fileno()).st_size == expected['bytes'] and stream_sha(handle) == expected['sha256'],
                f'wrong serialized weights: {path.name}')
        handle.seek(0)
        return torch.load(handle, map_location='cpu', weights_only=True)


def decision(path):
    with np.load(path, allow_pickle=False) as z:
        require(set(z.files) == {'weight', 'temperature', 'alpha', 'vocabulary', 'checkpoint_sha256'} and
                len(z.files) == 5, 'wrong decision package keys')
        w, t, a, names = (z[k] for k in ('weight', 'temperature', 'alpha', 'vocabulary'))
        require(w.shape == (DIM, CLASSES) and w.dtype == np.float64 and np.isfinite(w).all() and
                t.shape == a.shape == () and t.dtype == a.dtype == np.float64 and
                (float(t), float(a)) == (0.06221638386260307, 0.4) and names.shape == (CLASSES,) and
                names.dtype.kind == 'U' and len(set(names.tolist())) == CLASSES and
                z['checkpoint_sha256'].shape == () and str(z['checkpoint_sha256']) == CHECKPOINT_PIN['sha256'],
                'wrong decision values or source identity')
    return torch.from_numpy(w), float(t), float(a), names.tolist()


class PackedFoldedHead(nn.Module):
    """A directly loaded head implementing the fold_probe_pool forward contract."""

    def __init__(self, head, readout):
        super().__init__()
        for name in HEAD_SHAPES:
            self.register_buffer(name, head[name], persistent=False)
        self.register_buffer('readout', readout, persistent=False)
        self.register_buffer('combined', torch.cat((self.project, readout), dim=1), persistent=False)

    def forward(self, x, stream=False):
        raw = x.float().double() @ (self.combined if stream else self.project)
        a = raw[:, :CLASSES]
        z = (a.clamp_min(0) * self.pos + (-a).clamp_min(0) * self.neg).float()
        return z, raw[:, CLASSES:] if stream else None


class Deployment(NamedTuple):
    backbone: nn.Module
    head: PackedFoldedHead
    temperature: float
    alpha: float
    class_names: list
    config_path: Path
    registration_path: Path


@torch.no_grad()
def load_bundle(directory, manifest_sha256, repo=REPO):
    """Restore the CPU backbone and folded+SGCA head from a pinned payload."""
    directory = Path(directory).resolve(strict=True)
    paths = {name: directory / name for name in (MANIFEST, BACKBONE, FOLD, *PINS)}
    require(all(p.is_file() and not p.is_symlink() for p in paths.values()), 'missing or symlinked bundle member')
    payload = paths[MANIFEST].read_bytes()
    require(sha(payload) == manifest_sha256, 'manifest SHA-256 mismatch')
    doc = json.loads(payload)
    files = doc['files']
    require(doc['schema'] == SCHEMA and doc['protocol'] == PROTOCOL and doc['source_state_sha256'] == STUDENT_SHA and
            set(files) == {BACKBONE, FOLD, *PINS}, 'wrong bundle schema or source model')
    for name in (FOLD, *PINS):
        require(identity(paths[name]) == files[name] and (name not in PINS or files[name] == PINS[name]),
                f'wrong payload file: {name}')
    w, t, a, names = decision(paths[READOUT])
    with np.load(paths[FOLD], allow_pickle=False) as z:
        require(set(z.files) == set(HEAD_SHAPES) and len(z.files) == len(HEAD_SHAPES), 'wrong folded-head keys')
        head = {}
        for key, shape in HEAD_SHAPES.items():
            raw = z[key]
            require(raw.shape == shape and raw.dtype == np.float64 and np.isfinite(raw).all(),
                    f'invalid folded tensor: {key}')
            head[key] = torch.from_numpy(raw)
    require({k: tensor_record(v) for k, v in head.items()} == doc['folded_tensors'], 'folded tensor identity mismatch')
    backbone = make_model(model_config(paths[CONFIG]), repo, backbone_only=True)
    packed = read_weights(paths[BACKBONE], files[BACKBONE])
    require(isinstance(packed, dict) and set(packed) == {'state_dict'}, 'wrong backbone container keys')
    state = packed['state_dict']
    check_layout(state, backbone)
    require(state_record(state) == doc['backbone_state'] and counts(backbone) == doc['backbone_counts'],
            'wrong backbone state or parameter counts')
    backbone.load_state_dict(state, strict=True)
    require(state_record(backbone.state_dict()) == doc['backbone_state'], 'strict load changed backbone tensors')
    return Deployment(backbone, PackedFoldedHead(head, w).eval(), t, a, names, paths[CONFIG], paths[REGISTRATION])


def offline_boundary():
    require(sys.flags.isolated and sys.flags.dont_write_bytecode, 'invoke with python -I -B')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized(), 'CPU-only run required')
    original, namespace = os.environ.get('HCIS_ORIGINAL_NETNS'), os.readlink('/proc/self/ns/net')
    interfaces = sorted(name for _, name in socket.if_nameindex())
    routes = len(Path('/proc/net/route').read_text(encoding='ascii').splitlines()[1:])
    require(original and original != namespace and set(interfaces) <= {'lo', 'tunl0'} and routes == 0,
            'enter a fresh disconnected network namespace')
    torch.set_num_threads(2)
    return dict(pid=os.getpid(), netns=namespace, parent_ssh_netns=original, interfaces=interfaces,
                ipv4_route_entries=routes, cuda_initialized=False)


def audit_inputs(allowed_arrays, verify_only=False):
    allowed_arrays = {Path(p).resolve() for p in allowed_arrays}
    opened = set()

    def audit(event, args):
        if event != 'open' or not args or not isinstance(args[0], (str, bytes)):
            return
        name = Path(os.fsdecode(args[0]))
        path = name.absolute()
        if str(path).startswith(str(DATA) + '/'):
            require(not verify_only and path == DATA / REGISTRATION, 'dataset access is forbidden')
        if name.suffix in {'.npy', '.npz', '.pt', '.pth', '.ckpt'}:
            path = path.resolve()
            require(path in allowed_arrays, f'undeclared tensor I/O: {name}')
            opened.add(path.name)
    sys.addaudithook(audit)
    return opened


def synthetic_features():
    gen = torch.Generator(device='cpu').manual_seed(SEED)
    probe = torch.randn(512, DIM, generator=gen) * torch.tensor([0.125, 0.5, 1.0, 2.0]).repeat_interleave(128)[:, None]
    return torch.cat((torch.zeros(1, DIM), probe, -probe))


def outputs(head, x, w, t, alpha):
    logits, scores = head.forward(x, stream=True)
    plain, _ = head.forward(x)
    require(torch.allclose(logits, plain, atol=1e-6, rtol=1e-6), 'plain/stream source logits differ')
    require(torch.allclose(scores, x.double() @ w, atol=1e-12, rtol=0), 'fused/standalone readout differs')
    # Two synthetic fragments per point, excluding the zero row used for the head-only probe.
    p0 = torch.softmax(logits[1:], dim=1).reshape(-1, 2, CLASSES).sum(1)
    p0 /= p0.sum(1, keepdim=True)
    mean_score = scores[1:].reshape(-1, 2, CLASSES).mean(1)
    require(bool((mean_score != 0).any(1).all()), 'degenerate synthetic streaming row')
    p = (1 - alpha) * p0.double() + alpha * torch.softmax(mean_score / t, dim=1)
    return dict(logits=logits, readout_scores=scores, source_prob=p0,
                mixed_prob=(p / p.sum(1, keepdim=True)).float())


def parity(model, fold, x, w, t, alpha, result):
    b, n, bg = model.orthogonal_decompose(x, model.base_proto, model.novel_proto)
    base = model.classifier(b.reshape(-1, DIM)).reshape(len(x), BASE)
    novel = model.classifier_n(torch.cat((bg, n), dim=1).reshape(-1, DIM)).reshape(len(x), NOVEL + 1)[:, 1:]
    native = torch.cat((base, novel), dim=1)
    p0 = torch.softmax(native[1:], dim=1).reshape(-1, 2, CLASSES).sum(1)
    p0 /= p0.sum(1, keepdim=True)
    ref_scores = x.double() @ w
    mean_feature = x[1:].double().reshape(-1, 2, DIM).mean(1)
    p = (1 - alpha) * p0.double() + alpha * torch.softmax((mean_feature @ w) / t, dim=1)
    ref = dict(logits=native, readout_scores=ref_scores, source_prob=p0,
               mixed_prob=(p / p.sum(1, keepdim=True)).float())
    errors = {}
    for key, value in result.items():
        delta = (value - ref[key]).double().abs()
        atol, rtol = (1e-12, 0.0) if key == 'readout_scores' else (2e-5, 2e-6)
        require(torch.allclose(value, ref[key], atol=atol, rtol=rtol), f'CPU native parity exceeds tolerance: {key}')
        errors[key] = dict(max_abs=float(delta.max()), mean_abs=float(delta.mean()), atol=atol, rtol=rtol)
        if key != 'readout_scores':
            errors[key]['argmax_disagreements'] = int((value.argmax(1) != ref[key].argmax(1)).sum())
            require(not errors[key]['argmax_disagreements'], f'CPU argmax mismatch: {key}')
    coeff = x.double() @ fold.project
    require(bool(((coeff > 0).any(0) & (coeff < 0).any(0)).all()), 'not all signed class responses exercised')
    return dict(seed=SEED, synthetic_feature_rows=len(x), synthetic_two_fragment_points=(len(x) - 1) // 2,
                zero_row_head_only=True, classes_exercised_with_both_signs=CLASSES, comparisons=errors)


def output_hashes(result):
    return {k: tensor_record(v) for k, v in result.items()}


@torch.no_grad()
def verify(bundle, manifest_sha):
    boundary = offline_boundary()
    opened = audit_inputs([bundle / f for f in (BACKBONE, FOLD, READOUT)], verify_only=True)
    d = load_bundle(bundle, manifest_sha)
    doc = json.loads((bundle / MANIFEST).read_bytes())
    measured = output_hashes(outputs(d.head, synthetic_features(), d.head.readout, d.temperature, d.alpha))
    require(measured == doc['cpu_output_fingerprints'], 'fresh-process synthetic outputs not bit-identical')
    require(opened == {BACKBONE, FOLD, READOUT} and not torch.cuda.is_initialized(), 'unexpected reload I/O or device')
    return dict(**boundary, status='strictly_reloaded', original_checkpoint_opened=False,
                bit_exact_cpu_outputs=True, output_fingerprints=measured, tensor_files_opened=sorted(opened),
                backbone_type=type(d.backbone).__name__, torch=str(torch.__version__), python=sys.version.split()[0])


@torch.no_grad()
def build(workdir, fold_reference):
    boundary = offline_boundary()
    workdir = workdir.resolve(strict=True)
    require(workdir.parent == HOME and workdir.name.startswith('HCIS_fedfold3d_e7_cold_') and
            workdir.stat().st_uid == os.getuid(), 'use an independent owner-only E7 workdir')
    bundle = workdir / 'bundle'
    require(not (workdir / 'e7_fold_deployment_bundle.json').exists(), 'refusing to overwrite evidence')
    bundle.mkdir(mode=0o700)
    audit_inputs([CHECKPOINT, STUDENT_SNAPSHOT, ORIGINAL / READOUT, *(bundle / f for f in (BACKBONE, FOLD, READOUT))])
    for name, expected in PINS.items():
        path = (DATA if name == REGISTRATION else ORIGINAL) / name
        data = path.read_bytes()
        require(dict(bytes=len(data), sha256=sha(data)) == expected, f'frozen asset changed: {name}')
        with (bundle / name).open('xb') as out:
            out.write(data)

    require(identity(CHECKPOINT) == CHECKPOINT_PIN, 'original training checkpoint bytes changed')
    # The trainer archive includes a Counter not accepted by this weights-only
    # loader. Use the pinned full student export and prove exact state identity.
    source = read_weights(STUDENT_SNAPSHOT, HISTORICAL_STUDENT)
    require(isinstance(source, dict) and set(source) == {'state_dict'}, 'wrong source student container keys')
    state = source['state_dict']
    student = make_model(model_config(bundle / CONFIG), REPO, backbone_only=False)
    check_layout(state, student)
    student.load_state_dict(state, strict=True)
    native = state_record(student.state_dict())
    require(native['state_sha256'] == STUDENT_SHA, 'restored full model state not frozen reference')
    del source
    kept = {k[len('backbone.'):]: v for k, v in state.items() if k.startswith('backbone.')}
    dropped = {k: v for k, v in state.items() if not k.startswith('backbone.')}
    require(dropped.keys() == REMOVED.keys() and all(tuple(v.shape) == REMOVED[k] and v.dtype == torch.float32
            for k, v in dropped.items()), 'unexpected checkpoint tensors outside the backbone')
    thin = state_record(student.backbone.state_dict())
    old_counts, new_counts = counts(student), counts(student.backbone)
    require(thin == state_record(kept) and old_counts['parameters'] == HISTORICAL_STUDENT['parameters'] and
            old_counts['parameters'] - new_counts['parameters'] == sum(t.numel() for t in dropped.values()),
            'backbone subset or original parameter counts differ')
    removed = {k: tensor_record(v) for k, v in dropped.items()}
    del state, kept, dropped

    require(identity(fold_reference)['sha256'] == FOLD_REFERENCE_SHA, 'wrong pinned fold implementation')
    spec = importlib.util.spec_from_file_location('hcis_e7_fold_reference', fold_reference)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    w, t, a, names = decision(bundle / READOUT)
    fold = ref.FoldedHead(student, w)
    head = {name: getattr(fold, name).contiguous() for name in HEAD_SHAPES}
    for key, v in head.items():
        require(v.shape == HEAD_SHAPES[key] and v.dtype == torch.float64 and bool(torch.isfinite(v).all()),
                f'unexpected folded shape/dtype/value: {key}')
    x = synthetic_features()
    result = outputs(fold, x, w, t, a)
    checks = parity(student, fold, x, w, t, a, result)
    require(output_hashes(result) == output_hashes(outputs(PackedFoldedHead(head, w), x, w, t, a)),
            'deployment head diverges from the pinned FoldedHead')

    with (bundle / BACKBONE).open('xb') as handle:
        torch.save({'state_dict': dict(student.backbone.state_dict())}, handle)
    with (bundle / FOLD).open('xb') as handle:
        np.savez(handle, **{key: v.numpy() for key, v in head.items()})
    manifest = dict(schema=SCHEMA, protocol=PROTOCOL, source_state_sha256=STUDENT_SHA,
                    files={k: identity(bundle / k) for k in (BACKBONE, FOLD, *PINS)},
                    backbone_state=thin, backbone_counts=new_counts,
                    folded_tensors={k: tensor_record(v) for k, v in head.items()},
                    cpu_output_fingerprints=output_hashes(result))
    write_json(bundle / MANIFEST, manifest)
    m = identity(bundle / MANIFEST)
    del student, fold, head, result
    child = subprocess.run([sys.executable, '-I', '-B', str(Path(__file__).resolve()), 'verify',
                            '--bundle', str(bundle), '--manifest-sha256', m['sha256']],
                           check=True, stdout=subprocess.PIPE, encoding='utf-8', timeout=120)
    # Pointcept dependencies may log their initialization before the JSON result.
    reload = json.loads(child.stdout.strip().splitlines()[-1])
    require(reload['pid'] != boundary['pid'] and reload['netns'] == boundary['netns'] and
            reload['bit_exact_cpu_outputs'] and not torch.cuda.is_initialized(), 'reload process evidence mismatch')
    files = dict(manifest['files'], **{MANIFEST: m})
    same_scope_total = sum(record['bytes'] for record in manifest['files'].values())
    baseline = HISTORICAL_STUDENT['bytes'] + sum(v['bytes'] for v in PINS.values())
    evidence = dict(
        schema=SCHEMA, status='serialized_and_reloaded_on_cpu', protocol=PROTOCOL,
        bundle_dir=str(bundle), files=files, script_sha256=identity(Path(__file__))['sha256'],
        source=dict(training_checkpoint_file=CHECKPOINT_PIN, training_checkpoint_deserialized=False,
                    pinned_student_snapshot=dict(path=str(STUDENT_SNAPSHOT), **HISTORICAL_STUDENT),
                    weights_only_map_location='cpu', student_state=native, student_counts=old_counts,
                    pointcept_source_pins=SOURCE_PINS, folded_reference_sha256=FOLD_REFERENCE_SHA),
        backbone=dict(state=thin, counts=new_counts, removed_source_tensors=removed),
        folded_tensors=manifest['folded_tensors'],
        readout=dict(shape=list(w.shape), dtype=str(w.dtype), weight_tensor_bytes=w.numel() * w.element_size(),
                     temperature=t, alpha=a, class_count=len(names), unchanged_hot_update_bytes=files[READOUT]['bytes']),
        byte_ledger=dict(historical_student_only=HISTORICAL_STUDENT, historical_cold_start_bytes=baseline,
                         folded_model_only_bytes=files[BACKBONE]['bytes'] + files[FOLD]['bytes'],
                         folded_cold_start_bytes_without_manifest=same_scope_total,
                         saved_bytes_at_same_scope=baseline - same_scope_total,
                         folded_total_with_manifest_bytes=same_scope_total + m['bytes'],
                         scope='sum of actual component file bytes; excludes installed runtime, framing and transport'),
        builder=boundary, independent_reload=reload, cpu_parity=checks,
        inference_scope=dict(network_isolated_cpu_reload=True, backbone_forward_run=False, gpu_run=False,
                             query_geometry_read=False, query_labels_read=False, query_features_read=False,
                             int8=False, cross_domain=False, registration_is_trial_identity_only=True,
                             historical_312_gpu_run_loaded_this_bundle=False,
                             historical_312_fold_source='fold_sc200_pool.py used fold_probe_pool.setup and '
                                                        'built FoldedHead in memory from the original checkpoint'),
    )
    report = workdir / 'e7_fold_deployment_bundle.json'
    write_json(report, evidence)
    print(json.dumps(dict(report=str(report), report_sha256=identity(report)['sha256'],
                          manifest_sha256=m['sha256'], bytes=evidence['byte_ledger']), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    export = modes.add_parser('build')
    export.add_argument('--workdir', type=Path, required=True)
    export.add_argument('--fold-reference', type=Path, required=True)
    reload = modes.add_parser('verify')
    reload.add_argument('--bundle', type=Path, required=True)
    reload.add_argument('--manifest-sha256', required=True)
    args = parser.parse_args()
    if args.mode == 'build':
        build(args.workdir, args.fold_reference.resolve(strict=True))
    else:
        print(json.dumps(verify(args.bundle.resolve(strict=True), args.manifest_sha256), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
