"""Live, frozen HOP3D Phase1 integration; no datasets or labels are accepted.

Importing this module does not import Pointcept, touch CUDA, or load weights.
Call activate_repository(trusted_hop3d_root) before constructing FrozenSource.
Only the user-audited, SHA256-pinned Phase1 checkpoint is deserialized on CPU.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

SOURCE_WEIGHT_SHA256 = '4cea217dd2059556dbd60c7caa840734544250a0c3e91cb9ecb9daf29e30ec2d'
SOURCE_CONFIG_SHA256 = 'd8ce104eb36b6b7f0400ccf0fdca9163508fe1c4507ef1400ed37f18bb018549'
MODEL_INPUT_KEYS = frozenset(('coord', 'grid_coord', 'feat', 'offset'))
SOURCE_BASE_NAMES = ('refrigerator', 'desk', 'curtain', 'bookshelf', 'bed',
                     'table', 'window', 'cabinet', 'door', 'chair', 'floor', 'wall')
DEFAULT_MEMORY_FRACTION = 0.35
_repository = None


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def activate_repository(root):
    """Select the installed/user-owned repo, never a downloaded snapshot folder."""
    global _repository
    root = Path(root).resolve()
    if not (root / 'pointcept/models/default.py').is_file():
        raise ValueError('Expected the live HOP3D repository root')
    for name, module in list(sys.modules.items()):
        if name == 'pointcept' or name.startswith('pointcept.'):
            location = getattr(module, '__file__', None)
            if location and root not in Path(location).resolve().parents:
                raise RuntimeError('Pointcept was already imported from a different repository')
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    _repository = root
    return root


@contextmanager
def repository_context():
    if _repository is None:
        raise RuntimeError('Call activate_repository(root) first')
    previous = Path.cwd()
    os.chdir(str(_repository))
    try:
        yield _repository
    finally:
        os.chdir(str(previous))


def load_live_config(path):
    """Resolve inheritance in the trusted live repository; do not import snapshots."""
    path = Path(path).resolve()
    with repository_context():
        from pointcept.utils.config import Config
        return Config.fromfile(str(path), import_custom_modules=False)


def module_state_sha256(module):
    """Hash every parameter AND buffer, including nonpersistent running buffers."""
    digest = hashlib.sha256()
    for kind, values in (('parameter', module.named_parameters()),
                         ('buffer', module.named_buffers())):
        for name, tensor in sorted(values, key=lambda item: item[0]):
            value = tensor.detach().cpu().contiguous()
            header = json.dumps([kind, name, str(value.dtype), list(value.shape)],
                                separators=(',', ':')).encode('utf-8')
            digest.update(len(header).to_bytes(8, 'little'))
            digest.update(header)
            # View bytes also supports scalars and bfloat16, without casting state.
            import torch
            digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def _seeded_rng(seed, device):
    """Use only the selected CUDA device and restore caller RNG states on exit."""
    import torch
    py_state, np_state = random.getstate(), np.random.get_state()
    devices = [0] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices, enabled=True):
        try:
            random.seed(seed)
            np.random.seed(seed % (2**32))
            # torch.manual_seed seeds all visible devices; use the CPU generator
            # and the explicitly selected current CUDA device instead.
            torch.random.default_generator.manual_seed(seed)
            if device.type == 'cuda':
                with torch.cuda.device(0):
                    torch.cuda.manual_seed(seed)
            yield
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)


def validate_model_input(model_input):
    if not isinstance(model_input, Mapping) or set(model_input) != MODEL_INPUT_KEYS:
        raise ValueError('Model input must contain ONLY coord/grid_coord/feat/offset; no labels')
    if any(not isinstance(value, np.ndarray) for value in model_input.values()):
        raise TypeError('The model boundary accepts NumPy arrays only')
    n = len(model_input['coord'])
    expected = {'coord': ((n, 3), np.dtype('float32')),
                'grid_coord': ((n, 3), np.dtype('int64')),
                'feat': ((n, 6), np.dtype('float32')),
                'offset': ((1,), np.dtype('int64'))}
    if n == 0:
        raise ValueError('Empty fragment')
    for key, (shape, dtype) in expected.items():
        value = model_input[key]
        if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
            raise ValueError('Invalid model input shape, dtype or values: ' + key)
    if int(model_input['offset'][0]) != n or np.any(model_input['grid_coord'] < 0):
        raise ValueError('Expected one complete fragment and nonnegative voxel coordinates')
    return n


class FrozenSource:
    """One strictly loaded Phase1 model; infer returns same-forward detached tensors.

    CUDA is restricted to logical cuda:0 with CUDA_VISIBLE_DEVICES exactly '7'.
    The memory cap is set before model allocation. CPU mode exists for integration
    testing; the real sparse/flash backbone still requires the recorded GPU env.
    """
    def __init__(self, config, weight, seed=20261106, device='cuda:0', *,
                 memory_fraction=DEFAULT_MEMORY_FRACTION):
        import torch
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
            raise ValueError('seed must be an integer in [0, 2**63)')
        self.seed = seed
        self.device = torch.device(device)
        if self.device.type == 'cuda':
            if self.device.index != 0 or os.environ.get('CUDA_VISIBLE_DEVICES') != '7':
                raise RuntimeError('Only cuda:0 with CUDA_VISIBLE_DEVICES=7 is authorized')
            if not 0 < memory_fraction <= DEFAULT_MEMORY_FRACTION:
                raise ValueError('GPU memory fraction must be in (0, 0.35]')
        elif self.device != torch.device('cpu'):
            raise ValueError('Only cpu or explicit cuda:0 is supported')
        self.config_path, self.weight_path = Path(config).resolve(), Path(weight).resolve()
        config_hash = file_sha256(self.config_path)
        before_stat = self.weight_path.stat()
        weight_hash = file_sha256(self.weight_path)
        if config_hash != SOURCE_CONFIG_SHA256 or weight_hash != SOURCE_WEIGHT_SHA256:
            raise ValueError('Source config/checkpoint differs from the audited Phase1 files')
        self.cfg = load_live_config(self.config_path)
        model_cfg = self.cfg.model
        if (model_cfg.type != 'OrthoProtoSegmentorBase' or model_cfg.num_classes != 12
                or model_cfg.backbone_out_channels != 256 or model_cfg.backbone.in_channels != 6
                or tuple(self.cfg.data.names) != SOURCE_BASE_NAMES):
            raise ValueError('Source model architecture or class order differs from the audited source')
        if self.device.type == 'cuda':
            torch.cuda.set_device(0)
            torch.cuda.set_per_process_memory_fraction(float(memory_fraction), device=0)
        with repository_context(), _seeded_rng(self.seed, torch.device('cpu')):
            from pointcept.models import build_model
            # The pinned source uses the registered OrthoProtoSegmentorBase;
            # no trainer, Phase2 extensions, custom imports or data loaders run.
            self.model = build_model(model_cfg)
        # This is explicitly the user's audited local checkpoint. Old OneCycleLR
        # optimizer state requires ordinary pickle loading, ALWAYS map to CPU.
        checkpoint = torch.load(str(self.weight_path), map_location='cpu',
                                weights_only=False, mmap=True)
        state = checkpoint.get('state_dict') if isinstance(checkpoint, Mapping) else None
        if not isinstance(state, Mapping):
            raise ValueError('Expected the audited checkpoint state_dict')
        clean = {}
        for original_key, value in state.items():
            key = original_key
            while key.startswith('module.'):
                key = key[len('module.'):]
            if key in clean or not isinstance(value, torch.Tensor) or value.device.type != 'cpu':
                raise ValueError('Invalid, duplicate, or non-CPU checkpoint state')
            clean[key] = value
        self.model.load_state_dict(clean, strict=True)
        after_stat = self.weight_path.stat()
        if (before_stat.st_size, before_stat.st_mtime_ns) != (after_stat.st_size, after_stat.st_mtime_ns):
            raise RuntimeError('Checkpoint changed during hash/load')
        del clean, state, checkpoint
        self.model.requires_grad_(False).eval()
        for buffer in self.model.buffers():
            if buffer.is_floating_point() or buffer.is_complex():
                buffer.requires_grad_(False)
        cpu_state_hash = module_state_sha256(self.model)
        self.model.to(self.device).eval()
        self.initial_state_sha256 = self.state_hash()
        self.initial_backbone_sha256 = self.backbone_hash()
        if self.initial_state_sha256 != cpu_state_hash:
            raise RuntimeError('Source state changed while moving to its execution device')
        self.metadata = dict(config_path=str(self.config_path), weight_path=str(self.weight_path),
            config_sha256=config_hash, weight_sha256=weight_hash, strict_load=True,
            checkpoint_load_device='cpu', checkpoint_trust='user-audited exact SHA256',
            device=str(self.device), seed=self.seed, memory_fraction=float(memory_fraction),
            rng_policy='reset seed per fragment in fork_rng; restore caller CPU/CUDA0/NumPy/Python states',
            state_sha256=self.initial_state_sha256, backbone_sha256=self.initial_backbone_sha256)
        self.assert_frozen(check_hash=False)

    def state_hash(self):
        return module_state_sha256(self.model)

    def backbone_hash(self):
        return module_state_sha256(self.model.backbone)

    def assert_frozen(self, check_hash=True):
        if any(module.training for module in self.model.modules()):
            raise RuntimeError('Every source submodule must remain in eval mode')
        if any(p.requires_grad or p.grad is not None for p in self.model.parameters()):
            raise RuntimeError('Source parameters must remain frozen and gradient-free')
        if any(b.requires_grad for b in self.model.buffers()):
            raise RuntimeError('Source buffers must not require gradients')
        if check_hash and (self.state_hash() != self.initial_state_sha256
                           or self.backbone_hash() != self.initial_backbone_sha256):
            raise RuntimeError('Frozen source parameter/buffer hash changed')
        return True

    def infer_fragment(self, model_input):
        import torch
        n = validate_model_input(model_input)
        self.assert_frozen(check_hash=False)
        # Copy even on CPU: a model must never mutate the caller's NumPy arrays.
        inputs = {key: torch.from_numpy(np.ascontiguousarray(value).copy()).to(self.device)
                  for key, value in model_input.items()}
        captured = []
        def capture_backbone(module, args, output):
            feature = output if isinstance(output, torch.Tensor) else output.feat
            captured.append(feature.detach())
        hook = self.model.backbone.register_forward_hook(capture_backbone)
        try:
            with _seeded_rng(self.seed, self.device), torch.no_grad(), torch.autocast(
                    device_type=self.device.type, enabled=False):
                output = self.model(inputs)
        finally:
            hook.remove()
        if len(captured) != 1 or not isinstance(output, Mapping) or 'seg_logits' not in output:
            raise RuntimeError('Expected one backbone call and one source logits result')
        features, logits = captured[0], output['seg_logits'].detach()
        for name, tensor, shape in (('features', features, (n, 256)), ('base_logits', logits, (n, 12))):
            if tuple(tensor.shape) != shape or tensor.device != self.device or not torch.isfinite(tensor).all().item():
                raise RuntimeError('Invalid same-forward ' + name)
        self.assert_frozen(check_hash=False)
        return {'features': features.detach(), 'base_logits': logits}

    def make_head(self, seed=None):
        """Create an independent expanded head; source model state is never shared."""
        path = Path(__file__).with_name('novel_head.py')
        spec = importlib.util.spec_from_file_location('_cross_domain_live_novel_head', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.CrossDomainHead(self.model.base_proto, self.model.classifier,
                                      seed=self.seed if seed is None else seed)
