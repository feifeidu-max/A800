"""Transparent PIC-Sep inference adapter; native substitutes, no bitwise parity claim.

Only the pinned PIC_Sep.py AST is compiled: its eight top-level imports and sole
PIC_Sep registry decorator are removed. Learned classes/methods/loss calls stay
unchanged. No third-party packages are impersonated or inserted in sys.modules.
FPS fixes index 0 first and excludes selected indices; KNN breaks exact distance
ties by input index. Chamfer keeps official L2=sum, L1=half-sum conventions.
"""
import ast
from collections import namedtuple
from collections.abc import Mapping
import hashlib
import logging
from pathlib import Path
from types import ModuleType, SimpleNamespace
import numpy as np
import torch
from torch import nn

SOURCE_SHA256 = 'bff46688fc080e39e7704be44d62cfb1b5b2edf57e2c7e96072117962e559c16'
SOURCE_COMMIT = '86f2416a6c071d5023d984b6c9c8dc3a16e5341a'
KNN = namedtuple('KNN', 'dists idx knn')
IMPORTS = ('import torch', 'import torch.nn as nn',
           'from timm.models.layers import DropPath, trunc_normal_', 'import numpy as np',
           'from .build import MODELS', 'from utils.logger import *',
           'from pytorch3d.ops import sample_farthest_points, knn_points',
           'from extensions.chamfer_dist import ChamferDistanceL1, ChamferDistanceL2')


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def _cloud(x):
    require(torch.is_tensor(x) and x.ndim == 3 and x.shape[0] > 0 and x.shape[1] > 0
            and x.shape[2] == 3 and x.dtype in (torch.float32, torch.float64), 'finite float32/64 [B,N,3] required')
    require(torch.isfinite(x).all(), 'nonfinite point cloud')


def _pair(x, y):
    _cloud(x); _cloud(y)
    require(x.shape[0] == y.shape[0] and x.device == y.device and x.dtype == y.dtype, 'cloud batch/device/dtype mismatch')


def sample_farthest_points(points, lengths=None, K=50, random_start_point=False):
    """Scalar-K, unpadded FPS; deterministic start, unique indices, first-index ties."""
    _cloud(points)
    require(lengths is None and random_start_point is False, 'only unpadded deterministic FPS supported')
    require(type(K) is int and 1 <= K <= points.shape[1], 'FPS K must be integer in [1,N]')
    batch, count, _ = points.shape
    with torch.no_grad():
        indices = torch.empty((batch, K), dtype=torch.long, device=points.device)
        nearest = torch.full((batch, count), torch.inf, dtype=points.dtype, device=points.device)
        chosen = torch.zeros((batch, count), dtype=torch.bool, device=points.device)
        farthest = torch.zeros(batch, dtype=torch.long, device=points.device)
        rows = torch.arange(batch, device=points.device)
        for i in range(K):
            indices[:, i] = farthest
            chosen[rows, farthest] = True
            d2 = (points - points[rows, farthest][:, None]).square().sum(-1)
            nearest = torch.minimum(nearest, d2)
            farthest = nearest.masked_fill(chosen, -torch.inf).argmax(dim=1)
    sampled = points.gather(1, indices[:, :, None].expand(-1, -1, 3))
    return sampled, indices


native_fps = sample_farthest_points


def knn_points(p1, p2, lengths1=None, lengths2=None, norm=2, K=1,
               version=-1, return_nn=False, return_sorted=True):
    """Squared-L2 KNN tuple; stable order is distance then p2 input index."""
    _pair(p1, p2)
    require(lengths1 is None and lengths2 is None and norm == 2 and return_sorted is True,
            'only unpadded sorted squared-L2 KNN supported')
    require(version == -1 and type(K) is int and 1 <= K <= p2.shape[1], 'unsupported KNN version/K')
    distance = torch.cdist(p1, p2, p=2, compute_mode='donot_use_mm_for_euclid_dist').square()
    indices = torch.argsort(distance, dim=-1, stable=True)[..., :K]
    dists = distance.gather(2, indices)
    neighbors = None
    if return_nn:
        rows = torch.arange(p1.shape[0], device=p1.device)[:, None, None]
        neighbors = p2[rows, indices]
    return KNN(dists, indices, neighbors)


native_knn = knn_points


class DropPath(nn.Module):
    """Actual eval identity; stochastic-depth training is deliberately unsupported."""
    def __init__(self, drop_prob=0., scale_by_keep=True):
        super().__init__()
        require(0 <= drop_prob < 1 and scale_by_keep is True, 'DropPath configuration')
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.training:
            raise RuntimeError('native PIC adapter supports eval inference only')
        return x


trunc_normal_ = nn.init.trunc_normal_


def print_log(message, logger=None, level=logging.INFO):
    target = logger if isinstance(logger, logging.Logger) else logging.getLogger(logger or 'pic_context.adapter')
    target.log(level, message)


class _Chamfer(nn.Module):
    def __init__(self, ignore_zeros=False):
        super().__init__()
        self.ignore_zeros = bool(ignore_zeros)

    def distances(self, x, y):
        _pair(x, y)
        if x.shape[0] == 1 and self.ignore_zeros:
            # Preserve the official sum(coord)!=0 convention, including its limits.
            x = x[x.sum(dim=2).ne(0)].unsqueeze(0)
            y = y[y.sum(dim=2).ne(0)].unsqueeze(0)
            _pair(x, y)
        squared = torch.cdist(x, y, p=2, compute_mode='donot_use_mm_for_euclid_dist').square()
        return squared.min(dim=2).values, squared.min(dim=1).values


class ChamferDistanceL2(_Chamfer):
    def forward(self, xyz1, xyz2):
        d1, d2 = self.distances(xyz1, xyz2)
        return d1.mean() + d2.mean()  # Official L2 is a sum, never half-sum.


class ChamferDistanceL1(_Chamfer):
    def forward(self, xyz1, xyz2):
        d1, d2 = self.distances(xyz1, xyz2)
        return (d1.sqrt().mean() + d2.sqrt().mean()) / 2


def fixed_config():
    return SimpleNamespace(NAME='PIC_Sep', group_size=32, num_group=64, loss='cdl2',
        transformer_config=SimpleNamespace(trans_dim=384, encoder_dims=384, depth=12,
            drop_path_rate=.1, num_heads=6, decoder_depth=4, decoder_num_heads=6,
            mask_ratio=.7, mask_type='rand'))


def filtered_ast(text, filename='<pinned PIC_Sep>'):
    tree = ast.parse(text, filename=filename)
    imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    expected = [ast.parse(line).body[0] for line in IMPORTS]
    require([ast.dump(n) for n in imports] == [ast.dump(n) for n in expected], 'unexpected source imports')
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'PIC_Sep']
    decorator = ast.parse('@MODELS.register_module()\nclass PIC_Sep: pass').body[0].decorator_list[0]
    require(len(classes) == 1 and len(classes[0].decorator_list) == 1
            and ast.dump(classes[0].decorator_list[0]) == ast.dump(decorator), 'unexpected PIC registry decorator')
    classes[0].decorator_list = []
    tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    require(not any(isinstance(node, (ast.Import, ast.ImportFrom)) for node in ast.walk(tree)), 'nested imports forbidden')
    require(not any(isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.decorator_list
                    for node in ast.walk(tree)), 'unexpected decorators')
    return ast.fix_missing_locations(tree)


def load_source(source_path):
    """Verify bytes then compile only filtered source; no package/path import or weights."""
    raw = Path(source_path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SOURCE_SHA256, 'PIC_Sep source SHA256 mismatch')
    tree = filtered_ast(raw.decode('utf-8'), str(source_path))
    module = ModuleType('pic_context_native_source')
    module.__dict__.update(__file__=str(source_path), torch=torch, nn=nn, np=np,
        DropPath=DropPath, trunc_normal_=trunc_normal_, print_log=print_log,
        sample_farthest_points=sample_farthest_points, knn_points=knn_points,
        ChamferDistanceL1=ChamferDistanceL1, ChamferDistanceL2=ChamferDistanceL2)
    exec(compile(tree, str(source_path), 'exec'), module.__dict__)
    module.adapter_identity = dict(source_sha256=SOURCE_SHA256, source_commit=SOURCE_COMMIT,
        removed_imports=list(IMPORTS), removed_decorator='PIC_Sep.MODELS.register_module',
        substituted=('DropPath', 'trunc_normal_', 'print_log', 'sample_farthest_points',
                     'knn_points', 'ChamferDistanceL1', 'ChamferDistanceL2'), bitwise_extension_parity_claim=False)
    return module


def build_model(source_path, config=None):
    """Constructor only; config defaults to frozen YAML. No checkpoint or forward."""
    return load_source(source_path).PIC_Sep(fixed_config() if config is None else config)


def strict_load(model, checkpoint_path, *, expected_sha256, state_key, strip_module_prefix):
    """Separate opt-in call; caller must freeze actual container key after inspection."""
    require(state_key in ('model', 'base_model') and type(strip_module_prefix) is bool,
            'explicit inspected checkpoint key/prefix policy required')
    require(isinstance(expected_sha256, str) and len(expected_sha256) == 64
            and file_sha256(checkpoint_path) == expected_sha256, 'checkpoint SHA256 mismatch')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    require(isinstance(checkpoint, Mapping) and state_key in checkpoint
            and isinstance(checkpoint[state_key], Mapping), 'checkpoint state container mismatch')
    state = {}
    for key, value in checkpoint[state_key].items():
        require(isinstance(key, str) and torch.is_tensor(value), 'state must contain named tensors')
        name = key[7:] if strip_module_prefix and key.startswith('module.') else key
        require(name not in state, 'module-prefix key collision')
        state[name] = value
    require(file_sha256(checkpoint_path) == expected_sha256, 'checkpoint changed while loading')
    return model.load_state_dict(state, strict=True)
