"""Target-data information boundary; model/training code is intentionally absent.

Query/unlabelled loading opens geometry only. Support loading is bound to one
compiled registration manifest and returns only its current novel class mask.
"""
from __future__ import annotations
import importlib.util
from pathlib import Path, PurePosixPath
import re

import numpy as np

_spec = importlib.util.spec_from_file_location('cross_domain_protocol', Path(__file__).with_name('protocol.py'))
_protocol = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_protocol)
ProtocolError = _protocol.ProtocolError


class TargetDataBoundary:
    def __init__(self, root, protocol, registration, train_scenes, val_scenes):
        self.root = Path(root).resolve()
        self.protocol = protocol
        self.registration = registration
        self.train = set(train_scenes)
        self.val = set(val_scenes)
        if self.train & self.val:
            raise ProtocolError('Target train/val parent-scene overlap')
        if registration['protocol_sha256'] != protocol['protocol_sha256']:
            raise ProtocolError('Registration/protocol mismatch')
        if registration['shot'] not in (1, 5) or registration['trial'] not in range(1, 6):
            raise ProtocolError('Invalid shot/trial')
        self.entries = {}
        for item in registration['entries']:
            if item['shot'] != registration['shot'] or item['trial'] != registration['trial']:
                raise ProtocolError('Mixed shot/trial entries')
            if item['parent_scene'] not in self.train or item['parent_scene'] in self.val:
                raise ProtocolError('Support parent outside train')
            raw = str(item['raw_class_id'])
            if protocol['target_novel_raw_to_internal'].get(raw) != item['internal_class_id']:
                raise ProtocolError('Unauthorized support class')
            key = (item['relative_path'], item['raw_class_id'])
            if key in self.entries:
                raise ProtocolError('Duplicate registration entry')
            self.entries[key] = item

    def _path(self, relative_path, split):
        rel = PurePosixPath(str(relative_path))
        if rel.is_absolute() or '..' in rel.parts or len(rel.parts) != 2:
            raise ProtocolError('Expected a fixed split/scene relative path')
        if split == 'train':
            if rel.parts[0] != 'train_grid1mm_chunk6x6_stride3x3':
                raise ProtocolError('Adaptation accepts train chunks only')
            match = re.fullmatch(r'([0-9a-f]{10})_(\d+)', rel.name)
            if not match or match.group(1) not in self.train:
                raise ProtocolError('Unknown target train parent')
        elif split == 'val':
            if rel.parts[0] != 'val' or rel.name not in self.val:
                raise ProtocolError('Evaluation accepts official original val scenes only')
        else:
            raise ProtocolError('Unknown split')
        path = (self.root / str(rel)).resolve()
        if self.root not in path.parents:
            raise ProtocolError('Data path escapes target root')
        return path

    @staticmethod
    def _geometry(path):
        data = {name: np.load(path / (name + '.npy'), allow_pickle=False).astype(np.float32)
                for name in ('coord', 'color', 'normal')}
        n = len(data['coord'])
        if n == 0 or any(value.shape != (n, 3) or not np.isfinite(value).all()
                         for value in data.values()):
            raise ProtocolError('Invalid target geometry')
        data['point_id'] = np.arange(n, dtype=np.int64)
        return data

    def load_unlabelled_train(self, relative_path):
        return self._geometry(self._path(relative_path, 'train'))

    def load_query(self, relative_path):
        return self._geometry(self._path(relative_path, 'val'))

    def load_support(self, relative_path, raw_class_id):
        key = (str(relative_path), raw_class_id)
        if key not in self.entries:
            raise ProtocolError('Unregistered support entry')
        item = self.entries[key]
        path = self._path(relative_path, 'train')
        data = self._geometry(path)
        raw = np.load(path / 'segment.npy', allow_pickle=False)
        raw = raw[:, 0] if raw.ndim == 2 else raw
        if raw.ndim != 1 or len(raw) != len(data['coord']) or not np.issubdtype(raw.dtype, np.integer):
            raise ProtocolError('Target labels and original points do not align')
        target = np.full(len(raw), -1, dtype=np.int64)
        target[raw == raw_class_id] = item['internal_class_id']
        if not np.any(target >= 0):
            raise ProtocolError('Registered support class has no authorized points')
        data['support_target'] = target
        data['authorization'] = dict(raw_class_id=raw_class_id,
            internal_class_id=item['internal_class_id'], parent_scene=item['parent_scene'],
            shot=item['shot'], trial=item['trial'])
        return data

    def load_evaluation_gt(self, relative_path):
        """Evaluator-only method, called after inference; never use for adaptation."""
        path = self._path(relative_path, 'val')
        raw = np.load(path / 'segment.npy', allow_pickle=False)
        raw = raw[:, 0] if raw.ndim == 2 else raw
        if raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer):
            raise ProtocolError('Invalid evaluation raw labels')
        return raw
