"""SC200 matched-teacher controls on the original post-transform point pool."""

from collections import OrderedDict
import hashlib
import json
from pathlib import Path

import numpy as np

from pointcept.datasets.builder import DATASETS
from pointcept.datasets.scannet import ScanNet200Dataset_REGISTrain
from dual_teacher_v4 import gfs_class_space_v4 as class_space

if __package__:
    from .matched_teacher_selection import select_matched_teacher_anchors
else:
    from matched_teacher_selection import select_matched_teacher_anchors


REGION_DIR = Path('/chencen005/users/duqifei/regionplc_train_evidence/v1/regis2')
INSTANCE_DIR = Path('/chencen005/users/duqifei/open3dis_cache/p2_bprime_v1/regis2')
FLAGS = {'semantic': 0, 'instance': 1, 'consensus': 2, 'no_offline_anchors': -1}


def _array(value):
    if hasattr(value, 'detach'):
        if value.device.type != 'cpu':
            raise ValueError('matched-teacher preprocessing requires CPU tensors')
        value = value.detach().numpy()
    return np.asarray(value)


def _vector(name, value, length=None, kinds='iu'):
    arr = _array(value)
    if arr.ndim != 1 or (length is not None and len(arr) != length) or arr.dtype.kind not in kinds:
        raise ValueError('{} must be an aligned 1-D array of type {}'.format(name, kinds))
    return arr


def _restore(template, value):
    if isinstance(template, np.ndarray):
        return np.asarray(value, dtype=template.dtype)
    if hasattr(template, 'new_tensor'):
        return template.new_tensor(value)
    raise ValueError('transformed point fields must be NumPy arrays or CPU tensors')


def _fields(path, names, n_points):
    try:
        with np.load(str(path), allow_pickle=False) as archive:
            missing = [name for name in names if name not in archive.files]
            if missing:
                raise ValueError('{} missing fields {}'.format(path, missing))
            result = {name: archive[name] for name in names}
            for count_field in ('n_points', 'n_vertices'):
                if count_field in archive.files:
                    declared = np.asarray(archive[count_field])
                    if declared.size != 1 or declared.dtype.kind not in 'iu' or int(declared.reshape(-1)[0]) != n_points:
                        raise ValueError('{} has inconsistent {}'.format(path, count_field))
            return result
    except FileNotFoundError as exc:
        raise FileNotFoundError('required teacher cache missing: {}'.format(path)) from exc


@DATASETS.register_module()
class ScanNet200Dataset_MatchedTeacherControl(ScanNet200Dataset_REGISTrain):
    """Use raw region/instance caches without modifying parent sampling or model."""

    def __init__(self, mode='consensus', per_source_class_cap=4096,
                 per_instance_class_cap=2048, selection_seed=20261127,
                 teacher_cache_size=2, **kwargs):
        if mode not in FLAGS:
            raise ValueError('unknown matched-teacher mode: {}'.format(mode))
        if isinstance(teacher_cache_size, bool) or not isinstance(teacher_cache_size, int) or teacher_cache_size < 0:
            raise ValueError('teacher_cache_size must be a nonnegative integer')
        super().__init__(**kwargs)  # The parent's seed remains the support-set seed.
        self.mode, self.selection_seed = mode, selection_seed
        self.per_source_class_cap, self.per_instance_class_cap = per_source_class_cap, per_instance_class_cap
        self.teacher_cache_size, self._teacher_cache = teacher_cache_size, OrderedDict()
        canonical, base = list(class_space.GFS57_INTERLEAVED), list(class_space.BASE_NAMES)
        if len(canonical) != 57 or len(set(canonical)) != 57 or len(base) != 12 or len(set(base)) != 12 or not set(base) <= set(canonical):
            raise ValueError('unexpected SC200 class-space names')
        bf_names = base + [name for name in canonical if name not in set(base)]
        if list(self.base_class_names) + list(self.novel_class_names) != bf_names:
            raise ValueError('parent and original class-space names are not aligned')
        self._canonical_to_bf = np.array([bf_names.index(name) for name in canonical], dtype=np.int64)
        for transform in getattr(self.transform, 'transforms', []):
            name = type(transform).__name__
            if name in ('ShufflePoint', 'CropBoundary'):
                raise ValueError('{} does not track mask and anchor_teacher'.format(name))
            if name == 'GridSample' and set(transform.keys) & {'mask', 'anchor_conf', 'anchor_teacher', 'anchor_mask'}:
                raise ValueError('GridSample would index tracked fields twice')
            if name == 'Collect':
                required = {'segment', 'mask', 'anchor_conf', 'anchor_teacher', 'anchor_mask'}
                if not required <= set(transform.keys):
                    raise ValueError('Collect must retain all matched-teacher fields')
                if any('anchor_teacher' in keys for keys in transform.kwargs.values()):
                    raise ValueError('tracking IDs must not be included in model features')

    def _load_teacher_scene(self, scene, n_points):
        if scene in self._teacher_cache:
            cached_n, values = self._teacher_cache.pop(scene)
            self._teacher_cache[scene] = (cached_n, values)
            if cached_n != n_points:
                raise ValueError('cached scene and native prefix have different n_points')
            return values
        region = _fields(REGION_DIR / (scene + '.npz'), ('point_index', 'orig_ai'), n_points)
        instance = _fields(INSTANCE_DIR / (scene + '.npz'), ('top1', 'conf', 'valid', 'instance_fc'), n_points)
        indices = _vector('point_index', region['point_index'])
        sem_values = _vector('orig_ai', region['orig_ai'], len(indices))
        top1 = _vector('top1', instance['top1'], n_points)
        conf = _vector('conf', instance['conf'], n_points, 'fiu')
        valid = _vector('valid', instance['valid'], n_points, 'biu')
        groups = _vector('instance_fc', instance['instance_fc'], n_points)
        if (np.any(indices < 0) or np.any(indices >= n_points) or len(np.unique(indices)) != len(indices)):
            raise ValueError('semantic point_index must be unique and inside the native scene')
        if np.any((sem_values < -1) | (sem_values >= 57)) or np.any((top1 < -1) | (top1 >= 57)):
            raise ValueError('teacher labels must be -1 or in [0, 57)')
        if not np.isfinite(conf).all() or np.any((valid != 0) & (valid != 1)) or np.any(groups < -1):
            raise ValueError('invalid instance confidence, validity or group IDs')
        semantic = np.full(n_points, -1, dtype=np.int16)
        semantic[indices] = sem_values
        converted = np.full(n_points, -1, dtype=np.int16)
        predicted = top1 >= 0
        converted[predicted] = self._canonical_to_bf[top1[predicted]]
        values = (semantic, converted, valid.astype(bool), groups)
        if self.teacher_cache_size:
            self._teacher_cache[scene] = (n_points, values)
            if len(self._teacher_cache) > self.teacher_cache_size:
                self._teacher_cache.popitem(last=False)
        return values

    def prepare_train_data(self, idx):
        data = dict(super().get_data(idx))
        scene = data.get('name')
        if not isinstance(scene, str) or not scene.strip() or Path(scene).name != scene or scene in ('.', '..'):
            raise ValueError('parent must provide a valid scene name')
        segment = _vector('segment', data['segment'])
        native = _vector('mask', data['mask'], len(segment), 'biu')
        if len(data['coord']) != len(segment) or np.any((native != 0) & (native != 1)):
            raise ValueError('parent point fields are not aligned or mask is not binary')
        n_points = int(np.count_nonzero(native))
        if not np.array_equal(native, np.arange(len(native)) < n_points):
            raise ValueError('parent native points must form a mask=1 prefix')
        raw_sem, raw_inst, raw_valid, raw_groups = self._load_teacher_scene(scene, n_points)
        data['anchor_teacher'] = np.concatenate((np.arange(n_points, dtype=np.int64),
                                                  np.full(len(segment) - n_points, -1, dtype=np.int64)))
        data['anchor_conf'] = np.zeros(len(segment), dtype=np.float32)
        data['anchor_mask'] = np.zeros(len(segment), dtype=bool)
        data = self.transform(data)
        if not isinstance(data, dict):
            raise ValueError('training transform must return a dictionary')
        segment = _vector('transformed segment', data['segment'])
        native = _vector('transformed mask', data['mask'], len(segment), 'biu')
        points = _vector('transformed anchor_teacher', data['anchor_teacher'], len(segment))
        conf = _vector('transformed anchor_conf', data['anchor_conf'], len(segment), 'fiu')
        old_mask = _vector('transformed anchor_mask', data['anchor_mask'], len(segment), 'biu')
        if (len(data['coord']) != len(segment) or np.any((native != 0) & (native != 1)) or
                np.any((points < -1) | (points >= n_points)) or
                not np.array_equal(points >= 0, native == 1) or np.any(conf != 0) or np.any(old_mask != 0)):
            raise ValueError('transform lost or misaligned native point tracking')
        sem = np.full(len(segment), -1, dtype=np.int16)
        inst = np.full(len(segment), -1, dtype=np.int16)
        valid = np.zeros(len(segment), dtype=bool)
        groups = np.full(len(segment), -1, dtype=np.int64)
        is_native = points >= 0
        sem[is_native], inst[is_native] = raw_sem[points[is_native]], raw_inst[points[is_native]]
        valid[is_native], groups[is_native] = raw_valid[points[is_native]], raw_groups[points[is_native]]
        anchors, report = select_matched_teacher_anchors(
            sem, inst, valid, np.where(segment < 0, -1, segment), native,
            np.full(len(segment), scene), points, groups, num_classes=57, num_base=12,
            per_source_class_cap=self.per_source_class_cap,
            per_instance_class_cap=self.per_instance_class_cap, seed=self.selection_seed)
        selected = np.full(len(segment), -1, dtype=np.int16) if self.mode == 'no_offline_anchors' else anchors[self.mode]
        inject = selected >= 12
        if np.any(inject & ((native != 1) | (segment >= 0))):
            raise ValueError('selection would overwrite protected supervision')
        updated_segment = segment.copy()
        updated_segment[inject] = selected[inject]
        teacher = np.full(len(segment), -1, dtype=np.int64)
        teacher[inject] = FLAGS[self.mode]
        data['segment'] = _restore(data['segment'], updated_segment)
        data['anchor_teacher'] = _restore(data['anchor_teacher'], teacher)
        data['anchor_conf'] = _restore(data['anchor_conf'], np.zeros(len(segment), dtype=np.float32))
        data['anchor_mask'] = _restore(data['anchor_mask'], inject)
        native_gate = np.column_stack((points[is_native], (segment[is_native] < 0).astype(np.int64)))
        order = np.lexsort((native_gate[:, 1], native_gate[:, 0]))
        pool_bytes = np.asarray(native_gate[order], dtype='<i8').tobytes()
        pool_hash = hashlib.sha256(scene.encode('utf-8') + b'\0' + pool_bytes).hexdigest()
        report.update(scene=scene, mode=self.mode, injected_points=int(inject.sum()),
                      native_gate_pool_sha256=pool_hash,
                      native_gate_pool_sha256_scope='场景名及排序后的原生点 ID、未标注标志',
                      region_dir=str(REGION_DIR), instance_dir=str(INSTANCE_DIR))
        data['_matched_teacher_report'] = json.dumps(report, ensure_ascii=False, allow_nan=False)
        return data
