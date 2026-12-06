"""Observe original pre-sampling anchor delivery in an isolated diagnostic worker."""

import random

import numpy as np
import torch


class DeliveryStageDataset(torch.utils.data.Dataset):
    """Preserve CPU RNG while reading the original unmixed-supervision parent.

    The parent reader must be the original REGISTrain.get_data implementation.
    The normal dataset __getitem__ still produces every model input. Metadata
    are attached afterwards and are never labels or additional supervision.
    """

    def __init__(self, dataset, parent_reader):
        self._dataset = dataset
        self._parent_reader = parent_reader

    def __len__(self):
        return len(self._dataset)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, '_dataset'), name)

    def __getitem__(self, index):
        states = random.getstate(), np.random.get_state(), torch.get_rng_state()
        try:
            data = self._parent_reader(self._dataset, index)
            scene = str(data['name'])
            anchor, _, _ = self._dataset._dt_load_anchor(scene)
            segment = np.asarray(data['segment']).reshape(-1)
            native = np.asarray(data['mask']).reshape(-1)
            indices = np.flatnonzero(native == 1)
            if not np.array_equal(indices, np.arange(len(anchor))) or len(segment) != len(native):
                raise ValueError('original native-point prefix contract differs from the anchor array')
            candidate = anchor >= 12
            eligible = candidate & (segment[:len(anchor)] < 0)
            trace = {
                'scene': scene,
                'native_cached_points': int(len(anchor)),
                'candidate_anchor_points': int(candidate.sum()),
                'anchor_points_after_native_gate': int(eligible.sum()),
                'parent_points_with_support_patches': int(len(segment)),
                'base_points_before_sampling': int(((segment >= 0) & (segment < 12)).sum()),
                'registered_support_points_before_sampling': int(((segment >= 12) & (native == 0)).sum()),
            }
            del data, segment, native, indices, candidate, eligible
        finally:
            random.setstate(states[0])
            np.random.set_state(states[1])
            torch.set_rng_state(states[2])
        result = self._dataset[index]
        if not isinstance(result, dict) or '_delivery_pre_sampling' in result:
            raise ValueError('unexpected original diagnostic dataset output')
        result['_delivery_pre_sampling'] = trace
        return result
