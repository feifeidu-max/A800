#!/usr/bin/env python3
"""Freeze the official 312-scene geometry inventory without reading query targets."""
import hashlib
import json
from pathlib import Path
import re
import time
import numpy as np

BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
ROOT = BASE / 'work2_score_full_20261108'
DATA = Path('/datasets/public/ScanNet200')
INDEX = BASE.parent / 'pointcept/datasets/preprocessing/scannet/meta_data/scannetv2_val.txt'
INDEX_SHA = 'b95f473c29c62839a87c899faa19953d9d51c8e9b98c684a2909c4b18a809a28'
LOCKED = ['scene0020', 'scene0178', 'scene0272', 'scene0359', 'scene0433', 'scene0472', 'scene0533']


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def main():
    out = ROOT / 'plans_v1/scene_plan.json'
    if out.exists():
        raise ValueError('fresh plan required')
    started = time.monotonic()
    if sha(INDEX) != INDEX_SHA:
        raise ValueError('official index changed')
    scenes = sorted(INDEX.read_text(encoding='utf-8').split())
    actual = sorted(p.name for p in (DATA / 'val').iterdir() if p.is_dir() and re.fullmatch(r'scene\d{4}_\d{2}', p.name))
    if len(scenes) != 312 or len(set(scenes)) != 312 or scenes != actual:
        raise ValueError('official 312-scene geometry inventory mismatch')
    older = json.loads((BASE / 'work2_sparse_confirmation_20261107/plans_v1/scene_plan.json').read_text())
    support_rooms = set(older['excluded_support_rooms'])
    rows = []
    for index, scene in enumerate(scenes):
        geometry = {}
        points = None
        for key in ('coord', 'color', 'normal'):
            path = DATA / 'val' / scene / (key + '.npy')
            array = np.load(str(path), mmap_mode='r', allow_pickle=False)
            if array.ndim != 2 or array.shape[1] != 3 or array.dtype.kind not in 'fiu' or not np.isfinite(array).all():
                raise ValueError('invalid geometry: ' + str(path))
            if points is None:
                points = len(array)
            if len(array) != points or points < 1:
                raise ValueError('geometry point axes differ')
            geometry[key] = dict(path=str(path), sha256=sha(path), shape=list(array.shape), dtype=str(array.dtype), bytes=path.stat().st_size)
            del array
        rows.append(dict(scene=scene, physical_room=scene[:9], points=points, geometry=geometry))
        if (index + 1) % 52 == 0:
            print('[PLAN312] geometry {}/312; labels not read'.format(index + 1), flush=True)
    rooms = {scene[:9] for scene in scenes}
    plan = dict(schema_version=1, partition='full_validation_fixed', split='val',
        data_root=str(DATA), source_seeds=[20261106, 20261107], num_classes=57, num_base=12,
        official_index_path=str(INDEX), official_index_sha256=INDEX_SHA, official_scene_count=312,
        checkpoint_sha256='9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65',
        config_sha256='4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2',
        model_state_sha256='a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b',
        registration_sha256='b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945',
        extractor_sha256='1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360',
        calibration_selection_seal_sha256='0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da',
        score_selection_seal_sha256='4e2d6616975f2addbdf5e5ac592cf19553430e80a4da4bedae8c77069a9baecc',
        selection_rule='all sorted official validation scene names; no label or prediction selection',
        support_physical_room_overlap=sorted(rooms & support_rooms),
        historically_locked_physical_rooms=LOCKED,
        historically_locked_rooms_in_full=sorted(rooms & set(LOCKED)),
        locked_scope_disposition='included in fixed official full scope; full prediction seals for both RNG seeds precede target evaluation',
        known_development_scenes=[row['scene'] for row in older['scenes']] + list(older['excluded_selection_rooms']),
        historical_validation_exposure=True, blind_test=False, labels_read=False,
        selection_used_labels=False, selection_used_predictions=False,
        model_training_seed_count=1, inference_rng_seed_count=2, support_registration_count=1,
        geometry_inventory_seconds=time.monotonic()-started, scenes=rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(plan, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(plan_sha256=sha(out), scenes=len(rows), raw_points=sum(r['points'] for r in rows),
        support_room_overlap=plan['support_physical_room_overlap'], locked_rooms=plan['historically_locked_rooms_in_full'],
        elapsed_seconds=time.monotonic()-started, labels_read=False)), flush=True)


if __name__ == '__main__':
    main()
