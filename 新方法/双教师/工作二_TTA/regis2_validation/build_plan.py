#!/usr/bin/env python3
"""Bind the audited label-free validation geometry inventory to registration two."""
import hashlib
import json
from pathlib import Path
import re
import time
import numpy as np

BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
ROOT = BASE / 'work2_regis2_validation_20261108'
DATA = Path('/datasets/public/ScanNet200')
REFERENCE = BASE / 'work2_score_full_20261108/plans_v1/scene_plan.json'
REFERENCE_SHA = 'ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23'
INDEX = BASE.parent / 'pointcept/datasets/preprocessing/scannet/meta_data/scannetv2_val.txt'
INDEX_SHA = 'b95f473c29c62839a87c899faa19953d9d51c8e9b98c684a2909c4b18a809a28'
MODEL_SHA = 'a2be4865d7eecd3770709d672979b0ded7d29b366257be61d3a808eeb99b22c3'
PROTOCOL_SHA = '014703f4e3237937b1e14c2fbc73610f69ac4be8c8ee69277a781222c6b6fa0d'
LOCKED = ['scene0020', 'scene0178', 'scene0272', 'scene0359', 'scene0433', 'scene0472', 'scene0533']


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inventory(split):
    return sorted(p.name for p in (DATA / split).iterdir()
                  if p.is_dir() and re.fullmatch(r'scene\d{4}_\d{2}', p.name))


def main():
    started = time.perf_counter()
    output = ROOT / 'plans_v1/scene_plan.json'
    require(not output.exists(), 'fresh plan required')
    require(sha(REFERENCE) == REFERENCE_SHA and sha(INDEX) == INDEX_SHA, 'reference geometry or index changed')
    require(sha(ROOT / 'protocol_v1.md') == PROTOCOL_SHA, 'protocol changed')
    identity = json.loads((ROOT / 'source_checkpoint_identity.json').read_text(encoding='utf-8'))
    require(identity['model_state_sha256'] == MODEL_SHA and identity['registration'] == 2,
            'CPU checkpoint state identity differs')
    config_sha = '486971357b5a3620d8d70c171281cbaea5144fcc5575cd2e26b717883b378554'
    require(sha(ROOT / 'source_v1/cfg_regis2.py') == config_sha, 'controlled config changed')
    require(sha(DATA / 'sc200_regis_5_20.txt') ==
            'c85537b9fbfd0fb833d46f4cce4705463ea90b7dc3cd9915026129893f776ced', 'registration changed')
    reference = json.loads(REFERENCE.read_text(encoding='utf-8'))
    rows = reference['scenes']
    names = [row['scene'] for row in rows]
    official = sorted(INDEX.read_text(encoding='utf-8').split())
    require(len(rows) == len(set(names)) == 312 and names == official == inventory('val'), 'official full inventory differs')
    train = inventory('train')
    train_rooms = sorted({name[:9] for name in train})
    val_rooms = sorted({name[:9] for name in names})
    overlap = sorted(set(train_rooms) & set(val_rooms))
    require(not overlap, 'train/val physical room overlap')
    require(not set(val_rooms) & set(LOCKED), 'locked room entered query range')
    for row in rows:
        require(row['physical_room'] == row['scene'][:9] and row['points'] > 0, 'scene axes differ')
        for key in ('coord', 'color', 'normal'):
            item = row['geometry'][key]
            path = DATA / 'val' / row['scene'] / (key + '.npy')
            require(item['path'] == str(path) and path.stat().st_size == item['bytes'] and sha(path) == item['sha256'],
                    'query geometry changed: ' + str(path))
            array = np.load(str(path), mmap_mode='r', allow_pickle=False)
            require(list(array.shape) == item['shape'] == [row['points'], 3] and str(array.dtype) == item['dtype']
                    and np.isfinite(array).all(), 'query geometry layout differs')
            del array
    plan = dict(schema_version=1, partition='full_validation_fixed', split='val', data_root=str(DATA),
                source_seeds=[20261106, 20261107], num_classes=57, num_base=12,
                official_index_path=str(INDEX), official_index_sha256=INDEX_SHA, official_scene_count=312,
                checkpoint_sha256=identity['checkpoint_sha256'], config_sha256=config_sha, model_state_sha256=MODEL_SHA,
                registration=2, shot=5,
                registration_sha256='c85537b9fbfd0fb833d46f4cce4705463ea90b7dc3cd9915026129893f776ced',
                extractor_sha256='1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360',
                protocol_sha256=PROTOCOL_SHA, geometry_reference_plan_sha256=REFERENCE_SHA,
                selection_rule='all sorted official validation scans; no label or prediction selection',
                allowed_support_split='train', train_scene_count=len(train), train_physical_rooms=train_rooms,
                train_validation_physical_room_overlap=overlap, support_physical_room_overlap=[],
                support_overlap_evidence='support restricted to train; all train physical rooms disjoint from val; actual support rooms checked again during select',
                historically_locked_physical_rooms=LOCKED, historically_locked_rooms_in_full=[],
                locked_scope_disposition='none of the seven historically locked physical rooms belongs to the official validation inventory',
                historical_validation_exposure=True, blind_test=False, labels_read=False,
                selection_used_labels=False, selection_used_predictions=False,
                model_training_seed_count=1, inference_rng_seed_count=2, support_registration_count=1,
                geometry_inventory_seconds=time.perf_counter() - started, scenes=rows)
    require(sha(REFERENCE) == REFERENCE_SHA and sha(INDEX) == INDEX_SHA, 'reference changed during inventory')
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(plan, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(plan_sha256=sha(output), scenes=len(rows), physical_rooms=len(val_rooms),
                         raw_points=sum(row['points'] for row in rows), train_scene_count=len(train),
                         train_physical_rooms=len(train_rooms), support_overlap=overlap,
                         elapsed_seconds=time.perf_counter() - started, query_labels_read=False)), flush=True)


if __name__ == '__main__':
    main()
