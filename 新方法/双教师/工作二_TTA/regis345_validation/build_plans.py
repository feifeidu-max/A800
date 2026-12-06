#!/usr/bin/env python3
"""Freeze three source-bound plans over the same official label-free geometry."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time
import numpy as np

BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
ROOT = BASE / 'work2_regis345_validation_20261108'
DATA = Path('/datasets/public/ScanNet200')
REFERENCE = BASE / 'work2_score_full_20261108/plans_v1/scene_plan.json'
REFERENCE_SHA = 'ae41686e07559b22c5305106d77a282c084698c66c8291b816c1b20039c45b23'
PROTOCOL_SHA = '05b0bd96bf71bc04be2333f4837d7c19211b94039a962ea6c5a493c64d5cc5e7'
INDEX = BASE.parent / 'pointcept/datasets/preprocessing/scannet/meta_data/scannetv2_val.txt'
INDEX_SHA = 'b95f473c29c62839a87c899faa19953d9d51c8e9b98c684a2909c4b18a809a28'
LOCKED = ['scene0020', 'scene0178', 'scene0272', 'scene0359', 'scene0433', 'scene0472', 'scene0533']


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def inventory(split):
    return sorted(path.name for path in (DATA / split).iterdir()
                  if path.is_dir() and re.fullmatch(r'scene\d{4}_\d{2}', path.name))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-ledger', required=True)
    parser.add_argument('--source-ledger-sha256', required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    ledger_path = Path(args.source_ledger)
    need(ledger_path == ROOT / 'source_v1/source_ledger.json'
         and sha(ledger_path) == args.source_ledger_sha256, 'source ledger differs from explicit binding')
    ledger = json.loads(ledger_path.read_text(encoding='utf-8'))
    need(ledger['schema_version'] == 1 and ledger['protocol_sha256'] == PROTOCOL_SHA
         and ledger['source_root'] == str(BASE.parent) and ledger['data_root'] == str(DATA)
         and set(ledger['registrations']) == {'3', '4', '5'}, 'source ledger identity')
    need(sha(ROOT / 'protocol_v1.md') == PROTOCOL_SHA and sha(REFERENCE) == REFERENCE_SHA
         and sha(INDEX) == INDEX_SHA, 'protocol or geometry reference differs')
    outputs = [ROOT / 'plans_v1' / ('regis{}_scene_plan.json'.format(r)) for r in (3, 4, 5)]
    need(not any(path.exists() for path in outputs), 'fresh three plans required')
    original = json.loads(REFERENCE.read_text(encoding='utf-8'))
    rows = original['scenes']; names = [row['scene'] for row in rows]
    official = sorted(INDEX.read_text(encoding='utf-8').split())
    need(len(names) == len(set(names)) == 312 and names == official == inventory('val'), 'official inventory differs')
    train = inventory('train'); train_rooms = sorted({name[:9] for name in train})
    val_rooms = sorted({name[:9] for name in names})
    need(len(val_rooms) == 142 and not set(train_rooms) & set(val_rooms), 'physical train/val isolation differs')
    need(not set(val_rooms) & set(LOCKED), 'historically locked room entered range')
    for row in rows:
        need(row['physical_room'] == row['scene'][:9] and row['points'] > 0, 'scene axes differ')
        for key in ('coord', 'color', 'normal'):
            item = row['geometry'][key]; path = DATA / 'val' / row['scene'] / (key + '.npy')
            need(item['path'] == str(path) and path.stat().st_size == item['bytes'] and sha(path) == item['sha256'],
                 'geometry bytes changed: ' + str(path))
            array = np.load(str(path), mmap_mode='r', allow_pickle=False)
            need(list(array.shape) == item['shape'] == [row['points'], 3] and str(array.dtype) == item['dtype']
                 and np.isfinite(array).all(), 'geometry axes differ')
            del array
    geometry_seconds = time.perf_counter() - started
    summaries = []
    for regis, out in zip((3, 4, 5), outputs):
        entry = ledger['registrations'][str(regis)]
        need(entry['regis'] == regis and entry['shot'] == 5 and entry['registration_seed'] == regis * 10,
             'source registration identity differs')
        need(sha(entry['config_path']) == entry['config_sha256']
             and sha(entry['registration_path']) == entry['registration_sha256'], 'source assets changed')
        plan = dict(schema_version=1, partition='full_validation_fixed', split='val', data_root=str(DATA),
            source_seeds=[20261106, 20261107], num_classes=57, num_base=12,
            official_index_path=str(INDEX), official_index_sha256=INDEX_SHA, official_scene_count=312,
            checkpoint_sha256=entry['checkpoint_sha256'], config_sha256=entry['config_sha256'],
            model_state_sha256=entry['model_state_sha256'], model_state_tensor_count=entry['model_state_tensor_count'],
            registration=regis, regis=regis, shot=5, registration_sha256=entry['registration_sha256'],
            source_ledger_sha256=args.source_ledger_sha256, protocol_sha256=PROTOCOL_SHA,
            extractor_sha256='1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360',
            geometry_reference_plan_sha256=REFERENCE_SHA,
            selection_rule='all sorted official validation scans; no label or prediction selection',
            allowed_support_split='train', train_scene_count=len(train), train_physical_rooms=train_rooms,
            train_validation_physical_room_overlap=[], support_physical_room_overlap=[],
            support_overlap_evidence='support restricted to train; train rooms disjoint from val; actual support rooms rechecked during select',
            historically_locked_physical_rooms=LOCKED, historically_locked_rooms_in_full=[],
            locked_scope_disposition='none of the seven historically locked rooms belongs to official validation',
            historical_validation_exposure=True, blind_test=False, labels_read=False,
            selection_used_labels=False, selection_used_predictions=False,
            model_training_seed_count=1, inference_rng_seed_count=2, support_registration_count=1,
            main_candidate='linear', controls=['random_linear', 'random_relu'],
            selection_rule_changed_after_previous_registration=False,
            geometry_inventory_seconds=geometry_seconds, scenes=rows)
        need(sha(ledger_path) == args.source_ledger_sha256, 'source ledger changed during plan construction')
        with out.open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(plan, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        summaries.append(dict(regis=regis, plan=str(out), plan_sha256=sha(out)))
    print(json.dumps(dict(plans=summaries, source_ledger_sha256=args.source_ledger_sha256,
        scenes=312, physical_rooms=142, raw_points=sum(row['points'] for row in rows),
        train_scene_count=len(train), train_physical_rooms=len(train_rooms),
        train_validation_physical_room_overlap=[], query_labels_read=False,
        elapsed_seconds=time.perf_counter() - started)), flush=True)


if __name__ == '__main__':
    main()
