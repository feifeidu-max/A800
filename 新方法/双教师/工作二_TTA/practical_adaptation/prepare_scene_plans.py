#!/usr/bin/env python3
"""Prepare fixed scene plans from existing receipts and names; never open labels."""
import argparse
import hashlib
import json
from pathlib import Path
import re

BASE = Path('/duqifei/duqifei/fewshot/HOP3D')
DEV = BASE / 'dual_teacher_v4/work2_selective_20261106/runs/dev'
BANK = BASE / 'dual_teacher_v4/work2_selective_20261106/runs/bank'
DEV_SHA = '329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921'
BANK_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
SCENES = ('scene0392_00','scene0181_01','scene0276_00','scene0445_01','scene0336_01','scene0656_01','scene0617_00')
LOCKED = ('scene0359_01','scene0472_02','scene0178_00','scene0272_00','scene0433_00','scene0020_00','scene0533_01')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def store(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
    print(str(path), sha(path))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir', required=True)
    args = p.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    if sha(DEV/'run.json') != DEV_SHA or sha(BANK/'manifest.json') != BANK_SHA:
        raise ValueError('Existing source identity changed')
    run, bank = read(DEV/'run.json'), read(BANK/'manifest.json')
    scenes = []
    for scene in SCENES:
        folder = DEV/'scenes'/scene
        commit = read(folder/'commit.json')
        if sha(folder/'commit.json') != run['scene_commit_sha256'][scene] or commit['status'] != 'committed':
            raise ValueError('Changed scene commit')
        target = 'evaluator/targets_'+scene+'.npz'
        scenes.append(dict(scene=scene,n_points=commit['n_points'],query_path=str(folder/'query.npz'),
            query_sha256=commit['files']['query.npz'],commit_path=str(folder/'commit.json'),
            commit_sha256=run['scene_commit_sha256'][scene],target_path=str(DEV/target),target_sha256=commit['evaluator_files'][target]))
    store(out/'query_manifest_dev.json',dict(schema_version=1,partition='development',split='train',num_classes=57,num_base=12,
        source_seed=20261106,dev_root=str(DEV),dev_run_sha256=DEV_SHA,dev_identity_sha256=run['identity_sha256'],
        checkpoint_sha256=bank['checkpoint_sha256'],config_sha256=bank['config_sha256'],
        source_model_sha256=bank['model_sha256_after'],feature_io_sha256=bank['feature_io_sha256'],scenes=scenes,
        targets_read=False,query_arrays_read=False))
    index = BASE/'pointcept/datasets/preprocessing/scannet/meta_data/scannetv2_val.txt'
    available = Path('/datasets/public/ScanNet200/val')
    names = index.read_text().splitlines()
    if len(names) != len(set(names)) or any(not re.fullmatch(r'scene\d{4}_\d{2}',s) for s in names):
        raise ValueError('Official validation scene names invalid')
    excluded = set(bank['physical_scene_by_scene'].values()) | {s[:9] for s in LOCKED}
    selected, rooms = [], set()
    for scene in sorted(names):
        if scene[:9] in excluded or scene[:9] in rooms:
            continue
        folder = available/scene
        if not folder.is_dir():
            raise ValueError('Official scene missing: '+scene)
        geometry = {k:dict(path=str(folder/(k+'.npy')),sha256=sha(folder/(k+'.npy'))) for k in ('coord','color','normal')}
        selected.append(dict(scene=scene,physical_room=scene[:9],geometry=geometry))
        rooms.add(scene[:9])
        if len(selected) == 12:
            break
    if len(selected) != 12:
        raise ValueError('Fewer than twelve eligible physical rooms')
    store(out/'scene_plan_val.json',dict(schema_version=1,partition='validation_development',split='val',
        source_seed=20261106,num_classes=57,num_base=12,data_root='/datasets/public/ScanNet200',
        official_index_path=str(index),official_index_sha256=sha(index),official_scene_count=len(names),
        selection_rule='sorted official names; first twelve unique physical rooms excluding support and locked rooms',
        bank_manifest_sha256=BANK_SHA,excluded_support_room_count=len(set(bank['physical_scene_by_scene'].values())),
        excluded_locked_rooms=sorted({s[:9] for s in LOCKED}),scenes=selected,labels_read=False,
        selection_used_labels=False,selection_used_predictions=False,historical_validation_exposure=True))


if __name__ == '__main__':
    main()
