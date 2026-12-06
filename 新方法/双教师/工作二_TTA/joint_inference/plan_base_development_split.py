#!/usr/bin/env python
"""Plan a base-label-only physical-room split without loading a model."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


def hash_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def select(pool, classes=12, quota=3, limit=18):
    coverage = np.zeros(classes, dtype=np.int64)
    selected = []
    remaining = dict(pool)
    while np.any(coverage < quota) and len(selected) < limit:
        choices = []
        for room, record in remaining.items():
            has = np.asarray(record['eligible_classes'], dtype=bool)
            gain = int(np.count_nonzero(has & (coverage < quota)))
            choices.append((-gain, hash_text('20261109:select:' + room), room))
        if not choices:
            break
        choices.sort()
        gain, _, room = choices[0]
        if gain == 0:
            break
        record = remaining.pop(room)
        selected.append(record)
        coverage += np.asarray(record['eligible_classes'], dtype=np.int64)
    return dict(selected=selected, coverage=coverage.tolist(), quota=quota, max_scans=limit,
                passed=bool(np.all(coverage >= quota)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(str(out))
    manifest = json.loads(Path(args.manifest).read_text())
    blocked = {s.split('_')[0] for s in manifest['memory_scenes']}
    old_dev = {s.split('_')[0] for s in manifest['dev_scenes']}
    lookup = np.full(201, -1, dtype=np.int64)
    for row in manifest['classes']:
        if row['is_base']:
            lookup[row['raw_class_id']] = row['class_id']
    room_candidates = {}
    scanned = 0
    for directory in sorted((Path(args.data_root) / 'train').iterdir()):
        if not directory.is_dir() or not directory.name.startswith('scene'):
            continue
        room = directory.name.split('_')[0]
        if room in blocked or room in old_dev:
            continue
        label_path = directory / 'segment200.npy'
        raw = np.load(label_path, allow_pickle=False).reshape(-1)
        labels = np.full(raw.shape, -1, dtype=np.int64)
        mask = (raw >= 0) & (raw < len(lookup))
        labels[mask] = lookup[raw[mask].astype(np.int64)]
        # Only permitted base targets are ever counted. No novel class statistics.
        count = np.bincount(labels[labels >= 0], minlength=12)
        scanned += 1
        row = dict(scene=directory.name, physical_room=room, base_counts=count.tolist(),
                   eligible_classes=(count >= 256).tolist(), label_permission='12 base classes only')
        if count.sum() > 0:
            room_candidates.setdefault(room, []).append(row)
    candidates = {}
    for room, scans in room_candidates.items():
        scans.sort(key=lambda r: (-sum(r['eligible_classes']), hash_text('20261109:scan:' + r['scene'])))
        candidates[room] = scans[0]
    pools = {'development': {}, 'locked_validation': {}}
    for room, row in candidates.items():
        bit = int(hash_text('20261109:pool:' + room)[:8], 16) % 2
        pools['development' if bit == 0 else 'locked_validation'][room] = row
    results = {key: select(pool) for key, pool in pools.items()}
    dev_rooms = {r['physical_room'] for r in results['development']['selected']}
    hold_rooms = {r['physical_room'] for r in results['locked_validation']['selected']}
    assert not dev_rooms & hold_rooms and not (dev_rooms | hold_rooms) & (blocked | old_dev)
    value = dict(created_unix=time.time(), seed=20261109, class_names=manifest['class_names'][:12],
                 role='Frozen proposed split; no feature extraction, prediction or parameter selection performed.',
                 rules=dict(physical_group='sceneXXXX', minimum_base_points_per_class_scan=256,
                            distinct_rooms_per_class_per_partition=3, maximum_scans_per_partition=18,
                            one_scan_per_physical_room=True, exclude_all_current_support_rooms=True,
                            exclude_all_prior_development_rooms=True,
                            encoder_unseen=False, actual_novel_labels_counted=False),
                 excluded_memory_rooms=sorted(blocked), excluded_old_dev_rooms=sorted(old_dev),
                 inspected_scans=scanned, candidate_rooms=len(candidates),
                 pool_room_counts={key: len(pool) for key, pool in pools.items()},
                 partitions=results, passed=all(r['passed'] for r in results.values()),
                 limitations=['Class occurrence was used to stratify the split; no model errors were inspected.',
                              'All source-training labels may have influenced the frozen encoder; locked validation means unseen by the new module selection, not unseen by the encoder.',
                              'If the fixed split fails its class coverage quota, do not enlarge or reshuffle after seeing prediction performance.'])
    out.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(passed=value['passed'], candidate_rooms=value['candidate_rooms'],
                          partitions={key: dict(scans=len(r['selected']), coverage=r['coverage'], passed=r['passed']) for key, r in results.items()}), indent=2))


if __name__ == '__main__':
    main()
