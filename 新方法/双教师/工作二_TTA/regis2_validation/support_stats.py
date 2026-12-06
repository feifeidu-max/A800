#!/usr/bin/env python3
"""Report saved support coverage without prediction, fitting, or query labels."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--support-dir', required=True)
    args = parser.parse_args()
    root = Path(args.support_dir)
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    with np.load(root / 'control_memory.npz', allow_pickle=False) as z:
        labels, scenes = z['label'].copy(), z['scene'].copy()
    rooms = np.asarray([str(scene)[:9] for scene in scenes])
    counts = [int(np.count_nonzero(labels == c)) for c in range(57)]
    room_counts = [len(set(rooms[labels == c])) for c in range(57)]
    if (manifest['full_class_room_check_passed'] is not True or min(counts) <= 0 or min(room_counts) < 2
            or manifest['train_validation_physical_room_overlap'] != []
            or manifest['support_validation_physical_room_overlap'] != []):
        raise ValueError('saved support coverage differs from fixed protocol')
    result = dict(nodes=len(labels), scans=len(set(scenes)), physical_rooms=len(set(rooms)),
                  base_nodes=int(np.count_nonzero(labels < 12)), novel_nodes=int(np.count_nonzero(labels >= 12)),
                  classes_present=sum(count > 0 for count in counts),
                  minimum_class_physical_rooms=min(room_counts), maximum_class_physical_rooms=max(room_counts),
                  physical_room_counts_by_class=room_counts, occurrence_count=manifest['occurrence_count'],
                  duplicate_occurrences_removed=manifest['duplicate_occurrences_removed'],
                  source_model_state_sha256=manifest['source_model_state_sha256'],
                  full_class_room_check_passed=True, query_labels_read=False, fit_count=0,
                  model_forward_executed=False)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
