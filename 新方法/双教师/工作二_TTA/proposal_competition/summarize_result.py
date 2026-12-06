#!/usr/bin/env python3
"""Show compact N2 results and mechanism diagnostics without altering decisions."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('summary')
    args = p.parse_args()
    result = json.loads(Path(args.summary).read_text(encoding='utf-8'))
    print(json.dumps({key: result[key] for key in ('decision', 'gates', 'GT_free_triggers', 'best_control', 'coverage')}, ensure_ascii=False))
    base = result['results'][0]['macro_iou']
    for row in result['results']:
        print(json.dumps(dict(branch=row['branch'], macro_iou=row['macro_iou'], delta_source=row['macro_iou'] - base,
                              corrected=sum(row['corrected']), damaged=sum(row['damaged']),
                              net=sum(row['corrected']) - sum(row['damaged']),
                              per_scene_net={scene: sum(v['corrected']) - sum(v['damaged']) for scene, v in row['per_scene'].items()}), ensure_ascii=False))
    print(json.dumps(result['main_comparisons'], ensure_ascii=False))
    for scene, record in result['scene_diagnostics'].items():
        print(json.dumps(dict(scene=scene,
                              scalar_fields={k: v for k, v in record.items() if not isinstance(v, (list, dict))},
                              GT_free_triggers=record['GT_free_triggers'],
                              record_keys=list(record)), ensure_ascii=False))


if __name__ == '__main__':
    main()
