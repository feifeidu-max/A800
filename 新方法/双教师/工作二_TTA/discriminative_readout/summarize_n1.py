#!/usr/bin/env python3
"""Display selected fields of the fixed N1 result, without changing decisions."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('summary')
    args = parser.parse_args()
    s = json.loads(Path(args.summary).read_text(encoding='utf-8'))
    print(json.dumps({'decision': s['decision'], 'baseline': s['baseline']['macro_iou'],
                      'selected_index': s['selected_index'], 'best_dev_index': s['best_dev_index']}, ensure_ascii=False))
    for row in s['results'] + s['pure_readout_diagnostics']:
        print(json.dumps({k: row[k] for k in ('index', 'model', 'beta', 'T', 'macro_iou', 'delta_macro_iou', 'net_corrected', 'oof_above_cosine')}, ensure_ascii=False))
    print('SUPPORT_OOF')
    for row in s['support_oof']:
        print(json.dumps({k: row[k] for k in ('T', 'nll', 'balanced_macro_accuracy', 'oof_above_cosine')}, ensure_ascii=False))
    print('OLD_CONTROL')
    old = s['old_control']
    reference = old.get('result', {})
    print(json.dumps({'name': old.get('name'), 'status': old['status'],
                      'result_scalar_fields': {k: v for k, v in reference.items() if not isinstance(v, (dict, list))},
                      'reference_metrics': {k: v for k, v in reference.get('base12', {}).items() if not isinstance(v, (dict, list))},
                      'nested_keys': {k: list(v) for k, v in reference.items() if isinstance(v, dict)}}, ensure_ascii=False))
    if s['selected_index'] is not None:
        r = s['results'][s['selected_index']]
        print('SELECTED_CLASS_AND_SCENE')
        print(json.dumps({'class_iou': r['class_iou'], 'source_class_iou': s['baseline']['class_iou'],
                          'corrected': r['corrected'], 'damaged': r['damaged'], 'wrong_to_wrong': r['wrong_to_wrong'],
                          'per_scene': {name: {'macro_iou': item['macro_iou'], 'delta': item['macro_iou'] - item['source']['macro_iou'],
                                                'net': sum(item['corrected']) - sum(item['damaged'])}
                                        for name, item in r['per_scene'].items()}}, ensure_ascii=False))


if __name__ == '__main__':
    main()
