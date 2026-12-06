#!/usr/bin/env python3
"""Display compact fixed B2 results without modifying selection or metrics."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('summary')
    args = p.parse_args()
    s = json.loads(Path(args.summary).read_text(encoding='utf-8'))
    print(json.dumps({k: v for k, v in s.items() if not isinstance(v, (list, dict))}, ensure_ascii=False))
    print('BASELINE', s['baseline']['macro_iou'])
    for r in s['results'] + s['pure_diagnostics']:
        info = {k: r[k] for k in ('index', 'representation', 'readout', 'beta', 'macro_iou')}
        info.update(delta_source=r['macro_iou']-s['baseline']['macro_iou'], corrected=sum(r['corrected']), damaged=sum(r['damaged']),
                    net=sum(r['corrected'])-sum(r['damaged']))
        print(json.dumps(info, ensure_ascii=False))
    print('SUMMARY_KEYS', list(s))
    for key in ('calibration', 'support_oof', 'old_reference', 'old_control'):
        if key not in s:
            continue
        v = s[key]
        if isinstance(v, list):
            print(key, json.dumps([{k: val for k, val in row.items() if k not in ('cm', 'balanced_cm', 'class_accuracy', 'balanced_class_accuracy', 'class_mean_norm')} for row in v], ensure_ascii=False))
        else:
            print(key, json.dumps({k: val for k, val in v.items() if not isinstance(val, (list, dict))}, ensure_ascii=False))


if __name__ == '__main__':
    main()
