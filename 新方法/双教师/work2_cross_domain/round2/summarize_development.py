"""Summarize fixed support-development evidence; never choose by query metrics."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('summary')
    ap.add_argument('--out')
    args=ap.parse_args()
    summary=json.loads(Path(args.summary).read_text(encoding='utf-8'))
    data={k:v for k,v in summary.items() if k!='summary_sha256'}
    hashed=hashlib.sha256(json.dumps(data,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    assert hashed==summary['summary_sha256']
    assert summary['status']=='complete' and summary['completed']==48
    rows=[]
    for name, result in summary['candidates'].items():
        seeds=list(result['oof_by_seed'].values())
        row=dict(candidate=name,accuracy=[s['macro_positive_accuracy'] for s in seeds],
            ce=[s['macro_positive_ce'] for s in seeds],mass_loss=[s['proxy_mass_loss'] for s in seeds],
            takeover=[s['proxy_takeover'] for s in seeds],
            mean_accuracy=sum(s['macro_positive_accuracy'] for s in seeds)/len(seeds),
            checks=summary['selection']['checks_by_candidate'][name])
        rows.append(row)
    report=dict(status=summary['status'],complete_runs=summary['completed'],summary_hash_valid=True,
        seconds=summary['elapsed_seconds'],selection=summary['selection'],candidates=rows)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if args.out:
        with Path(args.out).open('x',encoding='utf-8') as f:
            json.dump(report,f,ensure_ascii=False,indent=2)


if __name__=='__main__':
    main()
