"""Create explicit paired thesis tables from complete, fixed registry scores.

Trial statistics average the two training seeds within each support trial first.
This reports support-sampling variation on a shared validation set, not independent
query domains or point-level statistical significance.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics

METRICS=('base','novel','all','hm')


def stats(values):
    return dict(mean=statistics.mean(values),sample_std=statistics.stdev(values) if len(values)>1 else None,
                min=min(values),max=max(values),values=values)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--score',required=True)
    ap.add_argument('--out',required=True)
    args=ap.parse_args()
    score_path=Path(args.score)
    report=json.loads(score_path.read_text(encoding='utf-8'))
    assert report['status']=='complete' and report['completed_original_scenes']==50
    output=Path(args.out)
    output.mkdir(parents=True,exist_ok=False)
    lookup={}
    for model in report['models']:
        key=(model['candidate'],model['shot'],model['trial'],model['seed'])
        assert key not in lookup
        lookup[key]=model
    candidates=sorted({key[0] for key in lookup})
    trial_rows=[]
    for candidate in candidates:
        for shot in (1,5):
            for trial in range(1,6):
                keys=[(candidate,shot,trial,seed) for seed in (20261106,20261107)]
                if all(k in lookup for k in keys):
                    rows=[lookup[k] for k in keys]
                    trial_rows.append(dict(candidate=candidate,shot=shot,trial=trial,
                        **{k:statistics.mean(r['metrics_percent'][k] for r in rows) for k in METRICS}))
                elif any(k in lookup for k in keys):
                    raise ValueError('Missing training seed for '+str(keys))
    groups=defaultdict(list)
    for row in trial_rows: groups[(row['candidate'],row['shot'])].append(row)
    summaries=[]
    for (candidate,shot),rows in sorted(groups.items()):
        rows.sort(key=lambda r:r['trial'])
        summaries.append(dict(candidate=candidate,shot=shot,trials=[r['trial'] for r in rows],
            all_five_trials=len(rows)==5,**{k:stats([r[k] for r in rows]) for k in METRICS}))
    # Explicit comparisons were registered before query scoring; do not pick favorable pairs.
    comparisons=[]
    for method,baseline,label in [('LF0','B2_ORTH','完整特征线性头对原型适配基线'),
                                  ('LF01','LF0','固定概率质量保护的净作用'),
                                  ('LF01','B2_ORTH','保护线性头对原型适配基线')]:
        for shot in (1,5):
            values=[]
            for trial in range(1,6):
                pairs=[]
                for seed in (20261106,20261107):
                    a,b=lookup.get((method,shot,trial,seed)),lookup.get((baseline,shot,trial,seed))
                    if a is None or b is None:continue
                    assert a['cache_identity_sha256']==b['cache_identity_sha256']
                    pairs.append(dict(seed=seed,**{k:a['metrics_percent'][k]-b['metrics_percent'][k] for k in METRICS}))
                if pairs:
                    assert len(pairs)==2
                    values.append(dict(trial=trial,seeds=pairs,**{k:statistics.mean(r[k] for r in pairs) for k in METRICS}))
            if values:
                comparisons.append(dict(method=method,baseline=baseline,label=label,shot=shot,trials=values,
                    all_five_trials=len(values)==5,
                    trial_mean_HM_positive=sum(r['hm']>0 for r in values),
                    both_seeds_HM_positive=sum(all(s['hm']>0 for s in r['seeds']) for r in values),
                    **{k:stats([r[k] for r in values]) for k in METRICS}))
    summary=dict(schema='thesis_fixed_confirmation_tables_v1',score_sha256=hashlib.sha256(score_path.read_bytes()).hexdigest(),
        policy='Average two training seeds within each support trial, then mean and sample SD across trials; query shared.',
        summaries=summaries,predeclared_comparisons=comparisons,trial_rows=trial_rows,
        query_history=report['query_history'],no_significance_claim=True)
    (output/'tables.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    with (output/'per_trial.csv').open('w',newline='',encoding='utf-8-sig') as handle:
        writer=csv.DictWriter(handle,fieldnames=['candidate','shot','trial']+list(METRICS))
        writer.writeheader();writer.writerows(trial_rows)
    def fmt(value):
        return '%.3f ± %.3f'%(value['mean'],value['sample_std']) if value['sample_std'] is not None else '%.3f（单trial）'%value['mean']
    lines=['# 毕业论文固定确认实验表','','先在每个trial内平均两个训练种子，再计算trial间均值和样本标准差。所有trial共享既有50场景验证集。','',
           '| 方法 | shot | trials | Base | Novel | All | HM |','|---|---:|---|---:|---:|---:|---:|']
    for row in summaries:
        lines.append('| %s | %d | %s | %s |'%(row['candidate'],row['shot'],','.join(map(str,row['trials'])),' | '.join(fmt(row[k]) for k in METRICS)))
    lines+=['','## 预先登记的配对比较','','差值为百分点；正trial数量只是描述性稳定性，不是显著性检验。','',
            '| 比较 | shot | Base变化 | Novel变化 | All变化 | HM变化 | trial平均HM为正 | 双seed均正 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in comparisons:
        lines.append('| %s−%s | %d | %s | %d/%d | %d/%d |'%(row['method'],row['baseline'],row['shot'],
            ' | '.join(fmt(row[k]) for k in METRICS),row['trial_mean_HM_positive'],len(row['trials']),row['both_seeds_HM_positive'],len(row['trials'])))
    lines+=['','未提供完整五trial者不得列为完整主表；未提供两个seed者直接报错。独立计分的每类/源私有错误与成本见输入score产物。']
    (output/'主表与配对比较.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(output=str(output),summary_rows=len(summaries),comparisons=len(comparisons)),ensure_ascii=False))


if __name__=='__main__':
    main()
