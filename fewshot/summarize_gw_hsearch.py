#!/usr/bin/env python3
from __future__ import annotations
import csv, json, re
from pathlib import Path
base = Path('/duqifei/duqifei/fewshot/results/gw_libra_compare_20260627')
entries = [
    (100, 'gw_migration_H100_k5_5epoch'),
    (150, 'gw_migration_H150_k5_5epoch'),
    (180, 'gw_migration_H180_k5_5epoch_timed'),
    (250, 'gw_migration_H250_k5_5epoch'),
    (400, 'gw_migration_H400_k5_5epoch'),
]
rows=[]
for H, tag in entries:
    log_path=base/'logs'/f'{tag}.out'
    status_path=base/'logs'/f'{tag}.status'
    text=log_path.read_text(errors='ignore')
    status=status_path.read_text(errors='ignore') if status_path.exists() else ''
    m=list(re.finditer(r'Epoch: 4, Final mIoU: ([0-9.]+), BASE: ([0-9.]+), NOVEL: ([0-9.]+), hm: ([0-9.]+)', text))
    if not m:
        print('missing metric', H, tag)
        continue
    mm=m[-1]
    e=re.search(r'elapsed_sec=(\d+)', status)
    g=re.search(r'gpu=([^\s]+)', status)
    k=list(re.finditer(r'kmean : ([0-9.]+)', text))
    rows.append({
        'H':H,'tag':tag,'miou':float(mm.group(1)),'base_miou':float(mm.group(2)),
        'novel_miou':float(mm.group(3)),'hm':float(mm.group(4)),
        'elapsed_sec':int(e.group(1)) if e else '', 'gpu':g.group(1).strip() if g else '',
        'kmeans_sec':float(k[-1].group(1)) if k else '',
        'note':'GW-compatible ScanNet20 migration smoke; not native ScanNet200/ScanNet++'
    })
rows=sorted(rows,key=lambda r:r['H'])
with (base/'metrics_per_candidate.csv').open('w', newline='') as f:
    w=csv.DictWriter(f, fieldnames=['H','tag','miou','base_miou','novel_miou','hm','elapsed_sec','gpu','kmeans_sec','note'])
    w.writeheader(); w.writerows(rows)
with (base/'gpu_hours.csv').open('w', newline='') as f:
    w=csv.DictWriter(f, fieldnames=['method','candidate','gpu','elapsed_sec','gpu_hours','kmeans_sec','note'])
    w.writeheader()
    for r in rows:
        w.writerow({'method':'GW_migration','candidate':f'H{r["H"]}','gpu':r['gpu'],'elapsed_sec':r['elapsed_sec'],'gpu_hours':float(r['elapsed_sec'])/3600.0 if r['elapsed_sec']!='' else '', 'kmeans_sec':r['kmeans_sec'], 'note':r['note']})
best=max(rows,key=lambda r:r['hm'])
total=sum(float(r['elapsed_sec'])/3600.0 for r in rows if r['elapsed_sec']!='')
(base/'comparison_summary.csv').write_text('scope,best_H,best_hm,best_miou,best_base,best_novel,total_measured_gpu_hours,notes\n'+f'GW_migration_smoke,{best["H"]},{best["hm"]},{best["miou"]},{best["base_miou"]},{best["novel_miou"]},{total},not_native_scannet200_or_scannetpp\n')
summary={'benchmark_status':'GW-compatible ScanNet20 migration smoke; not native ScanNet200/ScanNet++','rows':rows,'best_by_hm':best,'total_measured_gpu_hours':total,'warning':'Do not compare directly with LiBRA ScanNet200/ScanNet++ full5 metrics.'}
(base/'gw_migration_hsearch_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
print(json.dumps(summary,indent=2,ensure_ascii=False))
