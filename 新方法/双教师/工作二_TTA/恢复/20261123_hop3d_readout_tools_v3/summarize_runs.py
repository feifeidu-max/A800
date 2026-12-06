"""Summarize the latest immutable run artifacts without reading query labels."""
import hashlib
import json
from pathlib import Path
ROOT=Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')
r={'query_gt_read':False,'runs':{}}
for d in sorted((ROOT/'runs').iterdir()):
    if not d.is_dir():continue
    row={}
    for name in ('progress.json','terminal.json','cost.json'):
        p=d/name
        if p.is_file():row[name]=json.loads(p.read_text())
    p=d/'smoke.json'
    if p.is_file():
        val=json.loads(p.read_text())
        row['smoke']={key:val.get(key) for key in ('model_state_before','model_state_after','support_scene',
            'support_points','query_scene','query_points','cpu_gpu_max_abs','source_zero_exact','query_gt_loaded')}
    p=d/'support_manifest.json'
    if p.is_file():
        val=json.loads(p.read_text())
        row['support_manifest']={key:val.get(key) for key in ('points','num_points','classes','class_counts',
            'duplicate_scene_point','class_summary','scene_count','same_pass_checked','mode') if key in val}
        row['support_manifest_keys']=list(val)
    p=d/'selection.json'
    if p.is_file():
        val=json.loads(p.read_text())
        row['selection']={key:val.get(key) for key in ('lambda_rel','temperature','alpha','fold_strategy',
            'fold_count','fit_count','final')}
    p=d/'seal.json'
    if p.is_file():row['seal_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
    r['runs'][d.name]=row
print(json.dumps(r,ensure_ascii=False,indent=2))
