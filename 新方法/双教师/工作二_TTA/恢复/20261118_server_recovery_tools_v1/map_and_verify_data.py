"""Verify recovered data geometry and register explicit path mappings in a new ledger."""
import copy
import hashlib
import json
import sys
import time
from pathlib import Path
root=Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
original=root/'repo/dual_teacher_v4/work2_raw_four_settings_20261109'
ledger=json.loads((original/'plans_v1/source_ledger.json').read_text(encoding='utf-8'))
newroot=root/'execution_v1'
if newroot.exists():raise RuntimeError('refuse existing recovery execution root')
newroot.mkdir()
(newroot/'plans_v1').mkdir()
report={'source_ledger_sha256':hashlib.sha256((original/'plans_v1/source_ledger.json').read_bytes()).hexdigest(),
        'path_mappings':{},'support_checks':[],'geometry_checks':[],'train_counts':{},'query_gt_read':False}
new=copy.deepcopy(ledger)
public=Path('/chencen005/server_management/datasets/public')
for dataset,folder in (('sc200','ScanNet200'),('scpp','ScanNetpp')):
    data=public/folder
    if not data.is_dir():raise RuntimeError('missing recovered public dataset')
    report['path_mappings']['/datasets/public/'+folder]=str(data)
    link=root/'datasets'/folder
    if link.exists() or link.is_symlink():raise RuntimeError('refuse existing data link')
    link.symlink_to(data,target_is_directory=True)
    repo_link=root/'repo/data'/folder
    repo_link.parent.mkdir(exist_ok=True)
    if repo_link.exists() or repo_link.is_symlink():raise RuntimeError('refuse existing repo data link')
    repo_link.symlink_to(data,target_is_directory=True)
    split='train' if dataset=='sc200' else 'train_grid1mm_chunk6x6_stride3x3'
    report['train_counts'][dataset]={'split':split,'scenes':sum(p.is_dir() for p in (data/split).iterdir()),
                                   'val_scenes':sum(p.is_dir() for p in (data/'val').iterdir())}
seen=set()
for key,entry in sorted(new['entries'].items()):
    old=entry['data_root']
    data=Path(report['path_mappings'][old])
    original_support=entry['support_path']
    support=data/Path(original_support).name
    actual=hashlib.sha256(support.read_bytes()).hexdigest()
    if actual!=entry['support_sha256']:raise RuntimeError('support SHA mismatch '+key)
    report['support_checks'].append({'key':key,'path':str(support),'sha256':actual,'match':True})
    entry['data_root']=str(data)
    entry['support_path']=str(support)
    for scene,kinds in sorted(entry['query_geometry'].items()):
        if (entry['dataset'],scene) in seen:continue
        seen.add((entry['dataset'],scene))
        for kind,identity in sorted(kinds.items()):
            if kind not in ('coord','normal','color'):raise RuntimeError('unexpected query field')
            path=data/'val'/scene/(kind+'.npy')
            h=hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
            actual=h.hexdigest()
            if actual!=identity['sha256'] or path.stat().st_size!=identity['bytes']:
                raise RuntimeError('query geometry changed '+str(path))
            report['geometry_checks'].append({'dataset':entry['dataset'],'scene':scene,'kind':kind,'sha256':actual,'bytes':identity['bytes']})
new['recovery_provenance']={'source_ledger_sha256':report['source_ledger_sha256'],'path_mappings':report['path_mappings'],
    'note':'New execution ledger with explicit location changes only; sealed original ledger preserved. Checkpoint/config/support bytes and query geometry identities unchanged.'}
raw=(json.dumps(new,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode('utf-8')
with (newroot/'plans_v1/source_ledger.json').open('xb') as stream:stream.write(raw)
report.update(status='geometry_and_support_identical_paths_mapped',recovery_ledger_sha256=hashlib.sha256(raw).hexdigest(),
              geometry_files=len(report['geometry_checks']),support_files=len(report['support_checks']))
with (root/'reports/data_identity_verified.json').open('x',encoding='utf-8') as stream:json.dump(report,stream,ensure_ascii=False,indent=2)
print(json.dumps({k:v for k,v in report.items() if k not in ('support_checks','geometry_checks')},ensure_ascii=False,indent=2))
