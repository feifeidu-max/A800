"""Fetch a hash-indexed archive of completed experiment metadata, never model/data files."""
import argparse
import hashlib
import io
import json
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath

REMOTE=r'''
import hashlib,io,json,sys,tarfile
from pathlib import Path
root=Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')
assert (root/'jobs/evaluate_all20_a1/done.json').is_file()
assert json.loads((root/'jobs/evaluate_all20_a1/done.json').read_text())['status']=='complete'
allowed={'seal.json','metrics.json','confusion.npz','audit.json','gt_identity.json','input_identity.json',
         'selection.json','cost.json','runtime.json','smoke.json','identity.json','plan.json',
         'support_manifest.json','hop3d_provenance.json','bootstrap.json','terminal.json'}
items=[]
for folder in sorted((root/'runs').iterdir()):
    if not folder.is_dir() or folder.is_symlink():continue
    for name in sorted(allowed):
        path=folder/name
        if path.is_file() and not path.is_symlink():
            assert path.stat().st_size<=3000000
            items.append(path)
for job in sorted((root/'jobs').iterdir()):
    if not job.is_dir() or job.is_symlink():continue
    for name in ('done.json','submitted.json','gpu_before.json'):
        path=job/name
        if path.is_file() and not path.is_symlink():items.append(path)
for path in sorted((root/'reports').rglob('*')):
    if path.is_file() and not path.is_symlink() and path.suffix in ('.json','.md','.txt'):
        assert path.stat().st_size<=5000000
        items.append(path)
for name in ('manifest.json','manifest.sha256','source_ledger.json','source_inventory.json',
             'baseline_sources.json','source_equivalence.json','protocol_v2_supplement.md',
             'visualization_alias_evidence.json'):
    path=root/'plans_v1'/name
    if path.is_file() and not path.is_symlink():items.append(path)
items.append(root/'protocol_v1.md')
files=[];total=0
for path in items:
    raw=path.read_bytes();total+=len(raw)
    assert total<=100000000
    files.append((path.relative_to(root).as_posix(),raw,hashlib.sha256(raw).hexdigest()))
index={'schema_version':1,'root':str(root),'data_labels_and_checkpoints_excluded':True,
       'files':[{'member':name,'bytes':len(raw),'sha256':digest} for name,raw,digest in files],
       'total_uncompressed_bytes':total,'file_count':len(files)}
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as archive:
    for name,raw,digest in files:
        info=tarfile.TarInfo(name);info.size=len(raw);info.mode=0o600
        archive.addfile(info,io.BytesIO(raw))
    raw=json.dumps(index,ensure_ascii=False,indent=2).encode('utf-8')
    info=tarfile.TarInfo('artifact_index.json');info.size=len(raw);info.mode=0o600
    archive.addfile(info,io.BytesIO(raw))
'''


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    a=p.parse_args()
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=False)
    downloaded=out/'download'
    downloaded.mkdir(exist_ok=False)
    target=downloaded/'hop3d_small_artifacts.tar.gz'
    command='/usr/bin/python3 -I -B -c '+shlex.quote(REMOTE)
    with target.open('xb') as stdout,(out/'stderr.txt').open('xb') as stderr:
        cp=subprocess.run(['ssh','-o','ConnectTimeout=20','a800',command],stdout=stdout,stderr=stderr,timeout=180)
    if cp.returncode:
        raise RuntimeError('metadata archive transfer failed: '+str(cp.returncode))
    extracted=out/'extracted'
    extracted.mkdir(exist_ok=False)
    members={}
    total=0
    with tarfile.open(str(target),'r:gz') as archive:
        for member in archive:
            relative=PurePosixPath(member.name)
            if (not member.isfile() or relative.is_absolute() or '..' in relative.parts
                    or '\\' in member.name or member.name in members or member.size>5000000):
                raise ValueError('unsafe archive member: '+member.name)
            total+=member.size
            if total>105000000:
                raise ValueError('archive exceeds declared limit')
            stream=archive.extractfile(member)
            raw=stream.read()
            if len(raw)!=member.size:
                raise ValueError('truncated member')
            dest=extracted.joinpath(*relative.parts)
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('xb') as f:f.write(raw)
            members[member.name]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
    index=json.loads((extracted/'artifact_index.json').read_text(encoding='utf-8'))
    expected={row['member']:{'bytes':row['bytes'],'sha256':row['sha256']} for row in index['files']}
    actual={k:v for k,v in members.items() if k!='artifact_index.json'}
    if actual!=expected or len(expected)!=index['file_count']:
        raise ValueError('archive index/bytes/hash mismatch')
    receipt={'status':'complete','members_verified':len(expected),'archive_bytes':target.stat().st_size,
             'archive_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
             'uncompressed_bytes':index['total_uncompressed_bytes'],
             'scripts_or_downloaded_source_executed':False,'query_gt_read':False}
    with (out/'receipt.json').open('x',encoding='utf-8') as f:json.dump(receipt,f,ensure_ascii=False,indent=2)
    print(json.dumps(receipt,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
