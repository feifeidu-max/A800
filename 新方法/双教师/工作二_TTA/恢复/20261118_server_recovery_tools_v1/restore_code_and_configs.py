"""Restore verified code/config bytes into a fresh persistent recovery root."""
import argparse
import base64
import hashlib
import json
import subprocess
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--package',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--remote-root',required=True)
    a=p.parse_args()
    out=Path(a.out)
    if out.exists(): raise RuntimeError('refuse existing local output')
    out.mkdir(parents=True)
    base=Path(a.package)/'payload/raw_four_settings'
    ledger=json.loads((base/'plans_v1/source_ledger.json').read_text(encoding='utf-8'))
    payload={}
    for path in sorted(base.rglob('*')):
        if path.is_file():
            raw=path.read_bytes()
            payload[path.relative_to(base).as_posix()]={'data':base64.b64encode(raw).decode(),
                'sha256':hashlib.sha256(raw).hexdigest()}
    code='''import base64,hashlib,json,os
from pathlib import Path
root=Path(REMOTE_ROOT)
if root.exists(): raise RuntimeError('refuse existing recovery root')
for candidate in (Path('/duqifei/duqifei/fewshot/HOP3D'),root):
    if candidate.exists() or candidate.is_symlink():
        raise RuntimeError('refuse preexisting compatibility target: '+str(candidate))
root.mkdir(parents=True,exist_ok=False)
repo=root/'repo'
raw=repo/'dual_teacher_v4/work2_raw_four_settings_20261109'
raw.mkdir(parents=True)
files=PAYLOAD
for relative,item in files.items():
    data=base64.b64decode(item['data'],validate=True)
    if hashlib.sha256(data).hexdigest()!=item['sha256']: raise RuntimeError(relative)
    target=raw/relative
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('xb') as stream: stream.write(data)
    if hashlib.sha256(target.read_bytes()).hexdigest()!=item['sha256']: raise RuntimeError(relative)
ledger=LEDGER
configs=[]
for key,entry in sorted(ledger['entries'].items()):
    source=Path(entry['original_config_path'])
    data=source.read_bytes()
    if hashlib.sha256(data).hexdigest()!=entry['config_sha256']: raise RuntimeError('original config mismatch '+key)
    target=raw/'source_v1'/Path(entry['config_path']).name
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest()!=entry['config_sha256']: raise RuntimeError('config conflict')
    else:
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as stream:stream.write(data)
    configs.append({'key':key,'sha256':entry['config_sha256']})
(raw/'jobs').mkdir(exist_ok=True)
(raw/'runs').mkdir(exist_ok=True)
compat=Path('/duqifei/duqifei/fewshot/HOP3D')
compat.parent.mkdir(parents=True,exist_ok=True)
compat.symlink_to(repo,target_is_directory=True)
receipt={'status':'code_and_configs_restored_only','remote_recovery_root':str(root),
         'repo':str(repo),'compat_path':str(compat),'files_restored':len(files),
         'configs':configs,'no_training_weights_modified':True,
         'run_archive_directories_may_be_partial':True}
with (root/'restore_code_receipt.json').open('x',encoding='utf-8') as stream:
    json.dump(receipt,stream,ensure_ascii=False,indent=2)
print(json.dumps(receipt,ensure_ascii=False,indent=2))
'''.replace('REMOTE_ROOT',repr(a.remote_root)).replace('PAYLOAD',repr(payload)).replace('LEDGER',repr(ledger))
    result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=20','a800','/usr/bin/python3 -I -B -'],
                           input=code.encode('utf-8'),stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=180)
    (out/'stdout.txt').write_bytes(result.stdout)
    (out/'stderr.txt').write_bytes(result.stderr)
    print(result.stdout.decode('utf-8',errors='replace'))
    if result.stderr:print(result.stderr.decode('utf-8',errors='replace'),file=sys.stderr)
    return result.returncode

if __name__=='__main__':raise SystemExit(main())
