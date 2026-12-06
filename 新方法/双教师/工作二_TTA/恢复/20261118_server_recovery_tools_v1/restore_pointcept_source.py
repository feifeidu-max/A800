"""Copy surviving Pointcept code into the newly created recovery repository."""
import hashlib
import json
import shutil
import sys
from pathlib import Path
request=json.load(sys.stdin)
ledger=request['entries']
root=Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
repo=root/'repo'
source=Path('/chencen005/users/duqifei/from_home/fewshot/HOP3D_gpu_matched_6059377_20260720_v1')
if not (source/'pointcept').is_dir():raise RuntimeError('missing surviving code source')
for name in ('pointcept','libs','configs','tools'):
    src,dst=source/name,repo/name
    if dst.exists():raise RuntimeError('refuse existing destination '+str(dst))
    if src.is_dir():shutil.copytree(src,dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__','.git'))
# Replace the copied transform with the known sealed original, preserving the candidate copy.
original=repo/'dual_teacher_v4/work2_raw_four_settings_20261109/bundle_v1/实验记录/20261109_scannetpp_raw/source_inverse_readonly_attempt1/transform.py'
destination=repo/'pointcept/datasets/transform.py'
copy_before=root/'source_candidate_transform_before_repair.py'
with copy_before.open('xb') as stream:stream.write(destination.read_bytes())
data=original.read_bytes()
if hashlib.sha256(data).hexdigest()!='96102149811374dd7420c2d588d25aa5f4da9269605d627f1cb3f9bbbfb362f7':raise RuntimeError('sealed transform mismatch')
with destination.open('wb') as stream:stream.write(data)
expected={}
for entry in ledger.values():expected.update(entry['source_sha256'])
checked=[]
for relative,want in sorted(expected.items()):
    target=repo/relative
    actual=hashlib.sha256(target.read_bytes()).hexdigest()
    if actual!=want:raise RuntimeError('source mismatch '+relative)
    checked.append({'path':relative,'sha256':actual})
result={'status':'source_checkout_restored_key_identities_verified','source_candidate':str(source),
        'repo':str(repo),'key_files':checked,'full_tree_original_identity_claimed':False}
with (root/'source_restore_receipt.json').open('x',encoding='utf-8') as stream:json.dump(result,stream,ensure_ascii=False,indent=2)
for directory in ('incoming','datasets','logs','downloads','scripts','reports','backups'):(root/directory).mkdir(exist_ok=True)
print(json.dumps(result,ensure_ascii=False,indent=2))
