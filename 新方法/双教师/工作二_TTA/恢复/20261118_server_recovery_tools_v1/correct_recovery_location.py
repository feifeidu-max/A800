"""Correct only the newly created recovery path after Git Bash argument rewriting."""
import json
import os
from pathlib import Path
compat = Path('/duqifei/duqifei/fewshot/HOP3D')
expected = 'D:/Program Files/Git/chencen005/users/duqifei/work2_recovery_20261118_v1/repo'
actual = os.readlink(str(compat)) if compat.is_symlink() else None
source = Path.home() / 'D:/Program Files/Git/chencen005/users/duqifei/work2_recovery_20261118_v1'
target = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
if actual != expected:
    raise RuntimeError('compatibility link is not the one created by this recovery')
if not source.is_dir() or target.exists():
    raise RuntimeError('refuse unexpected source or existing target')
receipt = json.loads((source/'restore_code_receipt.json').read_text(encoding='utf-8'))
if receipt['remote_recovery_root'] != str(source.relative_to(Path.home())):
    raise RuntimeError('receipt identity mismatch')
source.rename(target)
compat.unlink()
compat.symlink_to(target/'repo',target_is_directory=True)
result={'status':'corrected_local_shell_path_conversion','previous_location':str(source),
        'remote_recovery_root':str(target),'compatibility_path':str(compat),
        'compatibility_target':os.readlink(str(compat)),
        'sealed_manifest_exists':(compat/'dual_teacher_v4/work2_raw_four_settings_20261109/plans_v1/manifest.json').is_file()}
with (target/'restore_path_correction_receipt.json').open('x',encoding='utf-8') as stream:
    json.dump(result,stream,ensure_ascii=False,indent=2)
print(json.dumps(result,ensure_ascii=False,indent=2))
