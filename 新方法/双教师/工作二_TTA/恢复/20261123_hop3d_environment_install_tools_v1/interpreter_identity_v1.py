"""Prove which interpreter resolved the receipt versions; compare a2 vs a3."""
import datetime
import json
import subprocess
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
ENV = ROOT / 'envs/pointcept'
REPORT = ROOT / 'reports/env_interpreter_identity_20261123_v1_a1.json'
if REPORT.exists():
    raise SystemExit('refusing to overwrite %s' % REPORT)
ident_code = (
    'import json,sys,importlib.metadata as m\n'
    'd={"executable":sys.executable,"version":sys.version,"prefix":sys.prefix,'
    '"base_prefix":sys.base_prefix,"metadata_file":m.__file__}\n'
    'import torch\n'
    'd["torch_file"]=torch.__file__;d["torch_version"]=torch.__version__;'
    'd["torch_cuda"]=torch.version.cuda\n'
    'd["metadata_torch"]=m.version("torch");d["metadata_numpy"]=m.version("numpy");'
    'd["metadata_spconv"]=m.version("spconv-cu118")\n'
    'print(json.dumps(d))\n')
env_run = subprocess.run([str(ENV / 'bin/python'), '-I', '-B', '-c', ident_code],
                         capture_output=True, text=True, timeout=120,
                         env=dict(__import__('os').environ, CUDA_VISIBLE_DEVICES=''))
system_code = ('import json,sys,importlib.metadata as m\n'
               'd={"executable":sys.executable,"version":sys.version,'
               '"metadata_file":m.__file__}\n'
               'try:\n'
               '    d["metadata_torch"]=m.version("torch");d["metadata_numpy"]=m.version("numpy")\n'
               'except Exception as e:\n'
               '    d["metadata_error"]=repr(e)\n'
               'print(json.dumps(d))\n')
sys_run = subprocess.run(['/usr/bin/python3', '-I', '-B', '-c', system_code],
                         capture_output=True, text=True, timeout=120)
a2 = json.loads((ROOT / 'reports/env_final_receipt_20261123_v1_a2.json').read_text())
a3 = json.loads((ROOT / 'reports/env_final_receipt_20261123_v1_a3.json').read_text())
out = {
    'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'venv_interpreter': {'returncode': env_run.returncode,
                         'json': json.loads(env_run.stdout) if env_run.returncode == 0 else None,
                         'stderr': env_run.stderr[:1500]},
    'relay_interpreter': {'returncode': sys_run.returncode,
                          'json': json.loads(sys_run.stdout) if sys_run.returncode == 0 else None,
                          'stderr': sys_run.stderr[:1500]},
    'a2_receipt': {'path': str(ROOT / 'reports/env_final_receipt_20261123_v1_a2.json'),
                   'key_versions': a2.get('key_versions'),
                   'version_probe_interpreter': a2.get('version_probe_interpreter'),
                   'defect': 'a2 key_versions were resolved by the relay interpreter '
                             'importlib.metadata, not the venv'},
    'a3_receipt': {'path': str(ROOT / 'reports/env_final_receipt_20261123_v1_a3.json'),
                   'key_versions': a3.get('key_versions'),
                   'version_probe_interpreter': a3.get('version_probe_interpreter'),
                   'pip_check': a3.get('pip_check', {}).get('stdout')},
    'cpu_check_log': {'path': str(ROOT / 'logs/env_cpu_check_20261123_v1_a2.log'),
                      'bytes': (ROOT / 'logs/env_cpu_check_20261123_v1_a2.log').stat().st_size},
}
REPORT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(out, ensure_ascii=False, indent=2))
