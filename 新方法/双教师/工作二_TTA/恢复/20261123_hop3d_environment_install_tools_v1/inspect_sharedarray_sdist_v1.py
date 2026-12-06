"""Read-only inspection of the official SharedArray sdist and build toolchain."""
import json
import subprocess
import sysconfig
import tarfile
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
SDIST = ROOT / ('downloads/hop3d_env_20261123_v1_retry_a1/'
                'SharedArray-3.2.4.tar.gz')
out = {'sdist': str(SDIST), 'bytes': SDIST.stat().st_size}
with tarfile.open(SDIST) as t:
    names = t.getnames()
    out['members'] = names
    for member in names:
        if member.endswith('/setup.py') or member == 'setup.py':
            data = t.extractfile(member).read().decode('utf-8', errors='replace')
            out['setup_py_member'] = member
            out['setup_py_lines'] = data.splitlines()[:160]
        if member.endswith('/pyproject.toml') or member == 'pyproject.toml':
            out['pyproject'] = t.extractfile(member).read().decode('utf-8', errors='replace')[:2000]
        if member.endswith('/PKG-INFO') or member == 'PKG-INFO':
            out['pkg_info'] = t.extractfile(member).read().decode('utf-8', errors='replace')[:1500]

py = ROOT / 'envs/pointcept/bin/python'
inc = subprocess.run([str(py), '-I', '-B', '-c',
                      'import sysconfig;print(sysconfig.get_paths()["include"])'],
                     capture_output=True, text=True)
out['python_include'] = inc.stdout.strip()
out['python_h_exists'] = Path(inc.stdout.strip(), 'Python.h').is_file() if inc.stdout.strip() else None
for cc in ('gcc', 'cc', 'g++'):
    r = subprocess.run([cc, '--version'], capture_output=True, text=True)
    out[cc] = {'rc': r.returncode, 'stdout': r.stdout.splitlines()[:2], 'stderr': r.stderr[:200]}
print(json.dumps(out, ensure_ascii=False, indent=2))
