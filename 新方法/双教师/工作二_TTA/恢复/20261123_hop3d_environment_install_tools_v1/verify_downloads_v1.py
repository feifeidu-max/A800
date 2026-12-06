"""Read-only integrity verification of the downloaded wheels (zip/tar metadata)."""
import hashlib
import json
import tarfile
import zipfile
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
TAG = 'retry_a1'
DEST = ROOT / ('downloads/hop3d_env_20261123_v1_' + TAG)
REPORT = ROOT / 'reports' / ('env_download_20261123_v1_' + TAG + '_verify.json')
out = {'dest': str(DEST), 'files': []}
for p in sorted(DEST.iterdir()):
    rec = {'name': p.name, 'bytes': p.stat().st_size}
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    rec['sha256'] = h.hexdigest()
    if p.suffix == '.whl':
        try:
            with zipfile.ZipFile(p) as z:
                rec['zip_ok'] = z.testzip() is None
                rec['zip_members'] = len(z.namelist())
                for n in z.namelist():
                    if n.endswith('.dist-info/METADATA'):
                        fields = {}
                        for line in z.read(n).decode('utf-8', errors='replace').splitlines():
                            if line.startswith(('Name:', 'Version:', 'Requires-Python:',
                                                'Requires-Dist:')):
                                k, v = line.split(':', 1)
                                fields.setdefault(k, []).append(v.strip())
                        rec['metadata'] = fields
                        rec['metadata_path'] = n
                        break
        except Exception as exc:
            rec['zip_ok'] = False
            rec['zip_error'] = repr(exc)[:400]
    elif p.name.endswith('.tar.gz'):
        try:
            with tarfile.open(p) as t:
                names = t.getnames()
                rec['tar_ok'] = True
                rec['tar_members'] = len(names)
                rec['tar_head'] = names[:10]
                setup = [n for n in names if n.endswith('/setup.py')]
                rec['has_setup_py'] = bool(setup)
        except Exception as exc:
            rec['tar_ok'] = False
            rec['tar_error'] = repr(exc)[:400]
    out['files'].append(rec)
REPORT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(out, ensure_ascii=False, indent=2))
