"""Inspect an Overleaf source archive without executing any archive content."""
import argparse
import difflib
import hashlib
import json
import zipfile
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('archive')
parser.add_argument('reference')
parser.add_argument('--extract-to')
args = parser.parse_args()
reference = Path(args.reference)
with zipfile.ZipFile(args.archive) as archive:
    names = archive.namelist()
    result = {'entries': []}
    target = Path(args.extract_to) if args.extract_to else None
    if target:
        target.mkdir(parents=True, exist_ok=False)
    for name in names:
        if name not in {'main.tex', 'fig1.png', 'qualitative.png'}:
            raise ValueError('Unexpected archive member: ' + name)
        data = archive.read(name)
        result['entries'].append({'name': name, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
        if target:
            with (target / name).open('xb') as stream:
                stream.write(data)
        if name == 'main.tex':
            remote = data.decode('utf-8').replace('\r\n', '\n')
            local = reference.read_text(encoding='utf-8').replace('\r\n', '\n')
            result['main_lf_equal'] = remote == local
            if remote != local:
                result['main_diff'] = list(difflib.unified_diff(local.splitlines(), remote.splitlines(), fromfile='local', tofile='cloud', n=3))
print(json.dumps(result, ensure_ascii=False, indent=2))
