"""Freeze authored code and read-only evidence before deploying a new stage."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    out = Path(args.out).resolve()
    if args.verify:
        manifest = json.loads((out / 'deployment_manifest.json').read_text(encoding='utf-8'))
        bad = [name for name, expected in manifest['files'].items()
               if not (out / name).is_file() or digest(out / name) != expected]
        print(json.dumps({'deployment_verified': not bad, 'mismatches': bad,
                          'file_count': len(manifest['files'])}, ensure_ascii=False))
        return 1 if bad else 0
    root = Path(__file__).resolve().parent
    for source in root.glob('*.py'):
        ast.parse(source.read_text(encoding='utf-8'), filename=str(source), feature_version=(3, 8))
    out.mkdir(parents=True, exist_ok=False)
    selected = sorted(root.glob('*.py')) + [root / 'execution_spec.json', root / 'execution_spec_gpu.json']
    evidence = root / 'evidence'
    selected += sorted(evidence.glob('*.json'))
    selected += sorted((evidence / 'remote_registration_20261106').glob('*.txt'))
    selected += sorted((evidence / 'source_snapshot_20261106').glob('*.py'))
    hashes = {}
    for source in selected:
        relative = source.relative_to(root)
        target = out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        before = digest(source)
        shutil.copyfile(str(source), str(target))
        if digest(source) != before or digest(target) != before:
            raise RuntimeError('Source changed while copying: ' + str(relative))
        hashes[relative.as_posix()] = before
    manifest = dict(schema='cross_domain_deployment_v1', created_unix=time.time(), files=hashes)
    (out / 'deployment_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps({'snapshot': str(out), 'files': len(hashes)}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
