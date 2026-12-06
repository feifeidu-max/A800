#!/usr/bin/env python
"""Read-only alignment of a remote run bundle with the local source snapshot."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    root = Path(__file__).resolve().parent
    files = list(root.glob('*.py')) + list(root.glob('*.sh')) + [root / 'dev_candidates.json']
    result = {p.name: dict(bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
              for p in sorted(files)}
    Path(args.out).write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
