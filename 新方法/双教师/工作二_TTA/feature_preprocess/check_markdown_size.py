#!/usr/bin/env python3
"""Check actual UTF-8 file sizes against the workspace Markdown preview limit."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent.parent


def main():
    files = [(path.stat().st_size, path) for path in ROOT.rglob('*.md') if path.is_file()]
    files.sort(key=lambda row: row[0], reverse=True)
    over = [dict(path=str(p), bytes=n) for n, p in files if n >= 240000]
    print(json.dumps(dict(markdown_count=len(files), limit_bytes=240000,
                         oversized=over, largest=[dict(path=str(p), bytes=n) for n, p in files[:5]]), ensure_ascii=False))
    return 1 if over else 0


if __name__ == '__main__':
    raise SystemExit(main())
