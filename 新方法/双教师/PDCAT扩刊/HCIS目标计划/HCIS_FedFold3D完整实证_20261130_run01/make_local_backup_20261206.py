#!/usr/bin/env python3
"""Curated local backup for the public A800 recovery repo.

Copies code / docs / small result files from C:/Ai/a800 into a fresh git
working tree, excluding models, archives, credentials and manuscript folders.
"""
import fnmatch
import json
import os
import re
import shutil
import sys

SRC = r'C:\Ai\a800'
DST = r'C:\Ai\a800_github_backup_20261206'

EXCLUDE_DIRS = {
    '.git', 'overleaf_work', 'figures', 'scientific_illustrator_output',
    'poster_1125', 'tmp', '__pycache__', '.venv', 'venv', 'envs',
    'node_modules', 'site-packages', 'third_party', 'TinyTeX',
    '.ipynb_checkpoints', '.render-profile', '._measure-profile',
    'drawio_profile', '.cache',
}
EXCLUDE_PREFIXES = (
    r'新方法\双教师\ICASSP2027投稿',
    r'新方法\双教师\HCIS2026投稿',
    r'新方法\双教师\PTCAD投稿',
    r'新方法\双教师\PDCAT扩刊\HCIS_FedFold3D_Manuscript_20261201',
    r'新方法\双教师\论文准备',
)
EXCLUDE_NAME_GLOBS = (
    '*cookie*', '*token*', '*secret*', '*credential*', '*password*',
    '*passwd*', '*.key', '*.pem', 'id_rsa*', '*askpass*', '*proxy*.sh',
    'hosts.yml', '.netrc',
)
INCLUDE_EXT = {
    '.py', '.sh', '.md', '.txt', '.json', '.jsonl', '.csv', '.yaml', '.yml',
    '.toml', '.cfg', '.ini', '.c', '.h', '.cpp', '.cu', '.bat', '.ps1', '.sql',
}
SIZE_LIMITS = {
    '.json': 10 << 20, '.jsonl': 10 << 20, '.csv': 10 << 20,
    '.txt': 10 << 20, '.md': 10 << 20, '.py': 5 << 20, '.sh': 5 << 20,
}
SECRET_PATTERNS = (
    re.compile(rb'-----BEGIN [A-Z ]*PRIVATE KEY-----'),
    re.compile(rb'ghp_[A-Za-z0-9]{20,}'),
    re.compile(rb'github_pat_[A-Za-z0-9_]{20,}'),
    re.compile(rb'AKIA[0-9A-Z]{16}'),
    re.compile(rb'sessionid='),
    re.compile(rb'csrftoken='),
)


def excluded(rel):
    for prefix in EXCLUDE_PREFIXES:
        if rel == prefix or rel.startswith(prefix + os.sep):
            return True
    parts = rel.split(os.sep)
    for part in parts[:-1]:
        if part in EXCLUDE_DIRS:
            return True
    name = parts[-1]
    return any(fnmatch.fnmatch(name.lower(), pattern) for pattern in EXCLUDE_NAME_GLOBS)


def main():
    if os.path.exists(DST):
        raise SystemExit('backup target already exists: ' + DST)
    os.makedirs(DST)
    copied = 0
    copied_bytes = 0
    skipped_secret = []
    skipped_big = []
    per_ext = {}
    for dirpath, dirnames, filenames in os.walk(SRC):
        rel_dir = os.path.relpath(dirpath, SRC)
        if rel_dir == '.':
            rel_dir = ''
        dirnames[:] = sorted(name for name in dirnames if name not in EXCLUDE_DIRS
                             and not excluded(os.path.join(rel_dir, name)))
        for name in sorted(filenames):
            ext = os.path.splitext(name)[1].lower()
            if ext not in INCLUDE_EXT:
                continue
            rel = os.path.join(rel_dir, name)
            if excluded(rel):
                continue
            src = os.path.join(dirpath, name)
            size = os.path.getsize(src)
            limit = SIZE_LIMITS.get(ext, 5 << 20)
            if size > limit:
                skipped_big.append((rel, size))
                continue
            try:
                with open(src, 'rb') as stream:
                    head = stream.read(min(size, 4 << 20))
            except OSError:
                continue
            if any(pattern.search(head) for pattern in SECRET_PATTERNS):
                skipped_secret.append(rel)
                continue
            dst = os.path.join(DST, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            copied += 1
            copied_bytes += size
            per_ext[ext] = per_ext.get(ext, 0) + 1
    stats = {'files': copied, 'bytes': copied_bytes, 'source': SRC,
             'per_extension': per_ext,
             'skipped_secret_hits': skipped_secret,
             'skipped_over_size': [{'path': p, 'bytes': b} for p, b in skipped_big]}
    with open(os.path.join(DST, 'BACKUP_STATS.json'), 'w', encoding='utf-8') as stream:
        json.dump(stats, stream, ensure_ascii=False, indent=1)
        stream.write('\n')
    print(json.dumps({'files': copied, 'mb': round(copied_bytes / 1048576, 1),
                      'secret_skips': len(skipped_secret),
                      'size_skips': len(skipped_big)}, ensure_ascii=True))


if __name__ == '__main__':
    main()
