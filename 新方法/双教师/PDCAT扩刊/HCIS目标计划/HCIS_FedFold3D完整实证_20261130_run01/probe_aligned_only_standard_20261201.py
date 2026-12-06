#!/usr/bin/env python3
"""Observe the active SC200 aligned batch independently of pending HOP3D work."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time

STAGE = Path('/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP')
BASE = STAGE / 'supervision_standard_20261201.M8BQ0vaz/probe_supervision_standard_20261201.py'
BASE_SHA = '95ca7cc11bfb326d92ef379d8a35c3accfcfa8513d7088e4ec668547c66a5c96'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=('gpu6',), required=True)
    parser.parse_args()
    data = BASE.read_bytes()
    if hashlib.sha256(data).hexdigest() != BASE_SHA:
        raise SystemExit('standard probe identity changed')
    spec = importlib.util.spec_from_file_location('hcis_aligned_standard_probe', BASE)
    base = importlib.util.module_from_spec(spec)
    exec(compile(data, str(BASE), 'exec'), base.__dict__)
    binding = base.load(BASE.with_name('bindings.json'))['aligned']
    stamp = time.time()
    track = base.track_status('aligned', base.stages()['aligned'], binding, stamp)
    print(json.dumps({'schema': 'hcis_readonly_supervision_standard_v1', 'time': stamp,
                      'tracks': [track], 'gpu': base.gpu_status()}, ensure_ascii=True, allow_nan=False))


if __name__ == '__main__':
    main()
