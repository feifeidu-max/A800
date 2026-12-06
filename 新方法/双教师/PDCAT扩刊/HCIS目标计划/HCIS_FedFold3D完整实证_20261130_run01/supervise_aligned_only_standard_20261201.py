#!/usr/bin/env python3
"""Reuse the standard local supervisor for the aligned batch alone."""
import importlib.util
from pathlib import Path
import sys


def validate(snapshot, group):
    if group != 'gpu6' or snapshot.get('schema') != 'hcis_readonly_supervision_standard_v1':
        raise ValueError('aligned supervision snapshot differs')
    tracks = snapshot.get('tracks', [])
    if len(tracks) != 1 or tracks[0].get('id') != 'aligned':
        raise ValueError('aligned supervision track missing or duplicated')
    row = tracks[0]
    if row['state'] not in ('done', 'running', 'waiting', 'failed', 'incomplete'):
        raise ValueError('unknown aligned supervision state')
    if row['state'] == 'done' and row['complete'] != row['total']:
        raise ValueError('aligned completion does not cover all registrations')
    return tracks


def main():
    path = Path(__file__).resolve().with_name('supervise_standard_20261201.py')
    spec = importlib.util.spec_from_file_location('hcis_aligned_supervision_ui', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.validate = validate
    return module.main()


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    raise SystemExit(main())
