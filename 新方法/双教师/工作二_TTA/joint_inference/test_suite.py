#!/usr/bin/env python
"""Persist real unittest results, including counts and failures."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import unittest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    root = Path(__file__).resolve().parent
    started = time.time()
    suite = unittest.defaultTestLoader.discover(str(root), pattern='test_*.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    data = dict(started_unix=started, finished_unix=time.time(), tests_run=result.testsRun,
                success=result.wasSuccessful(),
                failures=[dict(test=str(t), traceback=err) for t, err in result.failures],
                errors=[dict(test=str(t), traceback=err) for t, err in result.errors],
                skipped=[dict(test=str(t), reason=r) for t, r in result.skipped],
                tests_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in root.glob('test_*.py')})
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')
    raise SystemExit(0 if data['success'] and data['tests_run'] > 0 else 1)


if __name__ == '__main__':
    main()
