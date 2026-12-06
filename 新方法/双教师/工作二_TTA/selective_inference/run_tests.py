#!/usr/bin/env python
"""Run the finite selective-inference CPU tests and retain actual test evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import unittest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    path = Path(args.out)
    if path.exists():
        raise FileExistsError(str(path))
    root = Path(__file__).resolve().parent
    tests = sorted(root.glob('test_*.py'))
    required = {'test_coverage_memory.py', 'test_evidence_solver.py', 'test_development.py', 'test_selection.py'}
    if not required.issubset({p.name for p in tests}):
        raise RuntimeError('Required implementation test files missing')
    start = time.perf_counter()
    suite = unittest.defaultTestLoader.discover(str(root), pattern='test_*.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    value = dict(tests_run=result.testsRun, success=result.wasSuccessful() and result.testsRun > 0,
                 failures=[str(test) for test, _ in result.failures],
                 errors=[str(test) for test, _ in result.errors],
                 skips=[dict(test=str(test), reason=reason) for test, reason in result.skipped],
                 seconds=time.perf_counter() - start,
                 test_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tests})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    return 0 if value['success'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
