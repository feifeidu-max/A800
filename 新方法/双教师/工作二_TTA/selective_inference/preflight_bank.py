#!/usr/bin/env python
"""One-time CPU validation of the real immutable support input and core tests."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import unittest

from coverage_memory import load_old_bank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old-bank-dir', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(str(out))
    started = time.perf_counter()
    manifest, legacy, control, budget = load_old_bank(args.old_bank_dir)
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for module in ('test_coverage_memory', 'test_evidence_solver'):
        suite.addTests(loader.loadTestsFromName(module))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    root = Path(__file__).resolve().parent
    value = dict(success=result.wasSuccessful() and result.testsRun > 0, tests_run=result.testsRun,
                 failures=[str(t) for t, _ in result.failures], errors=[str(t) for t, _ in result.errors],
                 seconds=time.perf_counter() - started,
                 real_old_bank=dict(scenes=len(budget), legacy_occurrences=len(legacy['label']),
                                    unique_points=len(control['label']), classes=manifest['num_classes'],
                                    memory_sha256=manifest['memory_sha256']),
                 source_sha256={name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                                for name in ('coverage_memory.py', 'evidence_solver.py',
                                             'test_coverage_memory.py', 'test_evidence_solver.py')})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(value, indent=2))
    return 0 if value['success'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
