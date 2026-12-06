"""Run only authored local CPU tests and write bounded preparation evidence.

This script never connects to the server or starts a GPU/queued experiment.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import unittest


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Local preparation requires CUDA_VISIBLE_DEVICES set to the empty string')
    root = Path(__file__).resolve().parent
    spec = json.loads((root / 'execution_spec.json').read_text(encoding='utf-8'))
    if spec.get('gpu_execution_allowed') is not False:
        raise RuntimeError('GPU execution must remain disabled during this preflight')
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import torch
    torch.set_num_threads(2)
    started = time.time()
    authored = sorted(root.glob('*.py'))
    syntax = {}
    for source in authored:
        ast.parse(source.read_text(encoding='utf-8'), filename=str(source), feature_version=(3, 8))
        syntax[source.name] = 'python38_parse_pass'
    suite = unittest.defaultTestLoader.discover(str(root), pattern='test_*.py', top_level_dir=str(root))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {
        'scope': 'local CPU preparation only; no real adaptation training, GPU run or target performance evidence',
        'started_unix': started, 'finished_unix': time.time(),
        'tests_run': result.testsRun, 'success': result.wasSuccessful() and result.testsRun > 0,
        'failures': [{'test':str(t), 'traceback':message} for t,message in result.failures],
        'errors': [{'test':str(t), 'traceback':message} for t,message in result.errors],
        'skipped': [{'test':str(t), 'reason':reason} for t,reason in result.skipped],
        'syntax_checks': syntax,
        'environment': {'python':sys.version, 'platform':platform.platform(),
            'torch':torch.__version__, 'torch_built_cuda':torch.version.cuda,
            'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'), 'torch_threads':torch.get_num_threads()},
        'gpu_execution_allowed': spec['gpu_execution_allowed'],
        'execution_spec_sha256':sha(root / 'execution_spec.json'),
        'source_sha256': {p.name:sha(p) for p in authored},
        'remaining_gpu_evidence': ['live source model interface equivalence', 'real support feature extraction',
            'official full-scene preparation equivalence', 'S0/Sinit/B1/A1 metrics and costs'],
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError('Refuse overwrite of an earlier preflight record')
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    raise SystemExit(0 if report['success'] else 1)


if __name__ == '__main__':
    main()
