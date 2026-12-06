"""One original-environment CPU test pass, followed by metadata-only constructors."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import unittest

BUNDLE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BUNDLE))
sys.path.insert(0, str(BUNDLE / 'scannetpp_raw'))
from scannetpp_raw import common


def main():
    import numpy as np
    import torch
    torch.set_num_threads(4)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert torch.__version__.startswith('2.1.0') and sys.version_info[:2] == (3, 8)
    names = ('test_operators', 'test_feature_io', 'test_support', 'test_source_io', 'test_run', 'test_evaluate')
    suite = unittest.TestSuite()
    for name in names:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(importlib.import_module('scannetpp_raw.' + name)))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    assert result.wasSuccessful() and not result.skipped
    ledger = common.read_json(common.ROOT/'plans_v1/source_ledger.json')
    from scannetpp_raw import feature_io
    constructors = []
    for key in ('scpp_k5_r1', 'scpp_k1_r1', 'sc200_k1_r1'):
        entry = ledger['entries'][key]
        cls = feature_io.FrozenExtractor if entry['dataset'] == 'scpp' else feature_io._parent.FrozenExtractor
        ex = cls(entry['config_path'], entry['checkpoint_path'], device='cpu', seed=20261106)
        assert ex.num_classes == entry['num_classes'] and ex.shot == entry['shot'] and ex.regis == entry['regis']
        assert ex.model is None and ex.support_manifest['sha256'] == entry['support_sha256']
        constructors.append(dict(key=key, classes=ex.num_classes, support_entries=len(ex.support_manifest['entries']),
                                 query_scenes=len(ex.list_scenes('val')), model_loaded=False))
    report = dict(tests=result.testsRun, failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
                  python=sys.version, numpy=np.__version__, torch=str(torch.__version__), cpu_threads=torch.get_num_threads(),
                  constructors=constructors, query_gt_read=False, checkpoint_tensors_loaded=False)
    common.write_json(common.ROOT/'preflight_original_attempt1.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
