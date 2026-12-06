"""CPU-only import probe for pointcept engines/tester path (no compile, no GPU)."""
import importlib
import json
import os
import sys
import traceback

ROOT = '/chencen005/users/duqifei/work2_recovery_20261118_v1'
sys.path.insert(0, ROOT + '/repo')
out = {'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
       'python': sys.version, 'checks': {}}
for name in ('pointcept.engines.test',
             'pointcept.engines.hooks.evaluator',
             'pointcept.engines.train',
             'pointcept.engines.defaults'):
    try:
        importlib.import_module(name)
        out['checks'][name] = {'ok': True}
    except Exception as exc:
        out['checks'][name] = {'ok': False, 'error': repr(exc)[:800],
                               'traceback_tail': traceback.format_exc()[-1600:]}
print(json.dumps(out, ensure_ascii=False, indent=2))
