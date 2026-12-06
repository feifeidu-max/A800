"""Read-only check of Pointcept namespace module provenance in the target environment."""
import importlib.util
import json
import sys
from pathlib import Path
repo = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1/repo')
p = Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v1/tools_v1/bootstrap_pointcept.py')
spec = importlib.util.spec_from_file_location('_namespace_probe_bootstrap', str(p))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.bootstrap(repo)
rows = []
for name, imported in sorted(sys.modules.items()):
    if name != 'pointcept' and not name.startswith('pointcept.'):
        continue
    if getattr(imported, '__file__', None) is None:
        rows.append({'name': name, 'file': None,
                     'paths': [str(Path(p).resolve()) for p in getattr(imported, '__path__', [])],
                     'spec_origin': getattr(getattr(imported, '__spec__', None), 'origin', None)})
print(json.dumps({'namespace_modules': rows, 'query_gt_read': False}, indent=2))
