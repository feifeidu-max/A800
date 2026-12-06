"""CPU-only import and construction verification for the HOP3D readout path.

Run with the pointcept environment python (-I -B). No GPU access: the caller
sets CUDA_VISIBLE_DEVICES=''. No project file is modified.
"""
import importlib
import importlib.metadata
import json
import os
import sys
import traceback

ROOT = '/chencen005/users/duqifei/work2_recovery_20261118_v1'
sys.path.insert(0, ROOT + '/repo')
out = {'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
       'python': sys.version, 'prefix': sys.prefix, 'checks': {}}

def check(name, fn):
    try:
        value = fn()
        out['checks'][name] = {'ok': True, 'value': value}
    except Exception as exc:
        out['checks'][name] = {'ok': False, 'error': repr(exc)[:800],
                               'traceback_tail': traceback.format_exc()[-1800:]}

def ver(modname):
    m = importlib.import_module(modname)
    return {'module': modname, 'version': getattr(m, '__version__', None),
            'file': getattr(m, '__file__', None)}

check('torch', lambda: {'version': __import__('torch').__version__,
                        'cuda_build': __import__('torch').version.cuda,
                        'cuda_available': __import__('torch').cuda.is_available()})
check('spconv', lambda: ver('spconv'))
check('spconv.pytorch', lambda: ver('spconv.pytorch'))
check('torch_scatter', lambda: ver('torch_scatter'))
check('flash_attn', lambda: ver('flash_attn'))
check('timm', lambda: ver('timm'))
check('timm.models.layers.DropPath', lambda: str(importlib.import_module('timm.models.layers').DropPath))
check('torch_geometric', lambda: ver('torch_geometric'))
check('torch_geometric.utils.scatter', lambda: str(importlib.import_module('torch_geometric.utils').scatter))
check('torch_geometric.nn.pool.voxel_grid',
      lambda: str(importlib.import_module('torch_geometric.nn.pool').voxel_grid))
check('addict', lambda: ver('addict'))
check('yapf', lambda: ver('yapf'))
check('h5py', lambda: ver('h5py'))
check('pointcept.models', lambda: importlib.import_module('pointcept.models').__name__)
check('pointcept.models.point_transformer_v3',
      lambda: sorted(n for n in dir(importlib.import_module(
          'pointcept.models.point_transformer_v3')) if 'Point' in n))
check('pointcept.models.point_prompt_training.PDNorm',
      lambda: str(importlib.import_module(
          'pointcept.models.point_prompt_training').PDNorm))

def build_backbone():
    from pointcept.models.builder import build_model
    from pointcept.utils.config import Config
    cfg = Config.fromfile(ROOT + '/repo/configs/scannet200/main_table_hop3d_s200_k5_regis1.py')
    cfg_backbone = dict(cfg.model.backbone)
    model = build_model(cfg_backbone)
    params = sum(p.numel() for p in model.parameters())
    return {'type': cfg_backbone['type'], 'class': type(model).__name__,
            'parameters': params}

check('build_PTv3m1_backbone', build_backbone)

def build_full():
    from pointcept.models.builder import build_model
    from pointcept.utils.config import Config
    cfg = Config.fromfile(ROOT + '/repo/configs/scannet200/main_table_hop3d_s200_k5_regis1.py')
    model = build_model(dict(cfg.model))
    return {'class': type(model).__name__,
            'parameters': sum(p.numel() for p in model.parameters())}

check('build_RegisTrainSegmentor', build_full)

installed = sorted((d.metadata.get('Name', ''), d.version)
                   for d in importlib.metadata.distributions())
out['installed_count'] = len(installed)
out['installed'] = installed
out['pip_freeze'] = sorted('%s==%s' % (n, v) for n, v in installed)
print(json.dumps(out, ensure_ascii=False, indent=2))
