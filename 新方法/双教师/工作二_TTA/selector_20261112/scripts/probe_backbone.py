"""List hookable backbone submodules with their output shapes (one cheap scene)."""
import sys
from pathlib import Path

BUNDLE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
              'work2_raw_four_settings_20261109/bundle_v1')
RAW = BUNDLE / 'scannetpp_raw'
sys.path.insert(0, str(RAW))
import importlib.util
import numpy as np

spec = importlib.util.spec_from_file_location('fio_probe', str(RAW / 'feature_io.py'))
fio = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fio)

import json

ledger = json.loads(Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
                         'work2_raw_four_settings_20261109/plans_v1/source_ledger.json').read_text())
entry = ledger['entries']['scpp_k5_r1']
extractor = fio.FrozenExtractor(entry['config_path'], entry['checkpoint_path'],
                                device='cuda:0', seed=20261106)
extractor._ensure_model()
model = extractor.model
print('backbone type', type(model.backbone).__name__)
for name, module in model.backbone.named_children():
    print('child', name, type(module).__name__)
inner = getattr(model.backbone, 'enc', None)
if inner is not None:
    for name, module in inner.named_children():
        print('  enc child', name, type(module).__name__, getattr(module, 'embed_dim', ''))
        for sub, mod in module.named_children():
            print('    ', sub, type(mod).__name__)
print('decoder children:', [n for n, _ in model.decoder.named_children()])
print('head:', type(model.cls_head).__name__ if hasattr(model, 'cls_head') else 'n/a')
