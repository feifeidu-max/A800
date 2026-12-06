"""Probe decoder stages: find a full-resolution stage with usable channels."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

BUNDLE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
              'work2_raw_four_settings_20261109/bundle_v1')
RAW = BUNDLE / 'scannetpp_raw'
sys.path.insert(0, str(RAW))
spec = importlib.util.spec_from_file_location('fio_dec_probe', str(RAW / 'feature_io.py'))
fio = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fio)

import json

ledger = json.loads(Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
                         'work2_raw_four_settings_20261109/plans_v1/source_ledger.json').read_text())
entry = ledger['entries']['scpp_k5_r1']
extractor = fio.FrozenExtractor(entry['config_path'], entry['checkpoint_path'],
                                device='cuda:0', seed=20261106)
extractor._ensure_model()
dec = extractor.model.backbone.dec
print('dec children:', [n for n, _ in dec.named_children()])
for name, module in dec.named_children():
    kids = [n for n, _ in module.named_children()]
    print(' ', name, type(module).__name__, kids)
