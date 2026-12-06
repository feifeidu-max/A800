"""Probe safe public metadata for CUDA11.8 toolchain download completion."""
import json
from pathlib import Path
root=Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
report={}
for name in ('cuda_nvcc','cuda_cudart','cuda_cccl','flash_attn'):
    path=root/'downloads'/name
    report[name]=[{'name':p.name,'bytes':p.stat().st_size} for p in path.iterdir() if p.is_file()] if path.is_dir() else None
report['nvcc_exists']=(root/'toolchains/cuda-11.8/bin/nvcc').is_file()
report['complete_receipt_exists']=(root/'reports/extension_assets_downloaded.json').is_file()
print(json.dumps(report,indent=2))
