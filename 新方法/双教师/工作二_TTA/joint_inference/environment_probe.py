#!/usr/bin/env python
from __future__ import annotations
import json
import os
import platform
import shutil
import subprocess
import sys
import time

assert os.environ.get('CUDA_VISIBLE_DEVICES') == '7'
import numpy as np
import scipy
import torch

result = dict(python=sys.version, platform=platform.platform(), numpy=np.__version__,
              scipy=scipy.__version__, torch=torch.__version__, cuda=torch.version.cuda,
              cudnn=torch.backends.cudnn.version(), cvd=os.environ.get('CUDA_VISIBLE_DEVICES'),
              visible_devices=torch.cuda.device_count(), device_name=torch.cuda.get_device_name(0),
              disk_free_bytes=shutil.disk_usage(os.getcwd()).free, time=time.time())
result['gpu'] = subprocess.check_output(['/usr/bin/nvidia-smi', '-i', '7',
    '--query-gpu=index,uuid,memory.total,memory.free,utilization.gpu',
    '--format=csv,noheader'], text=True).strip()
print(json.dumps(result, indent=2))
