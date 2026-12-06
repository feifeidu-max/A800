"""Inspect published PyTorch wheel metadata and test official wheel endpoints."""
import json
import urllib.request
from pathlib import Path
results={}
for label,url in (
    ('torch_pypi','https://pypi.org/pypi/torch/2.1.0/json'),
    ('torchvision_pypi','https://pypi.org/pypi/torchvision/0.16.0/json'),
    ('torch_cu118_index','https://download.pytorch.org/whl/cu118/torch/'),
    ('torch_cu118_wheel','https://download.pytorch.org/whl/cu118/torch-2.1.0%2Bcu118-cp38-cp38-linux_x86_64.whl')):
    try:
        req=urllib.request.Request(url,headers={'User-Agent':'pip/24.2'})
        if 'wheel' in label:req.add_header('Range','bytes=0-10')
        with urllib.request.urlopen(req,timeout=18) as response:
            if label.endswith('pypi'):
                value=json.loads(response.read())
                rows=[]
                for row in value['urls']:
                    if 'cp38-cp38-manylinux1_x86_64' in row['filename']:
                        rows.append({'filename':row['filename'],'url':row['url'],'sha256':row['digests']['sha256'],'bytes':row['size']})
                results[label]={'files':rows}
            else:results[label]={'status':response.status,'first_bytes':len(response.read(100)),'final_url':response.geturl()}
    except Exception as error:results[label]={'error':str(error)}
print(json.dumps(results,indent=2))
