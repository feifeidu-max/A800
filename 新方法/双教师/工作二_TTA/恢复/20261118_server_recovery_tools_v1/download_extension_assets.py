"""Fetch official CUDA11.8 compiler components and flash-attention wheel for recovery."""
import hashlib
import json
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path
root=Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
assets=[('cuda_nvcc','cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-11.8.89-archive.tar.xz','7ee8450dbcc16e9fe5d2a7b567d6dec220c5894a94ac6640459e06231e3b39a5'),
        ('cuda_cudart','cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-11.8.89-archive.tar.xz','56129e0c42df03ecb50a7bb23fc3285fa39af1a818f8826b183cf793529098bb'),
        ('cuda_cccl','cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-11.8.89-archive.tar.xz','99d77d9e4c75d5e4663e473577f1871e65bca4ea0b9023f544a3556f0c1776c7')]
cuda=root/'toolchains/cuda-11.8'
if cuda.exists():raise RuntimeError('refuse existing toolchain target')
cuda.mkdir(parents=True)
records=[]
for kind,relative,want in assets:
    download=root/'downloads'/kind
    download.mkdir(exist_ok=False)
    path=download/Path(relative).name
    url='https://developer.download.nvidia.com/compute/cuda/redist/'+relative
    h=hashlib.sha256()
    with urllib.request.urlopen(url,timeout=120) as response,path.open('xb') as stream:
        for block in iter(lambda:response.read(4*1024*1024),b''):
            stream.write(block);h.update(block)
    if h.hexdigest()!=want:raise RuntimeError('CUDA archive hash mismatch')
    extracted=download/'extracted'
    extracted.mkdir()
    with tarfile.open(str(path),mode='r:xz') as archive:
        for member in archive:
            parts=Path(member.name).parts
            if not parts or member.name.startswith('/') or '..' in parts or member.isdev() or member.issym() or member.islnk():
                if member.issym() or member.islnk():
                    # Official symlinks are not needed; resolve runtime library separately below.
                    continue
                raise RuntimeError('unsafe archive member')
            target=extracted.joinpath(*parts)
            if member.isdir():target.mkdir(parents=True,exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True,exist_ok=True)
                with archive.extractfile(member) as src,target.open('xb') as dst:shutil.copyfileobj(src,dst)
                target.chmod(member.mode&0o777)
    top=[p for p in extracted.iterdir() if p.is_dir()]
    if len(top)!=1:raise RuntimeError('CUDA archive structure')
    for folder in ('bin','include','lib','nvvm'):
        source=top[0]/folder
        if source.is_dir():shutil.copytree(source,cuda/folder,dirs_exist_ok=True)
    records.append({'kind':kind,'path':str(path),'sha256':want})
if (cuda/'lib').is_dir():
    (cuda/'lib64').symlink_to('lib',target_is_directory=True)
    libcudart=list((cuda/'lib').glob('libcudart.so.*'))
    if libcudart and not (cuda/'lib/libcudart.so').exists():(cuda/'lib/libcudart.so').symlink_to(libcudart[0].name)
wheel_name='flash_attn-2.5.8+cu118torch2.1cxx11abiFALSE-cp38-cp38-linux_x86_64.whl'
folder=root/'downloads/flash_attn'
folder.mkdir(exist_ok=False)
wheel=folder/wheel_name
url='https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.8/'+wheel_name.replace('+','%2B')
h=hashlib.sha256()
with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'pip/24.2'}),timeout=120) as response,wheel.open('xb') as stream:
    for block in iter(lambda:response.read(4*1024*1024),b''):
        stream.write(block);h.update(block)
if wheel.stat().st_size!=121738369:raise RuntimeError('official flash-attention wheel size mismatch')
records.append({'kind':'flash_attn','path':str(wheel),'bytes':wheel.stat().st_size,'sha256':h.hexdigest()})
probe=subprocess.run([str(cuda/'bin/nvcc'),'--version'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True)
result={'status':'official_extension_dependencies_downloaded','assets':records,'cuda_version_probe':probe.stdout,'cuda_probe_rc':probe.returncode}
with (root/'reports/extension_assets_downloaded.json').open('x') as stream:json.dump(result,stream,indent=2)
print(json.dumps(result,indent=2))
