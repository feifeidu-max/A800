"""Read metadata for official flash-attention wheels and CUDA compiler archives."""
import json
import urllib.request
result={}
urls={
 'flash_release':'https://api.github.com/repos/Dao-AILab/flash-attention/releases/tags/v2.5.8',
 'cuda_redist':'https://developer.download.nvidia.com/compute/cuda/redist/redistrib_11.8.0.json',
 'cuda_pypi':'https://pypi.org/pypi/nvidia-cuda-nvcc-cu11/11.8.89/json'}
for name,url in urls.items():
 try:
  req=urllib.request.Request(url,headers={'User-Agent':'RecoveryMetadataCheck/1.0'})
  with urllib.request.urlopen(req,timeout=20) as response: data=json.loads(response.read(12000000))
  if name=='flash_release':result[name]=[{'name':a['name'],'url':a['browser_download_url'],'bytes':a['size']} for a in data.get('assets',[]) if 'cp38' in a['name'] and 'cu118' in a['name'] and 'torch2.1' in a['name'] and 'FALSE' in a['name']]
  elif name=='cuda_redist':result[name]={key:data[key].get('linux-x86_64') for key in ('cuda_nvcc','cuda_cudart','cuda_cccl') if key in data}
  else:result[name]=[{'filename':a['filename'],'url':a['url'],'sha256':a['digests']['sha256'],'bytes':a['size']} for a in data['urls'] if 'manylinux' in a['filename'] and 'x86_64' in a['filename']]
 except Exception as e:result[name]={'error':str(e)}
print(json.dumps(result,indent=2))
