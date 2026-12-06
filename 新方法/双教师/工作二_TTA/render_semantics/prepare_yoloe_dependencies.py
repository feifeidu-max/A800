#!/usr/bin/env python3
"""Prepare exact public PyPI wheels in one fresh private target; no model downloads.
Run with /usr/bin/python3.10 -I -B, from trusted code directory (not wheel/target).
"""
import argparse
import email
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time
import traceback
import urllib.parse
import urllib.request
import zipfile

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename

ROOT=Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_render_semantics_20261107/dependencies")
POINTCEPT=Path("/duqifei/duqifei/.conda/envs/pointcept/bin/python")
PINS={"timm":"0.9.5","open-clip-torch":"2.20.0","ftfy":"6.1.1","huggingface-hub":"0.26.5",
      "sentencepiece":"0.2.0","safetensors":"0.5.3","protobuf":"3.20.3"}
CHECK_NAMES=("torch","torchvision","numpy","opencv","scipy","pandas","PyYAML","requests","psutil","pycocotools",
             "tokenizers","regex","ftfy","timm","open-clip-torch","mobileclip","ultralytics","transformers",
             "huggingface-hub","sentencepiece","safetensors","protobuf","tqdm","packaging","filelock","fsspec",
             "typing-extensions","wcwidth","Pillow","pip","onnx","charset-normalizer","idna","urllib3","certifi")
MAX_WHEEL=100*1024*1024
DEADLINE=None


def remaining(limit):
    seconds=DEADLINE-time.monotonic() if DEADLINE is not None else limit
    require(seconds>0,"dependency preparation exceeded total 300-second budget")
    return min(limit,seconds)


def require(ok,message):
    if not ok: raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""): h.update(block)
    return h.hexdigest()


def save(path,value):
    text=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    temporary=path.with_suffix(".tmp"); temporary.write_text(text,encoding="utf-8"); os.replace(temporary,path)


def snapshot():
    result={}
    for name in CHECK_NAMES:
        try:
            dist=metadata.distribution(name)
            result[canonicalize_name(name)]=dict(version=dist.version,requires_python=dist.metadata.get("Requires-Python"),
                                               location=str(dist.locate_file("")),requirements=dist.requires or [],
                                               metadata_sha256=hashlib.sha256((dist.read_text("METADATA") or dist.read_text("PKG-INFO") or "").encode("utf-8")).hexdigest())
        except metadata.PackageNotFoundError:
            result[canonicalize_name(name)]=None
    return result


def pointcept_snapshot(env):
    code="""import importlib.metadata as m,json
result={}
for name in ('torch','torchvision','numpy','timm'):
    try:
        d=m.distribution(name); result[name]={'version':d.version,'location':str(d.locate_file(''))}
    except m.PackageNotFoundError: result[name]=None
print(json.dumps(result,sort_keys=True))
"""
    done=subprocess.run([str(POINTCEPT),"-I","-B","-c",code],env=env,text=True,capture_output=True,timeout=20)
    require(done.returncode==0,"pointcept metadata inspection failed: "+done.stderr)
    return json.loads(done.stdout)


def fetch_release(name,version):
    url="https://pypi.org/pypi/"+name+"/"+version+"/json"
    request=urllib.request.Request(url,headers={"User-Agent":"N6-private-dependencies/1.0","Accept":"application/json"})
    try:
        with urllib.request.urlopen(request,timeout=remaining(25)) as response:
            data=response.read(2*1024*1024+1)
        require(len(data)<=2*1024*1024,"PyPI release metadata exceeds bounded size")
        value=json.loads(data)
    except Exception as error:
        raise RuntimeError("PyPI metadata fetch failed at "+url+": "+type(error).__name__+": "+str(error)) from error
    require(canonicalize_name(value["info"]["name"])==canonicalize_name(name) and value["info"]["version"]==version,"PyPI release identity differs")
    requires_python=value["info"].get("requires_python")
    require(not requires_python or SpecifierSet(requires_python).contains("3.10.12",prereleases=True),"pin is incompatible with Python3.10: "+name)
    tags={tag:i for i,tag in enumerate(sys_tags())}; compatible=[]
    for row in value["urls"]:
        if row.get("packagetype")!="bdist_wheel" or row.get("yanked"): continue
        wheel_name,wheel_version,_,wheel_tags=parse_wheel_filename(row["filename"])
        if canonicalize_name(wheel_name)!=canonicalize_name(name) or str(wheel_version)!=version: continue
        matching=set(wheel_tags)&set(tags)
        if not matching: continue
        rp=row.get("requires_python")
        if rp and not SpecifierSet(rp).contains("3.10.12",prereleases=True): continue
        parsed=urllib.parse.urlsplit(row["url"])
        require(parsed.scheme=="https" and parsed.hostname=="files.pythonhosted.org","wheel URL outside official PyPI host")
        require(0<row["size"]<=MAX_WHEEL,"wheel outside small-package size limit: "+row["filename"])
        compatible.append((min(tags[t] for t in matching),row["filename"],row))
    require(bool(compatible),"No public compatible binary wheel at "+url+"; no source/build fallback")
    row=min(compatible,key=lambda x:(x[0],x[1]))[2]
    return dict(name=name,version=version,metadata_url=url,metadata_sha256=hashlib.sha256(data).hexdigest(),
                requires_python=requires_python,declared_requires_dist=value["info"].get("requires_dist") or [],
                filename=row["filename"],url=row["url"],bytes=row["size"],sha256=row["digests"]["sha256"])


def inspect_wheel(path,release,available):
    require(path.name==release["filename"] and path.stat().st_size==release["bytes"] and sha(path)==release["sha256"],"wheel checksum/size mismatch: "+str(path))
    with zipfile.ZipFile(path) as wheel:
        entries=wheel.infolist()
        require(sum(e.file_size for e in entries)<=500*1024*1024,"uncompressed wheel exceeds cap")
        for entry in entries:
            parts=PurePosixPath(entry.filename)
            require(not parts.is_absolute() and ".." not in parts.parts and "\\" not in entry.filename,"unsafe wheel member path")
        metas=[e for e in entries if e.filename.endswith(".dist-info/METADATA")]
        require(len(metas)==1,"ambiguous wheel metadata")
        content=wheel.read(metas[0]); message=email.message_from_bytes(content)
        require(canonicalize_name(message["Name"])==canonicalize_name(release["name"]) and message["Version"]==release["version"],"wheel package identity mismatch")
        requirements=message.get_all("Requires-Dist",[]); checked=[]
        for text in requirements:
            requirement=Requirement(text)
            if requirement.marker and not requirement.marker.evaluate({"extra":""}): continue
            name=canonicalize_name(requirement.name); version=available.get(name)
            require(version is not None,"Required small dependency is missing, not auto-installed: "+text)
            require(not requirement.specifier or requirement.specifier.contains(version,prereleases=True),"Required dependency version unsatisfied: "+text+"; available="+version)
            checked.append(dict(requirement=text,available_version=version))
        return dict(metadata_sha256=hashlib.sha256(content).hexdigest(),requirements=checked,member_count=len(entries))


def run_pip(arguments,env,log_path,timeout):
    command=[sys.executable,"-I","-B","-m","pip","--isolated","--disable-pip-version-check","--no-cache-dir"]+arguments
    with log_path.open("x",encoding="utf-8") as output:
        done=subprocess.run(command,env=env,cwd=str(Path(__file__).resolve().parent),stdout=output,stderr=subprocess.STDOUT,text=True,timeout=remaining(timeout))
    require(done.returncode==0,"pip failed rc="+str(done.returncode)+"; see "+str(log_path)+"; no fallback/source switch")
    return command


def cpu_validate(target,env,output,installed):
    code="""import sys,os,json,hashlib,time,traceback,importlib.metadata as md
from pathlib import Path
started=time.monotonic(); target=Path(sys.argv[1]).resolve(); out=Path(sys.argv[2]).resolve()
installed=json.loads(sys.argv[3])
sys.path.insert(0,str(target))
network=[]; blocked_local_probes=[]
def deny_network(event,args):
    if event=='socket.bind' and len(args)>1 and args[1]==('::1',0):
        stack=traceback.extract_stack()
        if any(frame.name=='_has_ipv6' and frame.filename.endswith('/urllib3/util/connection.py') for frame in stack):
            blocked_local_probes.append({'event':event,'address':['::1',0],'source':'urllib3.util.connection._has_ipv6','action':'blocked'})
            raise RuntimeError('local IPv6 capability probe blocked; no connection attempted')
    if event in ('socket.connect','socket.getaddrinfo','socket.bind','socket.sendto'):
        network.append(event); raise RuntimeError('network forbidden in local tokenizer validation: '+event)
sys.addaudithook(deny_network)
r={'status':'running','network_events':network,'blocked_local_probes':blocked_local_probes,'model_constructed':False,'gpu_forward':False,'cuda_device_query':False,'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'protobuf_implementation':os.environ.get('PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION')}
try:
    import torch
    torch.set_num_threads(4)
    import timm,open_clip
    import sentencepiece,ftfy,huggingface_hub,safetensors,google.protobuf
    from google.protobuf.internal import api_implementation
    modules={'timm':timm,'open_clip':open_clip,'sentencepiece':sentencepiece,'ftfy':ftfy,'huggingface_hub':huggingface_hub,'safetensors':safetensors,'google.protobuf':google.protobuf}
    r['module_paths']={name:str(Path(module.__file__).resolve()) for name,module in modules.items()}
    distribution_names={'timm':'timm','open_clip':'open-clip-torch','sentencepiece':'sentencepiece','ftfy':'ftfy','huggingface_hub':'huggingface-hub','safetensors':'safetensors','google.protobuf':'protobuf'}
    assert all((target in Path(path).parents)==(distribution_names[name] in installed) for name,path in r['module_paths'].items())
    r['versions']={name:md.version(name) for name in ('timm','open-clip-torch','ftfy','huggingface-hub','sentencepiece','safetensors','protobuf','torch','torchvision','numpy')}
    r['metadata_versions']=dict(r['versions'])
    r['torch_runtime_version']=torch.__version__
    r['torch_cuda_build_version']=torch.version.cuda
    assert r['versions']['timm']=='0.9.5' and r['versions']['open-clip-torch']=='2.20.0'
    assert all(r['versions'][name]==version for name,version in installed.items())
    from torchvision.ops import nms
    boxes=torch.tensor([[0.,0.,10.,10.],[1.,1.,9.,9.],[20.,20.,30.,30.]],device='cpu')
    keep=nms(boxes,torch.tensor([.9,.8,.7],device='cpu'),.5)
    assert keep.tolist()==[0,2]
    text=['a red chair','a room']; tokens=open_clip.tokenize(text)
    assert str(tokens.device)=='cpu' and list(tokens.shape)==[2,77] and bool((tokens[:,0]==49406).all())
    import open_clip.tokenizer as tokenizer
    bpe=Path(tokenizer.default_bpe()).resolve()
    assert target in bpe.parents and bpe.is_file()
    r['tokenizer']={'kind':'open_clip built-in SimpleTokenizer/BPE','texts':text,'shape':list(tokens.shape),'dtype':str(tokens.dtype),'device':str(tokens.device),'tokens':tokens.tolist(),'bpe_path':str(bpe),'bpe_bytes':bpe.stat().st_size,'bpe_sha256':hashlib.sha256(bpe.read_bytes()).hexdigest()}
    r['nms_cpu']={'kept_indices':keep.tolist(),'passed':True}
    r['protobuf_backend']=api_implementation.Type()
    r['unrequested_source_imports']=[name for name in ('ultralytics','mobileclip','clip') if name in sys.modules]
    assert not r['unrequested_source_imports'] and not network
    r['status']='completed'
except Exception as error:
    r.update(status='failed',error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
r['elapsed_seconds']=time.monotonic()-started
with out.open('x',encoding='utf-8') as f: json.dump(r,f,indent=2)
print(json.dumps({'status':r['status'],'elapsed_seconds':r['elapsed_seconds'],'error':r.get('error')},indent=2))
sys.exit(0 if r['status']=='completed' else 1)
"""
    done=subprocess.run([sys.executable,"-I","-B","-c",code,str(target),str(output),json.dumps(installed)],env=env,cwd=str(Path(__file__).resolve().parent),text=True,capture_output=True,timeout=remaining(60))
    require(output.is_file(),"CPU validator produced no JSON: "+done.stderr)
    result=json.loads(output.read_text(encoding="utf-8"))
    result["stdout"]=done.stdout; result["stderr"]=done.stderr
    require(done.returncode==0 and result["status"]=="completed","private CPU import/tokenizer failed: "+str(result.get("error"))+"; see "+str(output))
    return result


def main():
    global DEADLINE
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--dependency-root",default=str(ROOT))
    args=parser.parse_args(); root=Path(args.dependency_root).resolve()
    require(root==ROOT,"only fixed task-private dependency root allowed")
    require(sys.version_info[:2]==(3,10) and Path(sys.executable).resolve()==Path("/usr/bin/python3.10").resolve(),"run only in system Python3.10")
    root.mkdir(parents=True,exist_ok=True)
    wheels,target=root/"wheels_v1",root/"target_v1"
    manifest_path=root/"dependency_manifest_v1.json"
    require(not any(p.exists() for p in (wheels,target,manifest_path,root/"download_v1.log",root/"install_v1.log",root/"cpu_validation_v1.json")),"v1 paths already exist; preserve previous attempt")
    wheels.mkdir(); target.mkdir()
    env=os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES="",PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python",OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",PYTHONDONTWRITEBYTECODE="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1")
    started=time.monotonic(); DEADLINE=started+300
    before=snapshot(); pbefore=pointcept_snapshot(env)
    report=dict(status="preflight",pins=PINS,python=".".join(map(str,sys.version_info[:3])),python_full=sys.version,executable=sys.executable,script_sha256=sha(__file__),root=str(root),wheels_dir=str(wheels),target_dir=str(target),
        system_metadata_before=before,pointcept_metadata_before=pbefore,environment={k:env[k] for k in ("CUDA_VISIBLE_DEVICES","PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION","OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")},
        policy=dict(public_PyPI_only=True,only_binary=True,no_dependencies=True,no_model_download=True,no_system_install=True,no_GPU=True),releases={},commands=[],failure=None)
    save(manifest_path,report)
    try:
        for name,version in PINS.items():
            print("[DEPENDENCIES] PyPI metadata",name,version,flush=True)
            report["releases"][name]=fetch_release(name,version); save(manifest_path,report)
        incoming={name:[] for name in PINS}
        for release in report["releases"].values():
            for text in release["declared_requires_dist"]:
                requirement=Requirement(text)
                if requirement.marker and not requirement.marker.evaluate({"extra":""}): continue
                name=canonicalize_name(requirement.name)
                if name in incoming: incoming[name].append(requirement)
        install=[]; reused={}
        for name,version in PINS.items():
            existing=before.get(name)
            fits=existing and all(not r.specifier or r.specifier.contains(existing["version"],prereleases=True) for r in incoming[name])
            if name not in ("timm","open-clip-torch") and fits:
                reused[name]=existing["version"]
            else:
                install.append(name)
        report["install_pins"]={name:PINS[name] for name in install}
        report["reused_system_versions"]=reused
        available={name:value["version"] for name,value in before.items() if value is not None}
        available.update(report["install_pins"])
        checks=[]
        for release in report["releases"].values():
            for text in release["declared_requires_dist"]:
                requirement=Requirement(text)
                if requirement.marker and not requirement.marker.evaluate({"extra":""}): continue
                version=available.get(canonicalize_name(requirement.name))
                require(version is not None,"required dependency missing: "+text)
                require(not requirement.specifier or requirement.specifier.contains(version,prereleases=True),"declared requirement unsatisfied: "+text+"; available="+version)
                checks.append(dict(parent=release["name"],requirement=text,available_version=version))
        report["metadata_dependency_checks"]=checks
        report["status"]="downloading"; report["wheel_inspection"]={}; save(manifest_path,report)
        paths=[]
        for name in install:
            release=report["releases"][name]
            folder=wheels/name; folder.mkdir()
            url=release["url"]+"#sha256="+release["sha256"]
            arguments=["download","--no-index","--only-binary=:all:","--no-deps","--retries","0","--timeout","20","--dest",str(folder),url]
            log_path=root/("download_v1_"+name+".log")
            report["active_download"]={"package":name,"url":release["url"],"filename":release["filename"]}
            save(manifest_path,report)
            command=run_pip(arguments,env,log_path,90)
            report["commands"].append(command)
            require({p.name for p in folder.iterdir()}=={release["filename"]},"unexpected or missing wheel file")
            path=folder/release["filename"]
            report["wheel_inspection"][name]=inspect_wheel(path,release,available)
            release["download_path"]=str(path); paths.append(str(path))
            report["active_download"]=None; save(manifest_path,report)
        report["status"]="installing_private_target"; save(manifest_path,report)
        command=run_pip(["install","--no-index","--only-binary=:all:","--no-deps","--no-compile","--target",str(target)]+paths,env,root/"install_v1.log",90)
        report["commands"].append(command)
        report["installed_distributions"]={canonicalize_name(d.metadata["Name"]):d.version for d in metadata.distributions(path=[str(target)])}
        require(report["installed_distributions"]==report["install_pins"],"target contains unexpected package/version")
        files={p.relative_to(target).as_posix():sha(p) for p in sorted(target.rglob("*")) if p.is_file()}
        report["files"]=files
        report["pyso_files"]={name:digest for name,digest in files.items() if name.endswith((".py",".so"))}
        report["wheel_sha256"]={report["releases"][name]["filename"]:report["releases"][name]["sha256"] for name in install}
        report["status"]="validating_CPU_imports_and_local_BPE"; save(manifest_path,report)
        report["cpu_validation"]=cpu_validate(target,env,root/"cpu_validation_v1.json",report["install_pins"])
        report["versions"]=report["cpu_validation"]["metadata_versions"]
        require(files=={p.relative_to(target).as_posix():sha(p) for p in sorted(target.rglob("*")) if p.is_file()},"private files changed during no-bytecode validation")
        remaining(1)
        report["status"]="completed"
    except Exception as error:
        report.update(status="failed",failure=dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc()))
    finally:
        report["system_metadata_after"]=snapshot(); report["pointcept_metadata_after"]=pointcept_snapshot(env)
        report["system_metadata_unchanged"]=before==report["system_metadata_after"]
        report["pointcept_metadata_unchanged"]=pbefore==report["pointcept_metadata_after"]
        if not report["system_metadata_unchanged"] or not report["pointcept_metadata_unchanged"]:
            report["status"]="failed"; report["metadata_change_detected"]=True
        report["elapsed_seconds"]=time.monotonic()-started
        save(manifest_path,report)
        if report["status"]=="completed":
            save(target/"dependency_manifest.json",report)
        print(json.dumps({k:report.get(k) for k in ("status","elapsed_seconds","installed_distributions","system_metadata_unchanged","pointcept_metadata_unchanged","failure")},indent=2),flush=True)
        print("[DEPENDENCIES] manifest",str(manifest_path),flush=True)
    return 0 if report["status"]=="completed" else 1


if __name__=="__main__": sys.exit(main())
