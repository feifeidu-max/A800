#!/usr/bin/env python3
"""Freeze a fixed public RegionPLC checkpoint and source, without executing either."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from email.utils import parsedate_to_datetime

COMMIT='648b7d78ad5c526a0b116969b449c13a1b3dfb03'
REVISION='04e013690070d405baf132c25825640fecf7091b'
MODEL_PATH='pretrained_models/sem_seg/scannet_annotation_free/sparseunet16_569.pth'


def fetch(url,path,limit,size=None,expected=None):
    req=Request(url,headers={'User-Agent':'fixed-dense-semantic-research/1.0'})
    response=None
    for attempt in range(2):
        try:
            response=urlopen(req,timeout=40)
            break
        except HTTPError as error:
            if error.code!=429 or attempt!=0:
                raise
            retry=error.headers.get('Retry-After')
            delay=60.0
            if retry:
                try:
                    delay=max(delay,float(retry))
                except ValueError:
                    delay=max(delay,(parsedate_to_datetime(retry)-datetime.now(timezone.utc)).total_seconds())
            incident={'http_status':429,'url':url,'retry_after':retry,'wait_seconds':delay,'retry_limit':1}
            (path.parent/(path.name+'.rate_limit.json')).write_text(json.dumps(incident,indent=2),encoding='utf-8')
            print(json.dumps(incident),flush=True)
            if delay>300:
                raise RuntimeError('Rate limit reset exceeds bounded download attempt') from error
            time.sleep(delay)
    h=hashlib.sha256();count=0;started=time.monotonic()
    temp=path.with_suffix(path.suffix+'.partial')
    with response as r,temp.open('xb') as stream:
        status=r.status
        while True:
            if time.monotonic()-started>180:raise TimeoutError('download budget exceeded')
            chunk=r.read(4*1024*1024)
            if not chunk:break
            count+=len(chunk)
            if count>limit:raise RuntimeError('asset size exceeded')
            h.update(chunk);stream.write(chunk)
    digest=h.hexdigest()
    if size is not None and count!=size:raise RuntimeError('asset size mismatch')
    if expected is not None and digest!=expected:raise RuntimeError('asset digest mismatch')
    temp.rename(path)
    return dict(url=url,bytes=count,sha256=digest,http_status=status,publisher_sha256_verified=expected is not None)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out-dir',type=Path,required=True);a=p.parse_args()
    a.out_dir.mkdir(parents=True,exist_ok=False)
    record=dict(status='running',started_utc=datetime.now(timezone.utc).isoformat(),github_commit=COMMIT,hf_revision=REVISION,
                files={},external_code_executed=False,pickle_loaded=False)
    try:
        url='https://huggingface.co/api/models/jihanyang/RegionPLC/revision/'+REVISION+'?blobs=true'
        record['files']['hf_metadata.json']=fetch(url,a.out_dir/'hf_metadata.json',4*1024*1024)
        meta=json.loads((a.out_dir/'hf_metadata.json').read_text())
        if meta['sha']!=REVISION or meta.get('gated') not in (False,None):raise RuntimeError('unexpected model identity')
        rows=[x for x in meta['siblings'] if x['rfilename']==MODEL_PATH]
        if len(rows)!=1:raise RuntimeError('checkpoint member unavailable')
        row=rows[0];digest=row.get('lfs',{}).get('sha256');size=row.get('size')
        if size!=30460004 or not digest or len(digest)!=64:raise RuntimeError('publisher identity unavailable')
        url='https://huggingface.co/jihanyang/RegionPLC/resolve/'+REVISION+'/'+MODEL_PATH
        record['files']['sparseunet16_569.pth']=fetch(url,a.out_dir/'sparseunet16_569.pth',size,size,digest)
        url='https://codeload.github.com/CVMI-Lab/PLA/zip/'+COMMIT
        record['files']['source.zip']=fetch(url,a.out_dir/'source.zip',150*1024*1024)
        record['status']='completed'
    except Exception as error:
        record.update(status='failed',error=str(error));raise
    finally:
        (a.out_dir/'receipt.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
        print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':main()
