#!/usr/bin/env python3
"""Fetch only the official fixed ViT-B/16 archive needed by RegionPLC16."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request,urlopen

SHA='5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'
SIZE=350837078
URL='https://openaipublic.azureedge.net/clip/models/'+SHA+'/ViT-B-16.pt'


def main():
    p=argparse.ArgumentParser();p.add_argument('--out-dir',type=Path,required=True);a=p.parse_args()
    a.out_dir.mkdir(parents=True,exist_ok=False)
    record=dict(status='running',url=URL,expected_sha256=SHA,expected_bytes=SIZE,model_loaded=False)
    started=time.monotonic();h=hashlib.sha256();n=0
    try:
        with urlopen(Request(URL,headers={'User-Agent':'fixed-native-semantic-research/1.0'}),timeout=45) as r,(a.out_dir/'ViT-B-16.pt.partial').open('xb') as stream:
            while True:
                if time.monotonic()-started>300:raise TimeoutError('asset budget exceeded')
                chunk=r.read(4*1024*1024)
                if not chunk:break
                n+=len(chunk)
                if n>SIZE:raise RuntimeError('weight size exceeded')
                h.update(chunk);stream.write(chunk)
        record.update(bytes=n,sha256=h.hexdigest())
        if n!=SIZE or h.hexdigest()!=SHA:raise RuntimeError('official CLIP weight identity mismatch')
        (a.out_dir/'ViT-B-16.pt.partial').rename(a.out_dir/'ViT-B-16.pt')
        record['status']='completed'
    except Exception as error:
        record.update(status='failed',error=str(error));raise
    finally:
        record['elapsed_seconds']=time.monotonic()-started
        (a.out_dir/'receipt.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
        print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':main()
