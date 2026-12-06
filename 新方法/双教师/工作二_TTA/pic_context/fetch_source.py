#!/usr/bin/env python3
"""Fetch pinned PIC source data, without extracting/importing or executing it."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request
import zipfile

REF='86f2416a6c071d5023d984b6c9c8dc3a16e5341a'
FILES=('models/PIC_Sep.py','models/build.py','models/__init__.py','utils/registry.py','utils/config.py','utils/logger.py',
       'cfgs/PIC_Sep.yaml','data/color_map_final.npy','tools/builder.py','requirements.txt','extensions/chamfer_dist/__init__.py','extensions/chamfer_dist/setup.py')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--out-dir',required=True); a=p.parse_args(); root=Path(a.out_dir)
    root.mkdir(parents=True,exist_ok=False); records={}; started=time.monotonic()
    for name in FILES:
        if time.monotonic()-started>120: raise TimeoutError('fixed source fetch budget exceeded')
        url='https://raw.githubusercontent.com/fanglaosi/Point-In-Context/'+REF+'/'+name
        path=root/name; path.parent.mkdir(parents=True,exist_ok=True)
        try:
            with urllib.request.urlopen(url,timeout=20) as response: value=response.read(10485760)
            if len(value)>=10485760: raise ValueError('source file too large')
            with path.open('xb') as stream: stream.write(value)
            records[name]=dict(sha256=hashlib.sha256(value).hexdigest(),bytes=len(value),url=url)
        except Exception as error: records[name]=dict(error=type(error).__name__+': '+str(error),url=url)
    with (root/'source_receipt.json').open('x',encoding='utf-8') as stream: json.dump(dict(commit=REF,files=records,imports_executed=False),stream,indent=2)
    print(json.dumps(records),flush=True)


if __name__=='__main__': main()
