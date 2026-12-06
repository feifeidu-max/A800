"""Print compact local waiting evidence without changing the remote experiment."""
import json
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')
root=Path(__file__).resolve().parents[1]
for name in ('20261123_hop3d_support_watch_v3_a1','20261123_hop3d_first_support_wait_a1'):
    p=root/name/'events.jsonl'
    if p.is_file():
        lines=p.read_text(encoding='utf-8').splitlines()
        print(name,lines[-1] if lines else 'no event')
