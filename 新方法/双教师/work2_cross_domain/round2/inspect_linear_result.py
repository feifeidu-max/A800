from pathlib import Path
import argparse
import json
import hashlib
ap=argparse.ArgumentParser()
ap.add_argument('path')
args=ap.parse_args()
s=json.loads(Path(args.path).read_text(encoding='utf-8'))
d={k:v for k,v in s.items() if k!='summary_sha256'}
assert hashlib.sha256(json.dumps(d,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()==s['summary_sha256']
for k,v in s['candidates'].items():
    values=list(v['oof_by_seed'].values())
    print(k, json.dumps({n:[round(x[n],6) for x in values] for n in ['macro_positive_accuracy','macro_positive_ce','proxy_mass_loss','proxy_takeover']}))
print(json.dumps(s['selection'],ensure_ascii=False,indent=2))
