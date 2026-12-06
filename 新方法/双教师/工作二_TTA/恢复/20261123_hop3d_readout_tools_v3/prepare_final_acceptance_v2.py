"""Prepare a corrected, fresh post-run audit entry without overwriting v1."""
from pathlib import Path
base=Path(__file__).resolve().parent
source=base/'final_acceptance_v1.py'
text=source.read_text(encoding='utf-8')
old="need(record['status']=='complete','paired metric/provenance acceptance failed: '"
new="need(record['status']=='verified','paired metric/provenance acceptance failed: '"
assert text.count(old)==1
text=text.replace(old,new)
compile(text,str(base/'final_acceptance_v2.py'),'exec')
with (base/'final_acceptance_v2.py').open('x',encoding='utf-8',newline='\n') as stream:
    stream.write(text)
print('created fresh final_acceptance_v2.py')
