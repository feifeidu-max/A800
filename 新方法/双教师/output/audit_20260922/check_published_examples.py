from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json, re
import fitz
import requests

root = Path(__file__).parent / 'published_examples'
root.mkdir(exist_ok=True)
items = [
 ('2025_pointumae', 'https://xavier-zenghl.github.io/assets/files/point-umae-icassp2025.pdf'),
 ('2025_activevisual', 'https://xavier-zenghl.github.io/assets/files/active-visual-learning.pdf'),
 ('2024_pacas', 'https://oulurepo.oulu.fi/bitstream/handle/10024/50041/nbnfioulu-202405284011.pdf?isAllowed=y&sequence=1'),
 ('2023_sound', 'https://opus.lib.uts.edu.au/bitstream/10453/172604/2/Anomalous%20Sound%20Detection%20Using%20Audio%20Representation%20with%20Machine%20ID%20Based%20Contrastive%20Learning%20Pretraining.pdf'),
 ('2026_msvs', 'https://lingfengyao.github.io/papers/MSVS.pdf'),
]

def inspect(item):
    key, url = item
    try:
        path = root / (key + '.pdf')
        if not path.exists():
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            if not r.content.startswith(b'%PDF'):
                raise ValueError('Not PDF')
            path.write_bytes(r.content)
        doc = fitz.open(path)
        texts = [p.get_text(sort=True) for p in doc]
        (root / (key + '.txt')).write_text('\n\n'.join(f'PAGE {i+1}\n{t}' for i,t in enumerate(texts)), encoding='utf-8')
        hits = []
        for i, t in enumerate(texts):
            for m in re.finditer(r'ethic|conflict.{0,25}interest|competing.{0,25}interest|declaration|acknowledg|authorized licensed|10\.1109|©|copyright', t, flags=re.I):
                hits.append({'page':i+1,'text':t[max(0,m.start()-60):m.end()+210].replace('\n',' ')})
        for i in sorted({0,len(doc)-2,len(doc)-1}):
            doc[i].get_pixmap(matrix=fitz.Matrix(1.4,1.4)).save(root / f'{key}_p{i+1}.jpg')
        info = {'id':key, 'url':url,'pages':len(doc),'metadata':doc.metadata,'hits':hits,'end_sections':texts[-2][:3500]}
        return info
    except Exception as exc:
        return {'id':key,'error':str(exc)}

with ThreadPoolExecutor(max_workers=5) as pool:
    results = list(pool.map(inspect,items))
(root/'checks.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
for info in results:
    info.pop('metadata',None)
    info.pop('end_sections',None)
    print(json.dumps(info,ensure_ascii=True))
