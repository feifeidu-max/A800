from pathlib import Path
import re
import json
import pymupdf

INIT = Path(r'D:\Users\feifei\.zcode\cli\pdf-cache\sess_ee55f557-496f-4db8-a692-56c12bc6f30e\pdf-674b28263b3f906c69cb24e0bcb470a2.pdf')
FINAL = Path(r'C:\Ai\a800\新方法\双教师\output\PDCAT_camera_ready\recheck_20261109\du_pdcat_v57.pdf')
OUT = Path(r'C:\Ai\a800\新方法\双教师\output\PDCAT_camera_ready\recheck_20261109\evidence')


def pages_text(p):
    d = pymupdf.open(p)
    return [pg.get_text() for pg in d], d


def norm(t):
    t = t.replace('\u00ad', '')
    t = re.sub(r'-\s*\n\s*', '', t)          # 连字符换行
    t = re.sub(r'\s+', ' ', t)
    t = t.replace('\u00a0', ' ')
    t = re.sub(r'\s+([,.;:])', r'\1', t)
    return t.strip()


ip, idoc = pages_text(INIT)
fp, fdoc = pages_text(FINAL)
itxt, ftxt = norm(' '.join(ip)), norm(' '.join(fp))

info = {
    'init_pages': len(idoc),
    'init_size_pt': [round(idoc[0].rect.width, 1), round(idoc[0].rect.height, 1)],
    'init_bytes': INIT.stat().st_size,
    'final_pages': len(fdoc),
    'final_size_pt': [round(fdoc[0].rect.width, 1), round(fdoc[0].rect.height, 1)],
    'final_bytes': FINAL.stat().st_size,
    'init_words': len(itxt.split()),
    'final_words': len(ftxt.split()),
}
(OUT / 'init_vs_final_meta.json').write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding='utf-8')
print(json.dumps(info, ensure_ascii=False))
(OUT / 'init_text.txt').write_text(itxt, encoding='utf-8')
(OUT / 'final_text.txt').write_text(ftxt, encoding='utf-8')

# 句子切分后做差异
def sentences(t):
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9(])', t)
    return [s.strip() for s in parts if len(s.strip()) > 25]

si, sf = sentences(itxt), sentences(ftxt)
print(json.dumps({'init_sentences': len(si), 'final_sentences': len(sf)}))

import difflib
sm = difflib.SequenceMatcher(None, si, sf, autojunk=False)
ops = []
for tag, i1, i2, j1, j2 in sm.get_opcodes():
    if tag == 'equal':
        continue
    ops.append({'op': tag, 'init': si[i1:i2], 'final': sf[j1:j2]})
(OUT / 'init_vs_final_diff.json').write_text(json.dumps(ops, ensure_ascii=False, indent=1), encoding='utf-8')
print(json.dumps({'changed_blocks': len(ops), 'deleted_sent': sum(len(o['init']) for o in ops), 'added_sent': sum(len(o['final']) for o in ops)}))
