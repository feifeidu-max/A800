"""Compare every numbered equation between the English source and the Chinese draft."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def eqs(path):
    t = Path(path).read_text(encoding='utf-8')
    out = {}
    for m in re.finditer(r'\\begin\{(equation|align)\}(.*?)\\end\{\1\}', t, re.S):
        body = m.group(2)
        lab = re.search(r'\\label\{([^}]+)\}', body)
        out[lab.group(1) if lab else 'unlabeled@%d' % m.start()] = re.sub(r'\s+', ' ', body).strip()
    return out


en = eqs(ROOT / '按模块润色_v13/main.tex')
zh = eqs(ROOT / '中文版_v4/part_front.tex')
zh.update(eqs(ROOT / '中文版_v4/part_back.tex'))
print('EN labels:', list(en))
print('ZH labels:', list(zh))
for k, a in en.items():
    b = zh.get(k)
    same = b is not None and a == b
    print(('OK  ' if same else 'DIFF'), k)
    if not same and b is not None:
        print('   EN:', a[:260])
        print('   ZH:', b[:260])
for k in zh:
    if k not in en:
        print('EXTRA in ZH:', k, zh[k][:150])
