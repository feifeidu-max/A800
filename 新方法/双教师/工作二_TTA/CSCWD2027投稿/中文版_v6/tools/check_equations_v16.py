"""Compare every numbered equation between English v16 and Chinese v6."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def eqs(path):
    t = Path(path).read_text(encoding='utf-8')
    out = {}
    for m in re.finditer(r'\\begin\{(equation|align)\}(.*?)\\end\{\1\}', t, re.S):
        body = m.group(2)
        lab = re.search(r'\\label\{([^}]+)\}', body)
        out[lab.group(1) if lab else 'x@%d' % m.start()] = re.sub(r'\s+', ' ', body).strip()
    return out


en = eqs(ROOT / '中文版_v5/english_v16/main.tex')
zh = eqs(ROOT / '中文版_v6/main_zh.tex')
print('EN equations:', len(en), 'ZH equations:', len(zh))
bad = [k for k, v in en.items() if zh.get(k) != v]
extra = [k for k in zh if k not in en]
print('mismatches:', bad)
print('extra:', extra)
assert not bad and not extra
print('all equations byte-identical after whitespace normalization')
