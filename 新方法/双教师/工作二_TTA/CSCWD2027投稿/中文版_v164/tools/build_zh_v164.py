# -*- coding: utf-8 -*-
"""Build 中文版_v164/main_zh.tex from 中文版_v163/main_zh.tex (English v163 -> v164).

English v164 only restructures the related-work paragraph headings:
- "From support matching to joint segmentation." -> "Few-shot and generalized scene segmentation."
- "Language cues in 3D." heading removed (paragraph starts at OpenScene)
- "Adapting the classifier." -> "Closed-form adaptation and calibrated prediction."
"""
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / '中文版_v163' / 'main_zh.tex'
EN = ROOT / '中文版_v164' / 'english_v164' / 'main.tex'
DEST = ROOT / '中文版_v164' / 'main_zh.tex'

zh = SRC.read_text(encoding='utf-8')
en = EN.read_text(encoding='utf-8')

R = [
    (r'''% CSCWD 2027 中文阅读版 v163（对应英文版云端 v163，2026-11-29 修订，
% 本地基准：english_v163/main.tex）''',
     r'''% CSCWD 2027 中文阅读版 v164（对应英文版云端 v164，2026-11-29 修订，
% 本地基准：english_v164/main.tex）'''),
    (r'\textbf{从支持匹配到联合分割。}', r'\textbf{少样本与广义场景分割。}'),
    (r'\textbf{三维中的语言线索。}OpenScene', r'OpenScene'),
    (r'\textbf{分类器适配。}', r'\textbf{闭式适配与校准预测。}'),
]

for i, (old, new) in enumerate(R):
    c = zh.count(old)
    assert c == 1, f'replacement #{i} matches {c} times: {old[:60]!r}'
    zh = zh.replace(old, new)

# validation
for e in ['document', 'abstract', 'IEEEkeywords', 'figure*', 'figure', 'table*',
          'table', 'tabular*', 'tabular', 'equation', 'enumerate', 'thebibliography']:
    b, t = zh.count(f'\\begin{{{e}}}'), zh.count(f'\\end{{{e}}}')
    assert b == t, f'env {e} unbalanced'
    assert b == en.count(f'\\begin{{{e}}}'), f'env {e} count mismatch'

labels = lambda s: re.findall(r'\\label\{([^}]+)\}', s)
refs = lambda s: re.findall(r'\\ref\{([^}]+)\}', s)
assert sorted(labels(zh)) == sorted(labels(en))
assert not [r for r in refs(zh) if r not in labels(zh)]

cite = lambda s: sorted({k.strip() for m in re.findall(r'\\cite\{([^}]+)\}', s) for k in m.split(',')})
assert cite(zh) == cite(en)


def eqs(text):
    out = {}
    for m in re.finditer(r'\\begin\{(equation|align)\}(.*?)\\end\{\1\}', text, re.S):
        body = m.group(2)
        lab = re.search(r'\\label\{([^}]+)\}', body)
        out[lab.group(1) if lab else 'x@%d' % m.start()] = re.sub(r'\s+', ' ', body).strip()
    return out


assert eqs(zh) == eqs(en) and len(eqs(zh)) == 10

DEST.write_text(zh, encoding='utf-8', newline='\n')
print('OK: 4 replacement groups applied')
print(f'wrote {DEST} ({len(zh.encode("utf-8"))} bytes)')
print('sha256:', hashlib.sha256(zh.encode('utf-8')).hexdigest())
