"""Apply the v16-to-v17 English changes to the Chinese reading edition."""
import hashlib
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
zh = (HERE / '../中文版_v6/main_zh.tex').read_text(encoding='utf-8')

R = []

R.append((r'''% CSCWD 2027 中文阅读版 v6（对应英文版 2026-11-28 修订，
% 本地基准：english_v16/main.tex）''',
          r'''% CSCWD 2027 中文阅读版 v7（对应英文版 2026-11-28 修订，
% 本地基准：english_v17/main.tex）'''))

R.append((r'''\section*{致谢}
作者通过 ZCode 使用了 OpenAI 语言模型。该模型依据作者的方法和实验记录，协助起草文稿并编写图形布局代码。''',
          r'''\section*{致谢}
广东省基础与应用基础研究基金（No.~2026A1515010388）与中国博士后科学基金会博士后资助计划（No.~GZC20251043）为本研究提供了部分资助。'''))

for old, new in R:
    assert zh.count(old) == 1, ('replacement target not unique: ' + old[:80])
    zh = zh.replace(old, new)

# --- validation ---
assert zh.count(r'\begin{document}') == 1 and zh.count(r'\end{document}') == 1
for env in ('figure*', 'table*', 'table', 'tabular*', 'equation', 'align',
            'thebibliography', 'enumerate', 'abstract', 'IEEEkeywords'):
    b, e = zh.count(r'\begin{' + env + '}'), zh.count(r'\end{' + env + '}')
    assert b == e, (env, b, e)
cites = [c.strip() for g in re.findall(r'\\cite\{([^}]+)\}', zh) for c in g.split(',')]
keys = re.findall(r'\\bibitem\{([^}]+)\}', zh)
assert set(cites) == set(keys) and len(keys) == len(set(keys)) == 20
labels = re.findall(r'\\label\{([^}]+)\}', zh)
refs = re.findall(r'\\(?:ref|eqref)\{([^}]+)\}', zh)
assert set(refs) <= set(labels), set(refs) - set(labels)
graphics = re.findall(r'\\includegraphics\[[^\]]*\]\{([^}]+)\}', zh)
assert graphics == ['fig1.pdf', 'registration_gains.pdf', 'qualitative_comparison.pdf'], graphics
assert 'ZCode 使用了 OpenAI' not in zh
assert '2026A1515010388' in zh and 'GZC20251043' in zh

dest = HERE / 'main_zh.tex'
assert not dest.exists(), 'use a fresh output name'
dest.write_text(zh, encoding='utf-8', newline='\n')
print({'out': str(dest), 'bytes': dest.stat().st_size,
       'sha256': hashlib.sha256(dest.read_bytes()).hexdigest(),
       'replacements': len(R)})
