"""Assemble the updated Chinese reading edition from the latest English source."""
import hashlib
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
en = (ROOT / '英文最新_v1/main_en_latest.tex').read_text(encoding='utf-8')
body = (HERE / 'main_zh_body.tex').read_text(encoding='utf-8')

# TikZ gain figure: keep the author's exact coordinates.
start = en.find('\\resizebox{\\linewidth}{!}{%')
assert start > 0
end_tikz = en.find('\\end{tikzpicture}', start) + len('\\end{tikzpicture}')
close = en.find('\n}\n', end_tikz)
assert close > end_tikz
tikz = en[start:close + 2]

bib_start = en.find('\\begin{thebibliography}')
bib_end = en.find('\\end{thebibliography}') + len('\\end{thebibliography}')
bib = en[bib_start:bib_end]

zh = body
zh = zh.replace('%%FIG1%%', r'\includegraphics[width=\textwidth]{fig1.pdf}')
zh = zh.replace('%%TIKZ_GAINS%%', tikz)
zh = zh.replace('%%QUAL%%', r'\includegraphics[width=\textwidth]{qualitative.pdf}')
zh = zh.replace('%%BIB%%', bib)
assert not re.search(r'%%[A-Z0-9_]+%%', zh), re.findall(r'%%[A-Z0-9_]+%%', zh)

cites = [c.strip() for grp in re.findall(r'\\cite\{([^}]+)\}', zh) for c in grp.split(',')]
keys = re.findall(r'\\bibitem\{([^}]+)\}', zh)
assert set(cites) == set(keys), ('cite/bib mismatch', set(cites) ^ set(keys))
assert len(keys) == len(set(keys)) == 20, len(keys)
labels = re.findall(r'\\label\{([^}]+)\}', zh)
refs = re.findall(r'\\(?:ref|eqref)\{([^}]+)\}', zh)
assert set(refs) <= set(labels), set(refs) - set(labels)

dest = HERE / 'main_zh.tex'
assert not dest.exists(), 'use a fresh output name'
dest.write_text(zh, encoding='utf-8', newline='\n')
print({'out': str(dest), 'bytes': dest.stat().st_size,
       'sha256': hashlib.sha256(dest.read_bytes()).hexdigest(),
       'refs': len(keys), 'labels': labels,
       'figures': len(re.findall(r'\\begin\{figure\*?\}', zh)),
       'tables': len(re.findall(r'\\begin\{table\*?\}', zh))})
