"""Remove the v22 typography overrides, retaining author content and figures."""
from pathlib import Path
import re
import sys

source, dest, original = map(Path, sys.argv[1:])
s = base = source.read_text(encoding='utf-8')
reference = original.read_text(encoding='utf-8')
start = s.index(r'\usepackage[protrusion=false,expansion=true]{microtype}')
end = s.index(r'\definecolor{metrichead}', start)
s = s[:start] + s[end:]
s = s.replace(r'\sgnormal', '').replace(r'\sgprose', '')
s = s.replace('\\parfillskip=0pt plus 1fil\\relax\n', '')
s = re.sub(r'(\\begin\{(?:figure|table)\*?\})\[!t\]', r'\1[t]', s)
assert not re.search(r'microtype|parfillskip|dbltextfloatsep|textfloatsep|sgnormal|sgprose|\[!t\]', s)
# The only preamble difference from the author's pre-override version is the two retired row colors.
refp = reference.split(r'\begin{document}',1)[0]
refp = '\n'.join(l for l in refp.split('\n') if not l.startswith((r'\definecolor{readoutrow}', r'\definecolor{readoutbest}')))
assert s.split(r'\begin{document}',1)[0].strip() == refp.strip()
assert re.findall(r'\\begin\{equation\}.*?\\end\{equation\}', s, re.S) == re.findall(r'\\begin\{equation\}.*?\\end\{equation\}', base, re.S)
for key in ('tab:main','tab:ablation','tab:capacity','tab:reconstruction'):
    def cells(t): return t.split(r'\label{'+key+'}',1)[1].split(r'\end{tabular*}',1)[0]
    assert cells(s) == cells(base), key
assert s.split(r'\begin{thebibliography}',1)[1] == base.split(r'\begin{thebibliography}',1)[1]
with dest.open('x', encoding='utf-8', newline='\n') as f: f.write(s)
print('Original conference preamble restored (excluding retired row colors). All display equations, table data and references retained.')
