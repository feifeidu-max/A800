import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
old = (root / 'inbound/v175-cloud/main_tex/main.tex').read_text(encoding='utf-8')
new = (root / 'main.tex').read_text(encoding='utf-8')

pat_eq = re.compile(r'\\begin\{equation\}.*?\\end\{equation\}', re.S)
pat_tab = re.compile(r'\\begin\{tabular\}.*?\\end\{tabular\}', re.S)

print('equations identical:', pat_eq.findall(old) == pat_eq.findall(new), len(pat_eq.findall(new)))
print('tables identical:', pat_tab.findall(old) == pat_tab.findall(new), len(pat_tab.findall(new)))
print('bibliography identical:', old.split(r'\begin{thebibliography}')[1] == new.split(r'\begin{thebibliography}')[1])

ol = [l for l in old.splitlines() if l.strip()]
nl = [l for l in new.splitlines() if l.strip()]
print('non-empty lines:', len(ol), '->', len(nl))
print('differing lines:', sum(1 for a, b in zip(ol, nl) if a != b))
