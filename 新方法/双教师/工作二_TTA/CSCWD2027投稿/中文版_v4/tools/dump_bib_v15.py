"""Dump the v15 bibliography order and locate changed blocks for the Chinese sync."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
t = (ROOT / '中文版_v4/english_v15/main.tex').read_text(encoding='utf-8')

bib_start = t.find('\\begin{thebibliography}')
bib = t[bib_start:]
import re
print('v15 bib order:', re.findall(r'\\bibitem\{([^}]+)\}', bib))
i = bib.find('du2026')
print('---- du2026 entry in v15 ----')
print(bib[i - 15:i + 320])

old = (ROOT / '中文版_v4/main_zh.tex').read_text(encoding='utf-8')
zo = old[old.find('\\begin{thebibliography}'):]
print('---- zh v4 bib order ----')
print(re.findall(r'\\bibitem\{([^}]+)\}', zo))
print('---- zh v4 du2026 entry ----')
j = zo.find('du2026')
print(zo[j - 15:j + 320])
