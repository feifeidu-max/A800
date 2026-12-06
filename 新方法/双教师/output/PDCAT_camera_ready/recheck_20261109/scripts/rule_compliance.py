import zipfile
import re
from pathlib import Path

root = Path('C:/Ai/a800/新方法/双教师/output/PDCAT_submit_20261029/ol_push')
s = (root / 'main.tex').read_text(encoding='utf-8')

kw = re.search(r'\\keywords\{([^}]*)\}', s).group(1)
title = re.search(r'\\title\{([^}]*)\}', s).group(1)
abs_block = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', s, re.S).group(1)

print('title:', title)
print('title words lowercase:', [w for w in title.replace('-', ' ').split() if w[:1].islower()])
print('keywords:', kw.replace('\\and', '|'))
print('keyword first-letters:', [k.strip()[:1] for k in kw.split('\\and')])
print('abstract contains cite:', '\\cite' in abs_block)
print('figure envs:', s.count('\\begin{figure'), 'fig refs:', len(re.findall(r'\\ref\{fig:', s)))
print('table envs:', s.count('\\begin{table'), 'tab refs:', len(re.findall(r'\\ref\{tab:', s)))
print('credits env:', '\\begin{credits}' in s)
print('uses wrapfig/subfigure:', ('wrapfig' in s) or ('subfigure' in s))
print('running title:', re.search(r'\\titlerunning\{([^}]*)\}', s).group(1))
print('running author:', re.search(r'\\authorrunning\{([^}]*)\}', s).group(1))

z = zipfile.ZipFile('C:/Ai/a800/新方法/双教师/output/PDCAT2026_LNCS/springer-official-template.zip')
print('cls identical to official:', (root / 'llncs.cls').read_bytes() == z.read('llncs.cls'))
print('bst identical to official:', (root / 'splncs04.bst').read_bytes() == z.read('splncs04.bst'))
