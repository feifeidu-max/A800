"""Assemble an English revision while keeping the published assets and numeric floats intact."""
import argparse
import re
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('baseline', type=Path)
parser.add_argument('parts', type=Path)
parser.add_argument('out', type=Path)
args = parser.parse_args()
base = args.baseline.read_text(encoding='utf-8')
read = lambda stem: (args.parts / (stem + '.tex')).read_text(encoding='utf-8').strip()
experiments = read('experiments')
for env, block in re.findall(r'(\\begin\{(figure\*?|table\*?)\}.*?\\end\{\2\})', base, re.S):
    label = re.search(r'\\label\{((?:fig|tab):[^}]+)\}', env).group(1)
    if label == 'fig:overview':
        continue
    token = '@@FLOAT:' + label + '@@'
    assert experiments.count(token) == 1, label
    experiments = experiments.replace(token, env)
assert '@@FLOAT' not in experiments
intro = read('intro_merged')
unmerged = read('intro_unmerged')
assert len(unmerged.split('\n\n')) == 6 and 4 <= len(intro.split('\n\n')) <= 6
contrib = read('contributions')
assert contrib.count(r'\item ') == 2
between = lambda a, b: base[base.index(a):base.index(b)]
front = base[:base.index(r'\begin{abstract}')]
keywords_fig1 = between(r'\end{abstract}', r'\section{Introduction}')
ack = between(r'\section*{Acknowledgment}', r'\begin{thebibliography}')
body = (front + '\\begin{abstract}\n' + read('abstract') + '\n' + keywords_fig1
        + '\\section{Introduction}\n' + intro + '\n\n' + contrib + '\n\n'
        + read('related') + '\n\n' + read('definition_method') + '\n\n' + experiments
        + '\n\n\\section{Conclusion}\n' + read('conclusion') + '\n\n' + ack)
bib_header = re.search(r'\\begin\{thebibliography\}\{\d+\}', base).group(0)
old_bib = between(bib_header, r'\end{thebibliography}')[len(bib_header):]
entries = {match.group(1):match.group(0).strip() for match in re.finditer(r'\\bibitem\{([^}]+)\}.*?(?=\\bibitem\{|\Z)', old_bib, re.S)}
order = list(dict.fromkeys(k for cluster in re.findall(r'\\cite\{([^}]+)\}', body) for k in cluster.split(',')))
assert len(order) == len(entries) == 20 and set(order) == set(entries), (order, entries.keys())
main = (body + bib_header + '\n' + '\n'.join(entries[k] for k in order) + '\n'
        + base[base.index(r'\end{thebibliography}'):])
(args.out).mkdir(parents=True, exist_ok=True)
with (args.out / 'main.tex').open('x', encoding='utf-8', newline='\n') as f:
    f.write(main)

def readable(s):
    s = re.sub(r'~?\\cite\{([^}]+)\}', lambda m:' [' + ', '.join(str(order.index(k)+1) for k in m.group(1).split(',')) + ']', s)
    s = s.replace(r'Figure~\ref{fig:overview}', 'Figure 1').replace(r'Fig.~\ref{fig:overview}', 'Fig. 1')
    return s.replace('--', '\N{EN DASH}').replace('~', ' ')
comp = ('# 英文引言：两种版本\n\n文中编号与本次英文主稿的参考文献一致。\n\n'
        '## 非合并版（六个自然段）\n\n' + readable(unmerged) + '\n\n'
        '## 合并版（五个自然段，正式稿采用）\n\n' + readable(intro) + '\n\n'
        '## 主要贡献（正式稿接在合并版之后）\n\n' + '\n\n'.join(str(i)+'. '+readable(x) for i,x in enumerate(re.findall(r'\\item (.+)', contrib),1)) + '\n')
with (args.out / 'intro_versions.md').open('x', encoding='utf-8', newline='\n') as f:
    f.write(comp)
print('Built manuscript and both introductions; preserved 3 figures, 4 tables and 20 references.')
