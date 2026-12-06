"""Assemble the Chinese reading edition from the two translated halves of English v13."""
import hashlib
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
EN = HERE.parent / '按模块润色_v13/main.tex'

front = (HERE / 'part_front.tex').read_text(encoding='utf-8').strip()
back = (HERE / 'part_back.tex').read_text(encoding='utf-8').strip()
assert '\\begin{document}' not in front and '\\begin{document}' not in back
assert re.search(r'\\end\{document\}\s*$', back), 'part_back must end at the bibliography'
back = re.sub(r'\\end\{document\}\s*$', '', back).rstrip()

en_preamble = EN.read_text(encoding='utf-8')
assert '\\usepackage{graphicx,tikz}' in en_preamble

preamble = r'''% ============================================================
% CSCWD 2027 中文阅读版 v4（对应英文版 2026-11-28 08:16 修订，
% 本地基准：按模块润色_v13/main.tex）
% 公式、表格数值、图文件与英文版一致；参考文献保留英文原文。
% 编译：XeLaTeX（ctex）。
% ============================================================
\documentclass[conference]{IEEEtran}
\usepackage[UTF8,fontset=fandol,scheme=plain]{ctex}
\setmainfont{TeX Gyre Termes}
\setsansfont{TeX Gyre Heros}
\usepackage{amsmath,amssymb}
\usepackage{booktabs,tabularx}
\usepackage[table]{xcolor}
\usepackage{graphicx,tikz}
\usepackage{cite,url}
\definecolor{readoutrow}{HTML}{EEF7F5}
\definecolor{readoutbest}{HTML}{CFE7DF}
\definecolor{metrichead}{HTML}{EDF1F4}
\newcommand{\R}{\mathbb R}

\begin{document}

\title{支持引导读出：面向广义少样本三维场景理解的冻结模型适配}
\author{\IEEEauthorblockN{杜其菲，陈耀佛，陈岑}
\IEEEauthorblockA{华南理工大学，中国广州\\
1312943093@qq.com, chenyaofo@scut.edu.cn, chencen@scut.edu.cn}}
\maketitle

'''

zh = preamble + front + '\n\n' + back + '\n\n\\end{document}\n'
zh = zh.replace(r'\includegraphics[width=\textwidth]{fig1.png}',
                r'\includegraphics[width=\textwidth]{fig1.pdf}')

# --- validation ---
assert not re.search(r'%%[A-Z0-9_]+%%', zh), re.findall(r'%%[A-Z0-9_]+%%', zh)
assert zh.count(r'\begin{document}') == 1 and zh.count(r'\end{document}') == 1
for env in ('figure*', 'table*', 'table', 'tabular*', 'equation', 'align',
            'thebibliography', 'itemize', 'aligned', 'abstract', 'IEEEkeywords',
            'IEEEauthorblockN', 'IEEEauthorblockA'):
    b, e = zh.count(r'\begin{' + env + '}'), zh.count(r'\end{' + env + '}')
    assert b == e, (env, b, e)
cites = [c.strip() for g in re.findall(r'\\cite\{([^}]+)\}', zh) for c in g.split(',')]
keys = re.findall(r'\\bibitem\{([^}]+)\}', zh)
assert set(cites) == set(keys), ('cite/bib mismatch', set(cites) ^ set(keys))
assert len(keys) == len(set(keys)) == 20, len(keys)
labels = re.findall(r'\\label\{([^}]+)\}', zh)
refs = re.findall(r'\\(?:ref|eqref)\{([^}]+)\}', zh)
assert set(refs) <= set(labels), set(refs) - set(labels)
graphics = re.findall(r'\\includegraphics\[[^\]]*\]\{([^}]+)\}', zh)
assert graphics == ['fig1.pdf', 'registration_gains.pdf', 'qualitative_comparison.pdf'], graphics
assert zh.count(r'\label{tab:main}') == 1

dest = HERE / 'main_zh.tex'
assert not dest.exists(), 'use a fresh output name'
dest.write_text(zh, encoding='utf-8', newline='\n')
print({'out': str(dest), 'bytes': dest.stat().st_size,
       'sha256': hashlib.sha256(dest.read_bytes()).hexdigest(),
       'refs': len(keys), 'graphics': graphics,
       'tables': zh.count(r'\begin{table'), 'figures': zh.count(r'\begin{figure')})
