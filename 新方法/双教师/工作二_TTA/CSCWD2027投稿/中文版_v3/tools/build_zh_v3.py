"""Assemble the Chinese reading edition matching the 2026-11-28 English revision."""
import hashlib
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
en = (ROOT / '英文最新_v2/main.tex').read_text(encoding='utf-8')
body = (HERE / 'main_zh_body.tex').read_text(encoding='utf-8')

start = en.find('\\resizebox{\\linewidth}{!}{%')
assert start > 0
end_tikz = en.find('\\end{tikzpicture}', start) + len('\\end{tikzpicture}')
close = en.find('\n}\n', end_tikz)
tikz = en[start:close + 2]

bib = en[en.find('\\begin{thebibliography}'):en.find('\\end{thebibliography}') + len('\\end{thebibliography}')]

main_table = r'''\begin{table*}[t]
\centering
\caption{全场景比较。\textbf{左侧 HM 衡量基类—新类联合识别}；B／N／A 报告诊断 IoU（\%）。文献 HOP3D 采用原论文结果~\cite{hop3d}；对照与读出使用匹配的冻结权重、五组注册与两个推理种子。底纹行标识我们的方法；较深的 HM 单元格标记列最优（不含全监督）。}
\label{tab:main}
\fontsize{7.5}{9}\selectfont
\setlength{\tabcolsep}{1.6pt}
\renewcommand{\arraystretch}{1.10}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrr@{\hspace{6pt}}rrrrrrrrrrrr@{}}
\toprule
 & \multicolumn{4}{c}{\cellcolor{metrichead}\textbf{主指标：HM $\uparrow$}} & \multicolumn{6}{c}{ScanNet200：诊断 IoU} & \multicolumn{6}{c}{ScanNet++：诊断 IoU} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-11}\cmidrule(lr){12-17}
方法 & \multicolumn{2}{c}{ScanNet200} & \multicolumn{2}{c}{ScanNet++} & \multicolumn{3}{c}{1-shot} & \multicolumn{3}{c}{5-shot} & \multicolumn{3}{c}{1-shot} & \multicolumn{3}{c}{5-shot} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){12-14}\cmidrule(lr){15-17}
 & 1-shot & 5-shot & 1-shot & 5-shot & B & N & A & B & N & A & B & N & A & B & N & A \\
\midrule
全监督 & 50.02 & 50.02 & 47.47 & 47.47 & 68.70 & 39.32 & 45.51 & 68.70 & 39.32 & 45.51 & 65.45 & 37.24 & 48.53 & 65.45 & 37.24 & 48.53 \\
\midrule
PIFS~\cite{pifs} & 4.88 & 6.71 & 8.71 & 10.03 & 17.84 & 2.87 & 6.02 & 28.78 & 3.82 & 9.07 & 36.66 & 4.95 & 17.63 & 39.98 & 5.74 & 19.44 \\
AttMPTI~\cite{attmpti} & 6.17 & 8.79 & 6.66 & 7.78 & 54.84 & 3.28 & 14.14 & 37.13 & 4.99 & 11.76 & 53.16 & 3.55 & 23.40 & 55.89 & 4.19 & 24.87 \\
COSeg~\cite{coseg} & 7.42 & 9.54 & 11.26 & 12.45 & 47.03 & 4.03 & 13.09 & 57.67 & 5.21 & 16.25 & 58.49 & 6.24 & 27.14 & 59.34 & 6.96 & 27.91 \\
GW~\cite{gw} & 11.56 & 14.55 & 11.59 & 18.15 & 55.23 & 6.47 & 16.74 & 59.28 & 8.30 & 19.03 & 46.71 & 6.63 & 22.66 & 51.35 & 11.03 & 27.16 \\
GFS-VL~\cite{gfsvl} & 40.92 & 43.12 & 29.47 & 31.82 & 68.48 & 29.18 & 37.45 & 67.57 & 31.67 & 39.23 & 61.39 & 19.42 & 36.21 & 60.05 & 21.66 & 37.02 \\
HOP3D~\cite{hop3d} & 43.42 & 45.52 & 29.32 & 34.34 & 68.45 & 31.80 & 39.52 & 67.36 & 34.38 & 41.32 & 61.72 & 19.23 & 36.23 & 62.40 & 23.70 & 39.18 \\
\midrule
\multicolumn{17}{l}{\emph{冻结源对照（不含我们的读出）}} \\
HOP3D（我们的源） & 43.15 & 44.58 & 31.10 & 34.34 & 69.58 & 31.27 & 39.34 & 67.04 & 33.39 & 40.47 & 61.83 & 20.78 & 37.20 & 61.72 & 23.79 & 38.96 \\
双教师（源） & 43.24 & 45.98 & 31.58 & 34.37 & 69.93 & 31.30 & 39.43 & \textbf{68.73} & 34.55 & 41.75 & 62.40 & 21.15 & 37.65 & 61.81 & 23.82 & 39.01 \\
\midrule
\multicolumn{17}{l}{\textbf{我们的支持引导读出：四个设置的最优 HM}} \\
\rowcolor{readoutrow}\textbf{本文（HOP3D）} & \cellcolor{readoutbest}\textbf{43.75} & 45.39 & 33.65 & \cellcolor{readoutbest}\textbf{39.19} & 69.62 & \textbf{31.90} & \textbf{39.84} & 67.08 & 34.31 & 41.21 & 64.20 & 22.83 & 39.38 & \textbf{64.49} & \textbf{28.16} & \textbf{42.69} \\
\rowcolor{readoutrow}\textbf{本文（双教师）} & 43.64 & \cellcolor{readoutbest}\textbf{46.71} & \cellcolor{readoutbest}\textbf{34.13} & 39.17 & \textbf{70.12} & 31.68 & 39.77 & 68.53 & \textbf{35.42} & \textbf{42.39} & \textbf{64.83} & \textbf{23.19} & \textbf{39.84} & 64.44 & 28.14 & 42.66 \\
\bottomrule
\end{tabular*}
\end{table*}'''

zh = body
zh = zh.replace('%%FIG1%%', r'\includegraphics[width=\textwidth]{fig1.pdf}')
zh = zh.replace('%%TIKZ_GAINS%%', tikz)
zh = zh.replace('%%QUAL%%', r'\includegraphics[width=\textwidth]{qualitative.pdf}')
zh = zh.replace('%%MAIN_TABLE%%', main_table)
zh = zh.replace('%%BIB%%', bib)
assert not re.search(r'%%[A-Z0-9_]+%%', zh), re.findall(r'%%[A-Z0-9_]+%%', zh)

cites = [c.strip() for grp in re.findall(r'\\cite\{([^}]+)\}', zh) for c in grp.split(',')]
keys = re.findall(r'\\bibitem\{([^}]+)\}', zh)
assert set(cites) == set(keys), ('cite/bib mismatch', set(cites) ^ set(keys))
assert len(keys) == 20, len(keys)
labels = re.findall(r'\\label\{([^}]+)\}', zh)
refs = re.findall(r'\\(?:ref|eqref)\{([^}]+)\}', zh)
assert set(refs) <= set(labels), set(refs) - set(labels)
# the merged main table must appear exactly once, before the Experiments subsection
assert zh.count(r'\label{tab:main}') == 1
assert zh.index(r'\label{tab:main}') < zh.index(r'\subsection{实验设置}')

dest = HERE / 'main_zh.tex'
assert not dest.exists()
dest.write_text(zh, encoding='utf-8', newline='\n')
print({'out': str(dest), 'bytes': dest.stat().st_size,
       'sha256': hashlib.sha256(dest.read_bytes()).hexdigest(),
       'refs': len(keys), 'figures': len(re.findall(r'\\begin\{figure\*?\}', zh)),
       'tables': len(re.findall(r'\\begin\{table\*?\}', zh)),
       'colored_cells': zh.count('readoutbest')})
