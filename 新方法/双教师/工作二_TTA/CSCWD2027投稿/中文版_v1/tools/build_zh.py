"""Assemble the Chinese reading edition: reuse vector figures, keep all numbers."""
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EN = ROOT.parent / '图表加强_v2/main.tex'
en = EN.read_text(encoding='utf-8')
body = (ROOT / 'main_zh_body.tex').read_text(encoding='utf-8')


def tikz_blocks(src):
    blocks = []
    pos = 0
    while True:
        t = src.find('\\begin{tikzpicture}', pos)
        if t < 0:
            break
        start = src.rfind('\\resizebox{\\textwidth}{!}{%', 0, t)
        assert start > 0, 'resizebox wrapper missing'
        end_tikz = src.find('\\end{tikzpicture}', t) + len('\\end{tikzpicture}')
        close = src.find('\n}\n', end_tikz)
        assert close > end_tikz
        blocks.append(src[start:close + 2])
        pos = close + 3
    assert len(blocks) == 2, len(blocks)
    return blocks


overview, gains = tikz_blocks(en)

# Bibliography is carried over verbatim so citation keys and metadata stay identical.
bib_start = en.find('\\begin{thebibliography}')
bib_end = en.find('\\end{thebibliography}') + len('\\end{thebibliography}')
bibliography = en[bib_start:bib_end]

# ---- figures: rebuild the point-cloud PNG as an all-ASCII PDF page ----
anchor = en.find('/Filter [/ASCIIHexDecode /FlateDecode]')
p_start = en.find('}{', anchor) + 2
p_end = en.find('>}\n', p_start) + 1
hexdata = en[p_start:p_end]
assert set(hexdata.replace('\n', '')) <= set('0123456789ABCDEF>')

content = b'q 504 0 0 240 0 0 cm /Im0 Do Q\n'
objs = [
    b'<< /Type /Catalog /Pages 2 0 R >>',
    b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
    b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 504 240] '
    b'/Resources << /ProcSet [/PDF /ImageC] /XObject << /Im0 5 0 R >> >> '
    b'/Contents 4 0 R >>',
    b'<< /Length ' + str(len(content)).encode() + b' >>\nstream\n' + content + b'endstream',
    b'<< /Type /XObject /Subtype /Image /Width 2100 /Height 1000 '
    b'/ColorSpace /DeviceRGB /BitsPerComponent 8 '
    b'/Filter [/ASCIIHexDecode /FlateDecode] /Length ' + str(len(hexdata)).encode() +
    b' >>\nstream\n' + hexdata.encode('ascii') + b'\nendstream',
]
out = bytearray(b'%PDF-1.4\n')
offsets = []
for i, obj in enumerate(objs, 1):
    offsets.append(len(out))
    out += f'{i} 0 obj\n'.encode() + obj + b'\nendobj\n'
xref = len(out)
out += f'xref\n0 {len(objs) + 1}\n'.encode()
out += b'0000000000 65535 f \n'
for off in offsets:
    out += f'{off:010d} 00000 n \n'.encode()
out += (f'trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n').encode()
assert all(b < 128 for b in out), 'PDF must stay pure ASCII for pasting'
pdf_path = ROOT / 'qualitative.pdf'
if pdf_path.exists():
    assert pdf_path.read_bytes() == bytes(out), 'existing image PDF differs from the rebuilt bytes'
else:
    with pdf_path.open('xb') as f:
        f.write(out)

# ---- tables, rebuilt with Chinese labels and the exact same numbers ----
main_table = r'''\begin{table*}[t]
\centering
\caption{两个数据集与两种 shot 设置下的统一基准比较。B、N、A 分别为基类、新类与全类平均 IoU（\%），HM 衡量联合识别。横线上方为文献报告值~\cite{gfsvl,hop3d}，下方为我们五组注册、两个推理种子的配对评价。全监督结果仅作无排名参照。底纹表示支持引导读出；加粗为不含全监督的各列最大值。}
\label{tab:main}
\fontsize{7.5}{9}\selectfont
\setlength{\tabcolsep}{1.8pt}
\renewcommand{\arraystretch}{1.12}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrrrrrrrrrr@{}}
\toprule
 & \multicolumn{8}{c}{\textbf{ScanNet200}} & \multicolumn{8}{c}{\textbf{ScanNet++}} \\
\cmidrule(lr){2-9}\cmidrule(lr){10-17}
方法 & \multicolumn{4}{c}{1-shot} & \multicolumn{4}{c}{5-shot} & \multicolumn{4}{c}{1-shot} & \multicolumn{4}{c}{5-shot} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}\cmidrule(lr){14-17}
 & B & N & A & HM & B & N & A & HM & B & N & A & HM & B & N & A & HM \\
\midrule
全监督 & 68.70 & 39.32 & 45.51 & 50.02 & 68.70 & 39.32 & 45.51 & 50.02 & 65.45 & 37.24 & 48.53 & 47.47 & 65.45 & 37.24 & 48.53 & 47.47 \\
\midrule
PIFS~\cite{pifs} & 17.84 & 2.87 & 6.02 & 4.88 & 28.78 & 3.82 & 9.07 & 6.71 & 36.66 & 4.95 & 17.63 & 8.71 & 39.98 & 5.74 & 19.44 & 10.03 \\
AttMPTI~\cite{attmpti} & 54.84 & 3.28 & 14.14 & 6.17 & 37.13 & 4.99 & 11.76 & 8.79 & 53.16 & 3.55 & 23.40 & 6.66 & 55.89 & 4.19 & 24.87 & 7.78 \\
COSeg~\cite{coseg} & 47.03 & 4.03 & 13.09 & 7.42 & 57.67 & 5.21 & 16.25 & 9.54 & 58.49 & 6.24 & 27.14 & 11.26 & 59.34 & 6.96 & 27.91 & 12.45 \\
GW~\cite{gw} & 55.23 & 6.47 & 16.74 & 11.56 & 59.28 & 8.30 & 19.03 & 14.55 & 46.71 & 6.63 & 22.66 & 11.59 & 51.35 & 11.03 & 27.16 & 18.15 \\
GFS-VL~\cite{gfsvl} & 68.48 & 29.18 & 37.45 & 40.92 & 67.57 & 31.67 & 39.23 & 43.12 & 61.39 & 19.42 & 36.21 & 29.47 & 60.05 & 21.66 & 37.02 & 31.82 \\
HOP3D~\cite{hop3d} & 68.45 & 31.80 & 39.52 & 43.42 & 67.36 & 34.38 & 41.32 & 45.52 & 61.72 & 19.23 & 36.23 & 29.32 & 62.40 & 23.70 & 39.18 & 34.34 \\
\midrule
\multicolumn{17}{l}{\emph{本文配对评价}} \\
HOP3D（重评） & 69.58 & 31.27 & 39.34 & 43.15 & 67.04 & 33.39 & 40.47 & 44.58 & 61.83 & 20.78 & 37.20 & 31.10 & 61.72 & 23.79 & 38.96 & 34.34 \\
\rowcolor{readoutrow}HOP3D + 读出 & 69.62 & \textbf{31.90} & \textbf{39.84} & \textbf{43.75} & 67.08 & 34.31 & 41.21 & 45.39 & 64.20 & 22.83 & 39.38 & 33.65 & \textbf{64.49} & \textbf{28.16} & \textbf{42.69} & \textbf{39.19} \\
双教师（重评） & 69.93 & 31.30 & 39.43 & 43.24 & \textbf{68.73} & 34.55 & 41.75 & 45.98 & 62.40 & 21.15 & 37.65 & 31.58 & 61.81 & 23.82 & 39.01 & 34.37 \\
\rowcolor{readoutrow}双教师 + 读出 & \textbf{70.12} & 31.68 & 39.77 & 43.64 & 68.53 & \textbf{35.42} & \textbf{42.39} & \textbf{46.71} & \textbf{64.83} & \textbf{23.19} & \textbf{39.84} & \textbf{34.13} & 64.44 & 28.14 & 42.66 & 39.17 \\
\bottomrule
\end{tabular*}
\end{table*}'''

ablation_table = r'''\begin{table*}[t]
\centering\small
\caption{纯 CPU 的支持侧组件分析。表中为加权折外 NLL（$\downarrow$），对五组注册取平均。Class 与 Scene 表示岭回归拟合时的类别均衡与场景均衡；每一行的验证损失权重保持固定。Temp. 与 Fusion 分别表示温度校准与源概率融合。一样本使用场景内点折，五样本使用物理场景留出。折外分数同时用于选择超参数与报告该支持侧目标。}
\label{tab:ablation}
\setlength{\tabcolsep}{4pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccrrrr@{}}
\toprule
 & \multicolumn{4}{c}{组件} & \multicolumn{2}{c}{ScanNet200} & \multicolumn{2}{c}{ScanNet++} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
变体 & 类别 & 场景 & 温度 & 融合 & 1-shot & 5-shot & 1-shot & 5-shot \\
\midrule
冻结源模型 & -- & -- & -- & -- & 0.391 & 0.925 & 0.712 & 1.245 \\
均匀拟合 & $\times$ & $\times$ & $\checkmark$ & $\checkmark$ & 0.254 & 0.908 & 0.415 & 1.011 \\
类别均衡 & $\checkmark$ & $\times$ & $\checkmark$ & $\checkmark$ & 0.254 & 0.864 & 0.412 & 0.934 \\
去掉温度 & $\checkmark$ & $\checkmark$ & $\times$ & $\checkmark$ & 0.391 & 0.925 & 0.711 & 1.228 \\
去掉源融合 & $\checkmark$ & $\checkmark$ & $\checkmark$ & $\times$ & 0.219 & 1.065 & 0.316 & 0.967 \\
\rowcolor{readoutrow}\textbf{完整读出} & $\checkmark$ & $\checkmark$ & $\checkmark$ & $\checkmark$ & 0.254 & 0.862 & 0.410 & 0.932 \\
\bottomrule
\end{tabular*}
\end{table*}'''

capacity_table = r'''\begin{table}[t]
\centering\small
\caption{ScanNet200 五样本下的读出表征比较：五组注册、两个推理种子，双教师源。各变体均使用支持侧选参。系数个数只计拟合出的分类器，不含偏置。}
\label{tab:capacity}
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrr@{}}
\toprule
输入表征 & 维度 & 系数个数 & HM \\
\midrule
原始特征 & 256 & 14{,}592 & \textbf{46.705} \\
随机线性投影 & 512 & 29{,}184 & 46.703 \\
投影 + ReLU & 512 & 29{,}184 & 46.680 \\
\bottomrule
\end{tabular*}
\end{table}'''

zh = body
zh = zh.replace('%%TIKZ_OVERVIEW%%', overview)
zh = zh.replace('%%TIKZ_GAINS%%', gains)
zh = zh.replace('%%MAIN_TABLE%%', main_table)
zh = zh.replace('%%ABLATION_TABLE%%', ablation_table)
zh = zh.replace('%%CAPACITY_TABLE%%', capacity_table)
zh = zh.replace('%%QUAL_INCLUDE%%', r'\includegraphics[width=\textwidth]{qualitative.pdf}')
zh = zh.replace('%%BIBLIOGRAPHY%%', bibliography)
assert not re.search(r'%%[A-Z_]+%%', zh), re.findall(r'%%[A-Z_]+%%', zh)

cites = [c.strip() for grp in re.findall(r'\\cite\{([^}]+)\}', zh) for c in grp.split(',')]
keys = re.findall(r'\\bibitem\{([^}]+)\}', zh)
assert set(cites) == set(keys), (set(cites) ^ set(keys))
labels = re.findall(r'\\label\{([^}]+)\}', zh)
refs = re.findall(r'\\(?:ref|eqref)\{([^}]+)\}', zh)
assert set(refs) <= set(labels), set(refs) - set(labels)

dest = ROOT / 'main_zh.tex'
with dest.open('x', encoding='utf-8', newline='\n') as f:
    f.write(zh)
print({'zh_tex': str(dest), 'bytes': dest.stat().st_size,
       'sha256': hashlib.sha256(dest.read_bytes()).hexdigest(),
       'pdf': str(pdf_path), 'pdf_bytes': pdf_path.stat().st_size,
       'citations': len(keys), 'labels': labels, 'tikz_blocks': 2})
