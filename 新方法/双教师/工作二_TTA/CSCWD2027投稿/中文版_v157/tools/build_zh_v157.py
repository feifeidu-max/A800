# -*- coding: utf-8 -*-
"""Build 中文版_v157/main_zh.tex from 中文版_v9/main_zh.tex (English v19 -> v157).

English v157 (cloud versions 150-157) changes:
- layout experiment reverted: no microtype, no sgprose/sgnormal, floats back to [t]
- title gains an "SGCA:" prefix
- related work paragraphs condensed; several method/experiment sentences tightened
- transfer paragraph gains per-benchmark mean gains; reconstruction gains a
  beta=0.75 vs beta=1 two-decimal agreement note; NLL paragraph condensed
"""
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / '中文版_v9' / 'main_zh.tex'
EN = ROOT / '中文版_v157' / 'english_v157' / 'main.tex'
DEST = ROOT / '中文版_v157' / 'main_zh.tex'

zh = SRC.read_text(encoding='utf-8')
en = EN.read_text(encoding='utf-8')

R = []


def rep(old, new, n=1):
    R.append((old, new, n))


# ---- header comment ----
rep(r'''% CSCWD 2027 中文阅读版 v9（对应英文版 2026-11-29 修订，
% 本地基准：english_v19/main.tex）''',
    r'''% CSCWD 2027 中文阅读版 v157（对应英文版云端 v157，2026-11-29 修订，
% 本地基准：english_v157/main.tex）''')

# ---- revert layout experiment: drop microtype guard + prose macros ----
rep('''\\usepackage{iftex}
\\ifPDFTeX
\\usepackage[protrusion=false,expansion=true]{microtype}
\\fi
% Use the conference measure for prose; preserve normal display and bibliography settings.
\\newcommand{\\sgprose}{\\parfillskip=0pt\\relax}
\\setlength{\\dbltextfloatsep}{13pt plus 2pt minus 2pt}
\\setlength{\\textfloatsep}{13pt plus 2pt minus 2pt}
\\newcommand{\\sgnormal}{\\parfillskip=0pt plus 1fil\\relax}
''', '')

# ---- drop all sgprose/sgnormal calls ----
rep(r'\begin{abstract}\sgprose', r'\begin{abstract}')
rep(r'\sgnormal\section{引言}\sgprose', r'\section{引言}')
rep(r'\begin{enumerate}\sgprose', r'\begin{enumerate}')
rep(r'\sgnormal\section{相关工作}\sgprose', r'\section{相关工作}')
rep(r'\sgnormal\section{问题定义}\sgprose', r'\section{问题定义}')
rep(r'\sgnormal\section{方法}\sgprose', r'\section{方法}')
rep(r'\sgnormal\subsection{类别—场景均衡的岭回归分类器学习}\label{sec:sglearn}\sgprose',
    r'\subsection{类别—场景均衡的岭回归分类器学习}\label{sec:sglearn}')
rep(r'\sgnormal\subsection{折外分类器校准}\label{sec:sgcal}\sgprose',
    r'\subsection{折外分类器校准}\label{sec:sgcal}')
rep(r'\sgnormal\subsection{源—适配概率融合}\label{sec:sgfusion}\sgprose',
    r'\subsection{源—适配概率融合}\label{sec:sgfusion}')
rep(r'\sgnormal\subsection{查询点语义预测}\label{sec:sgpred}\sgprose',
    r'\subsection{查询点语义预测}\label{sec:sgpred}')
rep(r'\sgnormal\section{实验}\sgprose', r'\section{实验}')
rep(r'\sgnormal\subsection{实验设置}\sgprose', r'\subsection{实验设置}')
rep(r'\sgnormal\subsection{主要结果}\sgprose', r'\subsection{主要结果}')
rep(r'\sgnormal\subsection{进一步实验}\sgprose', r'\subsection{进一步实验}')
rep(r'\sgnormal\subsection{消融实验}\sgprose', r'\subsection{消融实验}')
rep(r'\sgnormal\section{结论}\sgprose', r'\section{结论}')
rep(r'\sgnormal\section*{致谢}\sgprose', r'\section*{致谢}')
rep('''\\parfillskip=0pt plus 1fil\\relax

''', '')

# ---- floats back to [t] ----
rep(r'\begin{table*}[!t]', r'\begin{table*}[t]', n=2)
rep(r'\begin{figure*}[!t]', r'\begin{figure*}[t]', n=2)
rep(r'\begin{table}[!t]', r'\begin{table}[t]', n=2)

# ---- title ----
rep(r'\title{面向广义少样本三维点云分割的支持引导分类器自适应}',
    r'\title{SGCA：面向广义少样本三维点云分割的支持引导分类器自适应}')

# ---- contribution item 2 ----
rep(r'在全部支持上重新拟合一次，得到的分类器由所有查询场景共享。',
    r'在完整支持库上拟合一次即可服务所有查询场景。')

# ---- related work paragraph 1 ----
rep(r'\noindent\textbf{从支持匹配到联合分割。}PIFS~\cite{pifs} 利用原型使图像分割模型能够识别新类。在三维分割中，AttMPTI~\cite{attmpti} 从多个原型出发传播标签，而 COSeg~\cite{coseg} 对支持样本与查询样本的相关性建模。联合识别基类与新类还需解决迁移问题：几何词~\cite{gw}在类别之间传递局部形状线索，而 HOP3D~\cite{hop3d} 在正交约束下按层级组织各类原型。与这些工作不同，我们研究如何在训练结束后再次利用同一批支持样本。',
    r'\noindent\textbf{从支持匹配到联合分割。}PIFS~\cite{pifs} 利用原型为图像分割模型增加新类。在三维分割中，AttMPTI~\cite{attmpti} 从多个原型出发传播标签，而 COSeg~\cite{coseg} 对支持样本与查询样本的相关性建模。面向联合识别，几何词~\cite{gw} 在类别之间传递局部形状线索；HOP3D~\cite{hop3d} 在正交约束下按层级组织各类原型。')

# ---- related work paragraph 2 ----
rep(r'\noindent\textbf{三维分割中的语言线索。}OpenScene~\cite{openscene}、PLA~\cite{pla} 和 RegionPLC~\cite{regionplc} 将三维特征与语言关联，用于语义识别；Open3DIS~\cite{open3dis} 则使用二维掩码进行实例分割。在广义少样本分割中，GFS-VL~\cite{gfsvl} 在训练阶段把稠密的视觉—语言伪标签与稀疏人工标注结合。本文的区别在于适配的阶段：源模型一旦冻结，我们便用同一批注册标注拟合一个分类器。',
    r'\noindent\textbf{三维中的语言线索。}OpenScene~\cite{openscene}、PLA~\cite{pla} 和 RegionPLC~\cite{regionplc} 将三维特征与语言对齐；Open3DIS~\cite{open3dis} 则使用二维掩码进行实例分割。在广义少样本分割中，GFS-VL~\cite{gfsvl} 在训练阶段把稠密的视觉—语言伪标签与稀疏人工标签结合。在这里，注册标签有了第二种用途：在模型冻结之后拟合一个分类器。')

# ---- related work paragraph 3 ----
rep(r'\noindent\textbf{分类器适配。}少样本分类器可以复用已学到的特征~\cite{closerlook}；R2D2~\cite{r2d2} 和 MetaOptNet~\cite{metaoptnet} 分别将岭回归求解器与凸优化求解器嵌入元学习过程。Tip-Adapter~\cite{tipadapter} 将缓存的支持样本分数与冻结模型的预测相结合；温度缩放~\cite{guo2017}则用于调整置信度。针对稠密三维支持样本，我们在岭回归拟合时均衡不同类别与场景的影响，再利用留出的支持样本选择正则化强度、温度和源预测概率的融合权重。',
    r'\noindent\textbf{分类器适配。}少样本分类器复用已学到的特征~\cite{closerlook}。R2D2~\cite{r2d2} 和 MetaOptNet~\cite{metaoptnet} 分别在元学习中使用岭回归与凸优化求解器。Tip-Adapter~\cite{tipadapter} 将缓存的支持样本分数与冻结模型的预测相结合；温度缩放~\cite{guo2017}则用于调整置信度。我们在类别与场景之间均衡岭回归拟合，并在留出的支持点上选择其正则化强度、温度与融合权重。')

# ---- problem definition closing sentence ----
rep(r'独热行向量 $\mathbf e_{y_i}$ 仅在类别 $y_i$ 处为 1，其余为 0。非负权重 $w_i$ 在全部支持点上求和为 1。欧氏范数 $\|\cdot\|_2$ 度量每行的拟合误差；Frobenius 范数 $\|\cdot\|_{\rm F}$ 以强度 $\rho>0$ 惩罚 $\mathbf W$ 的规模。',
    r'独热行向量 $\mathbf e_{y_i}$ 仅在 $y_i$ 处为 1，其余为 0。非负点权重 $w_i$ 之和为 1。欧氏范数 $\|\cdot\|_2$ 度量逐行误差；$\rho>0$ 控制对 $\mathbf W$ 的 Frobenius 范数 $\|\cdot\|_{\rm F}$ 的惩罚。')

# ---- method overview paragraph 2 ----
rep(r'同一批留出预测随后决定岭惩罚强度，以及校准后的分类器与原预测头并列时应得的权重。我们在全部支持上重新拟合选定的分类器。推理时，两个分类器对同一查询特征打分，我们在选定权重下混合其概率（第~\ref{sec:sgfusion}~节）。一一映射把这些概率传递给原始点；当多个点共享同一编码器输出时，邻近且表面相容的表面会细化其预测（第~\ref{sec:sgpred}~节）。',
    r'这些留出预测决定岭惩罚强度，以及校准后的分类器与原预测头并列时的权重。我们在全部支持上重新拟合。推理时，两个分类器对同一查询特征打分，我们以该权重混合其概率（第~\ref{sec:sgfusion}~节）。一一映射把概率复制回每个点；当多个点共享同一输出时，邻近且表面相容的锚点会细化其预测（第~\ref{sec:sgpred}~节）。')

# ---- sgcal first paragraph ----
rep(r'五样本设置下，每一折从岭回归拟合中留出一个物理场景（含其全部扫描、分块和类别）。一样本设置下，我们对每个类别的点按原始坐标、扫描名称和原始点索引的字典序排序：前半部分构成一折（点数为奇数时前半部分多取一个点），其余构成另一折。这两折可以共用同一场景。我们要求五样本时每类至少覆盖两个场景、一样本时每类至少有两个不同的原始点，且每个训练折都保留全部类别。对候选集 $\Gamma=\{0.01,0.1,1\}$ 中的每个相对惩罚 $\gamma$，我们在训练折上重新计算 $w_i$ 与 $\rho_\gamma$。折外分数行向量 $\mathbf z_i^\gamma$ 为留出点 $i$ 在每个类别上的一个分数：',
    r'五样本设置下，每一折留出一个物理场景及其全部扫描、分块和类别。一样本设置下，我们对每个类别的点按原始坐标、扫描名称和原始点索引的字典序排序：前半部分（向上取整）构成一折，其余构成另一折；两折可以共用场景。我们要求五样本时每类至少覆盖两个场景、一样本时每类至少有两个不同的原始点，且每个训练折都保留全部类别。对 $\Gamma=\{0.01,0.1,1\}$ 中的每个相对惩罚 $\gamma$，我们在训练折上重新计算 $w_i$ 与 $\rho_\gamma$。所得行向量 $\mathbf z_i^\gamma$ 为留出点 $i$ 给出全部类别的分数：')

# ---- query fusion ending ----
rep(r'当 $\alpha^*=0$ 时，SGCA 直接返回源概率 $\mathbf p_m^{\rm unit}=\mathbf p_m^{0,\rm q}$，无需计算岭回归分类器。权重非零时，两个分类器共享相同的冻结特征。拟合与混合权重都不会随查询场景而改变。',
    r'当 $\alpha^*=0$ 时，SGCA 跳过岭回归分类器，直接使用冻结分类器的概率。否则，两个分类器共用同一次编码器前向的特征；岭回归系数与融合权重在各查询场景间保持不变。')

# ---- sgpred first paragraph ----
rep(r'逆映射 $\pi(j)$ 给出原始点 $j$ 在 $\mathcal C$ 中被指派的单元。比值 $r=|\mathcal P|/|\mathcal C|$ 是平均每个单元对应的原始点数。复制单元预测即得初始行向量 $\mathbf p_j=\mathbf p_{\pi(j)}^{\rm unit}$。在恒等映射协议（$r=1$）下，$\mathbf p_j^{\rm out}=\mathbf p_j$。当 $r>1$ 时，我们用邻近且表面相容的锚点细化这些复制的行向量。',
    r'逆映射 $\pi(j)$ 给出原始点 $j$ 在 $\mathcal C$ 中对应的单元。平均而言，$r=|\mathcal P|/|\mathcal C|$ 个点共享一个单元。每个点复制其单元的预测行：$\mathbf p_j=\mathbf p_{\pi(j)}^{\rm unit}$。恒等映射（$r=1$）返回 $\mathbf p_j^{\rm out}=\mathbf p_j$。当 $r>1$ 时，邻近且表面相容的锚点会细化这些复制值。')

# ---- implementation comparison sentence ----
rep(r'表~\ref{tab:main} 在相同的权重、支持样本与查询前向计算上比较 HOP3D（Our Impl.）与支持引导分类器自适应（SGCA）：前者使用原分类器，后者启用适配。',
    r'表~\ref{tab:main} 在相同的权重、支持样本与查询前向计算上对比原始 HOP3D 分类器（Our Impl.）与支持引导分类器自适应（SGCA）。')

# ---- main results ----
rep(r'SGCA 使冻结的 HOP3D 复现模型在全部 20 组“设置—注册”配对中都得到改善（图~\ref{fig:gains} 左侧）。一样本与五样本下的配对 HM 增益在 ScanNet200 上分别为 0.600 和 0.817 个点，在 ScanNet++ 上分别为 2.552 和 4.847 个点（表~\ref{tab:main}）。在 ScanNet++ 五样本设置下，新类 IoU 从 23.79 升至 28.16，基类 IoU 从 61.72 升至 64.49，使 HM 从 34.339 升至 39.186。在 ScanNet200 五样本设置下，新类 IoU 从 33.39 升至 34.31，基类 IoU 保持在 67 附近（67.04 至 67.08）。',
    r'SGCA 使全部 20 组匹配的 HOP3D“设置—注册”配对都取得 HM 提升（图~\ref{fig:gains} 左侧）。在一样本与五样本下，ScanNet200 上的配对增益分别为 0.600 和 0.817 个点，ScanNet++ 上分别为 2.552 和 4.847 个点（表~\ref{tab:main}）。在 ScanNet++ 五样本设置下，新类 IoU 从 23.79 升至 28.16，基类 IoU 从 61.72 升至 64.49，使 HM 从 34.339 升至 39.186。在 ScanNet200 五样本设置下，新类 IoU 从 33.39 升至 34.31，基类 IoU 从 67.04 升至 67.08。')

# ---- transfer paragraph ----
rep(r'\textbf{向第二种训练来源迁移。}我们的第二个冻结 PTv3 源模型是先前双教师研究~\cite{du2026} 中的学生模型。其教师模型使用支持场景的完整标注进行校准，并使用训练标注完成 ScanNet200 的噪声审计。SGCA 使该学生模型自身的预测在 20 组配对中的 19 组得到改善（图~\ref{fig:gains} 右侧）。在 ScanNet++ 五样本设置下，增益为 $4.794\pm0.438$ 个 HM 点，而 HOP3D 的对应值为 $4.847\pm0.670$ 个点（均为各组注册上的均值 $\pm$ 样本标准差）。',
    r'\textbf{向第二种训练来源迁移。}第二个冻结 PTv3 源模型是先前双教师研究~\cite{du2026} 中的学生模型。其教师模型使用支持场景的完整标注进行校准，并使用训练标注完成 ScanNet200 的噪声审计。SGCA 使其 HM 在 20 组配对中的 19 组得到提升（图~\ref{fig:gains} 右侧）。在 ScanNet200 上，一样本与五样本的平均增益分别为 0.399 和 0.722 个 HM 点。在 ScanNet++ 上，一样本增益为 2.549 个点。两个源模型都在 ScanNet++ 五样本上增益最大：学生模型为 $4.794\pm0.438$ 个点，HOP3D 为 $4.847\pm0.670$ 个点（均值为五组注册增益的均值 $\pm$ 样本标准差，每组注册先对两个推理种子取平均）。')

# ---- NLL paragraph ----
rep(r'NLL 衡量的是真实支持标签概率的提升，即使胜出类别不变也会体现。查询 IoU 只在预测标签变化时才会改变，因此表~\ref{tab:main} 检验的是对标签而非置信度的影响。在 ScanNet++ 一样本设置下，支持 NLL 的下降伴随查询场景上 2.552 个 HM 点的增益。',
    r'NLL 衡量的是对真实支持标签的置信度，即使预测类别保持不变。在独立的查询场景上，相应的 ScanNet++ 一样本增益为 2.552 个 HM 点（表~\ref{tab:main}）。')

# ---- reconstruction paragraph: add beta agreement sentences ----
rep(r'五组注册均有提升（表~\ref{tab:reconstruction}；种子 20261106，与双种子主要结果分开报告）。ScanNet200 使用恒等映射。',
    r'五组注册均有提升（表~\ref{tab:reconstruction}；种子 20261106，与双种子主要结果分开报告）。在两种样本数下，$\beta=0.75$ 与 $\beta=1$ 的 HM 值在小数点后两位上一致。前者在邻近锚点有贡献时保留四分之一的复制概率；后者仅使用其加权估计。ScanNet200 使用恒等映射。')

# ---------------- apply with uniqueness assertions ----------------
for i, (old, new, n) in enumerate(R):
    c = zh.count(old)
    assert c == n, f'replacement #{i} matches {c} times, expected {n}: {old[:70]!r}'
    zh = zh.replace(old, new)

# ---------------- structural validation ----------------
ENVS = ['document', 'abstract', 'IEEEkeywords', 'figure*', 'figure', 'table*',
        'table', 'tabular*', 'equation', 'enumerate', 'thebibliography']
for e in ENVS:
    b, t = zh.count(f'\\begin{{{e}}}'), zh.count(f'\\end{{{e}}}')
    assert b == t, f'env {e} unbalanced: {b} vs {t}'
    be = en.count(f'\\begin{{{e}}}')
    assert b == be, f'env {e} count {b} != english {be}'


def labels_of(text):
    return re.findall(r'\\label\{([^}]+)\}', text)


def refs_of(text):
    return re.findall(r'\\ref\{([^}]+)\}', text)


def cites_of(text):
    out = []
    for m in re.findall(r'\\cite\{([^}]+)\}', text):
        out += [k.strip() for k in m.split(',')]
    return out


def bibs_of(text):
    return re.findall(r'\\bibitem\{([^}]+)\}', text)


zh_lab, en_lab = labels_of(zh), labels_of(en)
assert sorted(zh_lab) == sorted(en_lab), (set(zh_lab) ^ set(en_lab))
assert not [r for r in refs_of(zh) if r not in zh_lab], 'dangling refs'
assert set(cites_of(zh)) == set(cites_of(en))
zh_bib, en_bib = bibs_of(zh), bibs_of(en)
assert zh_bib == en_bib and len(zh_bib) == 20

zh_gr = re.findall(r'\\includegraphics\[[^\]]*\]\{([^}]+)\}', zh)
en_gr = re.findall(r'\\includegraphics\[[^\]]*\]\{([^}]+)\}', en)
assert zh_gr == en_gr == ['fig1.pdf', 'registration_gains.pdf',
                          'qualitative_comparison.pdf'], zh_gr


def eqs(text):
    out = {}
    for m in re.finditer(r'\\begin\{(equation|align)\}(.*?)\\end\{\1\}', text, re.S):
        body = m.group(2)
        lab = re.search(r'\\label\{([^}]+)\}', body)
        out[lab.group(1) if lab else 'x@%d' % m.start()] = re.sub(r'\s+', ' ', body).strip()
    return out


eq_en, eq_zh = eqs(en), eqs(zh)
assert len(eq_en) == len(eq_zh) == 10, (len(eq_en), len(eq_zh))
bad = [k for k, v in eq_en.items() if eq_zh.get(k) != v]
assert not bad, f'equation mismatches: {bad}'

# v157 reverted the layout experiment
for gone in ('\\sgprose', '\\sgnormal', 'microtype', '\\parfillskip', '读出',
             'readoutrow', 'readoutbest', '\\rowcolor'):
    assert gone not in zh, f'token still present: {gone}'

# float placements match v157
for pat in ('\\begin{table*}[t]', '\\begin{figure*}[t]', '\\begin{table}[t]'):
    assert zh.count(pat) == en.count(pat) > 0, (pat, zh.count(pat), en.count(pat))
for pat in ('\\begin{table*}[!t]', '\\begin{figure*}[!t]', '\\begin{table}[!t]'):
    assert zh.count(pat) == 0, f'leftover !t float: {pat}'

DEST.write_text(zh, encoding='utf-8', newline='\n')
digest = hashlib.sha256(zh.encode('utf-8')).hexdigest()
print(f'OK: {len(R)} replacement groups applied')
print(f'wrote {DEST} ({len(zh.encode("utf-8"))} bytes)')
print(f'sha256: {digest}')
