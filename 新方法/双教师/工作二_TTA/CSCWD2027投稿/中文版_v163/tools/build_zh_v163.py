# -*- coding: utf-8 -*-
"""Build 中文版_v163/main_zh.tex from 中文版_v157/main_zh.tex (English v157 -> v163).

English v163 (cloud versions 158-163) changes:
- drop tabularx/tikz packages and the metrichead color definition;
  tables switch to plain tabular, main table gets tabcolsep=4pt
- abstract ending split into three sentences
- intro/contributions/related-work/method wording tightened
- new sentences: class-scene weight effect, held-out exclusion in calibration,
  separate diagnostic for neighborhood reconstruction
- several experiment sentences rephrased (metrics rounding, base-IoU change,
  point-level label change, NLL wording, capacity coefficients)
"""
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / '中文版_v157' / 'main_zh.tex'
EN = ROOT / '中文版_v163' / 'english_v163' / 'main.tex'
DEST = ROOT / '中文版_v163' / 'main_zh.tex'

zh = SRC.read_text(encoding='utf-8')
en = EN.read_text(encoding='utf-8')

R = []


def rep(old, new, n=1):
    R.append((old, new, n))


# ---- header comment ----
rep(r'''% CSCWD 2027 中文阅读版 v157（对应英文版云端 v157，2026-11-29 修订，
% 本地基准：english_v157/main.tex）''',
    r'''% CSCWD 2027 中文阅读版 v163（对应英文版云端 v163，2026-11-29 修订，
% 本地基准：english_v163/main.tex）''')

# ---- packages: drop tabularx / tikz ----
rep(r'\usepackage{booktabs,tabularx}', r'\usepackage{booktabs}')
rep(r'\usepackage{graphicx,tikz}', r'\usepackage{graphicx}')

# ---- drop the custom header color; use HTML cellcolor ----
rep(r'''
\definecolor{metrichead}{HTML}{EDF1F4}
''', '\n')
rep(r'\cellcolor{metrichead}', r'\cellcolor[HTML]{EDF1F4}')

# ---- main table sizing ----
rep('''\\fontsize{7.5}{9}\\selectfont
\\setlength{\\tabcolsep}{1.6pt}
\\renewcommand{\\arraystretch}{1.10}
''', '\\setlength{\\tabcolsep}{4pt}\n')

# ---- ablation table: plain tabular ----
rep('''\\begin{table*}[t]
\\centering\\small
\\caption{SGCA 在 HOP3D 上的消融：''',
    '''\\begin{table*}[t]
\\centering
\\caption{SGCA 在 HOP3D 上的消融：''')
rep('''\\label{tab:ablation}
\\setlength{\\tabcolsep}{4pt}
\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lccccrrrr@{}}''',
    '''\\label{tab:ablation}
\\begin{tabular}{lccccrrrr}''')
rep('''0.410 & 0.932 \\\\
\\bottomrule
\\end{tabular*}
\\end{table*}''',
    '''0.410 & 0.932 \\\\
\\bottomrule
\\end{tabular}
\\end{table*}''')

# ---- capacity table: plain tabular ----
rep('''\\begin{table}[t]
\\centering\\small
\\caption{ScanNet200 五样本设置下的分类器设计：''',
    '''\\begin{table}[t]
\\centering
\\caption{ScanNet200 五样本设置下的分类器设计：''')
rep(r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrr@{}}',
    r'\begin{tabular}{lrr}')
rep('''46.680 \\\\
\\bottomrule
\\end{tabular*}
\\end{table}''',
    '''46.680 \\\\
\\bottomrule
\\end{tabular}
\\end{table}''')
rep('''\\begin{table}[t]
\\centering\\small
\\caption{在冻结的双教师学生模型上比较重建权重''',
    '''\\begin{table}[t]
\\centering
\\caption{在冻结的双教师学生模型上比较重建权重''')

# ---- reconstruction table: plain tabular ----
rep(r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}',
    r'\begin{tabular}{lrrrr}')
rep('''\\end{tabular*}
\\end{table}''',
    '''\\end{tabular}
\\end{table}''')

# ---- abstract ending ----
rep(r'在 ScanNet++ 五样本设置下，配对 HM 从 34.339 升至 39.186（+4.847 个点）；基类与新类 IoU 分别提高 2.767 和 4.366 个点，而标注与冻结的模型权重保持不变。',
    r'在 ScanNet++ 五样本的匹配对比中，HM 从 34.339 升至 39.186（+4.847 个点）。基类与新类 IoU 分别提高 2.767 和 4.366 个点。两种方法使用相同的训练标注与冻结模型权重。')

# ---- intro ----
rep(r'广义少样本三维点云分割（GFS-PCS）正是依据有限的新类支持，把基类与新类放在一起识别~\cite{gfsvl,hop3d}。',
    r'广义少样本三维点云分割（GFS-PCS）正是依据一小组带标注的新类支持，把基类与新类放在一起识别~\cite{gfsvl,hop3d}。')
rep(r'适配必须同时均衡证据、控制有限支持下的拟合，并协调基类—新类决策。',
    r'适配必须同时均衡证据、限制对现有支持场景的过拟合，并协调基类与新类之间的决策。')
rep(r'模型用这些支持样本完成训练之后，同一批标注还能为它的预测贡献什么？',
    r'模型用这些支持样本完成训练之后，同一批标注还能为它在查询数据上的预测贡献什么？')
rep(r'因此，我们在保留源预测头的同时调整决策规则。',
    r'因此，我们在保留源分类器的同时调整决策规则。')
rep(r'当查询下采样复制点概率时，再由邻域步骤加以细化。',
    r'当多个原始点共享同一个下采样单元时，再由邻域步骤细化复制回这些点的概率。')

# ---- contributions ----
rep(r'\noindent 我们的三项贡献依次应对上述挑战：',
    r'我们的三项贡献依次应对上述挑战：')
rep(r'对同一类别而言，标注点较多的房间与标注点较少的房间拥有相同的总权重。',
    r'对同一类别而言，标注点较多的房间与任何稀疏标注的房间拥有相同的总权重。')
rep(r'在完整支持库上拟合一次即可服务所有查询场景。',
    r'我们在完整支持库上重新拟合，并在所有查询中复用该拟合。')
rep(r'全部 20 组“设置—注册”配对均有提升。',
    r'20 组“设置—注册”配对中的每一组都取得更高的查询 HM。')

# ---- related work ----
rep(r'\noindent\textbf{从支持匹配到联合分割。}', r'\textbf{从支持匹配到联合分割。}')
rep(r'\noindent\textbf{三维中的语言线索。}', r'\textbf{三维中的语言线索。}')
rep(r'\noindent\textbf{分类器适配。}', r'\textbf{分类器适配。}')
rep(r'HOP3D~\cite{hop3d} 在正交约束下按层级组织各类原型。',
    r'HOP3D~\cite{hop3d} 在正交约束下按层级组织基类与新类的原型。')
rep(r'在这里，注册标签有了第二种用途：在模型冻结之后拟合一个分类器。',
    r'在源模型冻结之后，我们用注册的训练标注在其三维特征上拟合一个独立的分类器。')
rep(r'我们在类别与场景之间均衡岭回归拟合，并在留出的支持点上选择其正则化强度、温度与融合权重。',
    r'我们的岭回归拟合在类别与场景之间取得均衡；其惩罚强度、温度与融合权重都在留出的支持点上调定。')

# ---- problem definition ----
rep(r'集合两侧的竖线表示其基数。', r'集合两侧的竖线表示其所围集合的基数。')
rep(r'（两者均为零时取零）', r'（两者均为零时定义为零）')
rep(r'$\rho>0$ 控制对 $\mathbf W$ 的 Frobenius 范数 $\|\cdot\|_{\rm F}$ 的惩罚。',
    r'$\rho>0$ 控制对适配分类器矩阵 $\mathbf W$ 的 Frobenius 范数 $\|\cdot\|_{\rm F}$ 的惩罚。')

# ---- method overview ----
rep(r'并用这些预测校准该拟合类别分数的尺度', r'并用这些预测校准所得类别分数的尺度')
rep(r'一一映射把概率复制回每个点；当多个点共享同一输出时，邻近且表面相容的锚点会细化其预测（第~\ref{sec:sgpred}~节）。',
    r'一一映射把概率复制到每个点；对于共享同一输出的多个点，邻近且表面相容的锚点会细化这些点的预测（第~\ref{sec:sgpred}~节）。')

# ---- sglearn ----
rep(r'每个类别获得总权重 $1/C$，并在其各场景间均分。$\mathbf X\in\R^{N_s\times d}$',
    r'每个类别获得总权重 $1/C$，并在其各场景间均分。从同一房间加入更多的点会降低各点的个体权重，但该房间对该类别的总贡献保持不变。$\mathbf X\in\R^{N_s\times d}$')
rep(r'共 $dC$ 个系数，57 类时为 14,592 个，30 类时为 7,680 个。',
    r'共 $dC$ 个系数，57 类情形为 14,592 个，30 类情形为 7,680 个。')

# ---- sgcal opening ----
rep(r'五样本设置下，每一折留出一个物理场景及其全部扫描、分块和类别。',
    r'留出的支持点不参与为其打分的岭回归拟合。源分类器保持冻结，并保留训练期间从注册支持样本中学到的内容。五样本设置下，每一折留出一个物理场景及其全部扫描、分块和类别。')

# ---- fusion selection / query fusion ----
rep(r'最终的矩阵、留出温度 $T_{\gamma^*}$ 与 $\alpha^*$ 在所有查询之间保持不变。',
    r'最终的矩阵、留出温度 $T_{\gamma^*}$ 与 $\alpha^*$ 在推理期间对所有查询保持不变。')
rep(r'岭回归系数与融合权重在各查询场景间保持不变。',
    r'岭回归系数与融合权重只需设定一次，并在各查询场景间复用。')

# ---- sgpred ----
rep(r'邻近且表面相容的锚点会细化这些复制值。',
    r'邻近且表面相容的锚点会细化每个点所继承的概率行。')
rep(r'无论其概率是复制的还是经邻域细化的。',
    r'无论该概率行是直接复制的还是经邻域细化的。')

# ---- experiments ----
rep(r'随后去重。', r'随后去除重复点。')
rep(r'适配增益在本文冻结的复现模型~\cite{du2026} 上测得。',
    r'适配增益在本文冻结的 HOP3D 复现模型~\cite{du2026} 上测得。')
rep(r'表~\ref{tab:main} 在相同的权重、支持样本与查询前向计算上对比原始 HOP3D 分类器（Our Impl.）与支持引导分类器自适应（SGCA）。',
    r'表~\ref{tab:main} 在每组注册相同的权重、支持样本与查询前向计算上，对比原始 HOP3D 分类器（Our Impl.）与支持引导分类器自适应（SGCA）。')
rep(r'增益使用未舍入的配对分数。', r'增益使用舍入前的配对分数。')

# ---- main results ----
rep(r'在 ScanNet200 五样本设置下，新类 IoU 从 33.39 升至 34.31，基类 IoU 从 67.04 升至 67.08。',
    r'在 ScanNet200 五样本设置下，新类 IoU 从 33.39 升至 34.31，而基类 IoU 的变化较小，从 67.04 变为 67.08。')

# ---- transfer / point-level ----
rep(r'每组注册先对两个推理种子取平均', r'每组注册先在同一对推理种子上取平均')
rep(r'原先被标为架子的点，如今勾勒出水槽的轮廓。',
    r'原先被冻结模型标为架子的点，如今勾勒出水槽的轮廓。')

# ---- ablation ----
rep(r'在 ScanNet++ 一样本设置下，SGCA 使源 NLL 降低 42.4\%。',
    r'在 ScanNet++ 的留出一样本支持样本上，SGCA 使冻结预测头的 NLL 降低 42.4\%。')
rep(r'在独立的查询场景上，相应的 ScanNet++ 一样本增益为 2.552 个 HM 点（表~\ref{tab:main}）。',
    r'在评价预测标签的独立查询评估中，相应的 ScanNet++ 一样本增益为 2.552 个 HM 点（表~\ref{tab:main}）。')

# ---- capacity / reconstruction / conclusion / ack ----
rep(r'原始特征以一半的系数（14,592 对 29,184）达到同等区间。',
    r'原始特征以一半的分类器系数（14,592 对 29,184）达到同等区间。')
rep(r'在五样本、单组注册的 27 个开发扫描上，概率平滑、特征平滑和分组融合分别使 HM 变化 $+0.002$、$-0.009$ 和 $+0.025$ 个点。',
    r'另有一组独立诊断在 27 个开发扫描上进行，使用单组五样本支持注册。在这些扫描上，概率平滑、特征平滑和分组融合分别使 HM 变化 $+0.002$、$-0.009$ 和 $+0.025$ 个点。分组融合的 HM 提升最大。')
rep(r'同时以相同的编码器与标注预算改善基类与新类 IoU。',
    r'同时改善基类与新类 IoU，且不改变已训练的编码器、不增加标注。')
rep(r'的部分资助。', r'的部分经费资助。')

# ---------------- apply with uniqueness assertions ----------------
for i, (old, new, n) in enumerate(R):
    c = zh.count(old)
    assert c == n, f'replacement #{i} matches {c} times, expected {n}: {old[:70]!r}'
    zh = zh.replace(old, new)

# ---------------- structural validation ----------------
ENVS = ['document', 'abstract', 'IEEEkeywords', 'figure*', 'figure', 'table*',
        'table', 'tabular*', 'tabular', 'equation', 'enumerate', 'thebibliography']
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

# retired tokens must be gone
for gone in ('tabularx', 'tikz', 'metrichead', '\\sgprose', 'sgnormal',
             'microtype', '读出', 'readoutrow', 'readoutbest', '\\rowcolor'):
    assert gone not in zh, f'token still present: {gone}'

# table structure parity with v163
for pat in ('\\begin{tabular*}{\\textwidth}', '\\begin{tabular}{lccccrrrr}',
            '\\begin{tabular}{lrr}', '\\begin{tabular}{lrrrr}', '\\end{tabular*}'):
    assert zh.count(pat) == en.count(pat), (pat, zh.count(pat), en.count(pat))

DEST.write_text(zh, encoding='utf-8', newline='\n')
digest = hashlib.sha256(zh.encode('utf-8')).hexdigest()
print(f'OK: {len(R)} replacement groups applied')
print(f'wrote {DEST} ({len(zh.encode("utf-8"))} bytes)')
print(f'sha256: {digest}')
