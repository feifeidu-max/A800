"""Apply the v13-to-v15 English changes to the Chinese reading edition."""
import hashlib
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
src = (HERE / '../中文版_v4/main_zh.tex').read_text(encoding='utf-8')

R = []

# --- header comment ---
R.append((r'''% CSCWD 2027 中文阅读版 v4（对应英文版 2026-11-28 08:16 修订，
% 本地基准：按模块润色_v13/main.tex）''',
          r'''% CSCWD 2027 中文阅读版 v5（对应英文版 2026-11-28 修订，
% 本地基准：english_v15/main.tex）'''))

# --- abstract ---
R.append((r'''即使新类别只在少数几次扫描中有标注，共享室内地图也必须能区分陌生物体与熟悉物体。在广义少样本三维点云分割中，对一个房间进行稠密标注可以获得大量标注点，却很少能为识别其他房间中的物体提供依据。我们复用模型在训练时已见过的标注，调整冻结模型分配标签的方式。线性读出为每个类别赋予相同的总权重，再将各类权重均分给该类的各个支持场景。我们根据读出在留出支持样本上的预测，确定其正则化强度，以及如何将校准后的读出概率与源模型预测融合。在两种冻结模型、两个室内基准和两种样本数设置构成的八组比较中，该读出均提高了平均 HM。在 ScanNet++ 五样本设置下，分层原型模型和双教师模型的 HM 分别提高了 4.847 和 4.794 个点。双教师模型的基类与新类 IoU 分别提高了 2.628 和 4.323 个点，且未使用任何新增标注。''',
          r'''共享室内地图需要在仅标注少量扫描的情况下，为新出现的物体赋予标签，同时不影响熟悉类别的识别。在广义少样本三维点云分割中，来自单个房间的大量标注点，几乎不能说明其他房间中的类别变化。我们复用训练时用过的标注来适配冻结模型的决策。线性读出为每个类别赋予相同的总权重，并在该类的各个支持场景间均分。留出的支持样本决定其正则化强度、温度，以及与原预测头并列时的融合权重。在我们复现的 HOP3D（一种基于分层正交原型的模型）上，读出使四个基准设置中的每一组支持注册都取得 HM 提升。在 ScanNet++ 五样本设置下，配对 HM 从 34.339 升至 39.186（+4.847 个点）；基类与新类 IoU 分别提高 2.767 和 4.366 个点。训练得到的权重与标注本身均未改变。'''))

# --- contribution bullet 2 ---
R.append((r'''\item 我们表明，即使源模型已用这些标注完成训练，标注仍有价值。对于双教师源模型~\cite{du2026}，在一样本和五样本设置下，复用标注使 ScanNet200~\cite{scannet200} 上的 HM 分别提高 0.399 和 0.722 个点，在 ScanNet++~\cite{scannetpp} 上分别提高 2.549 和 4.794 个点；合计该源模型与 HOP3D 的 40 组“源模型—支持注册”配对，其中 39 组的 HM 有所提高。''',
          r'''\item 我们表明，在 HOP3D~\cite{hop3d} 已用这些标注完成训练之后，标注仍能改善联合识别。在同一批冻结权重上，读出使 ScanNet200~\cite{scannet200} 在一样本和五样本设置下的 HM 分别提高 0.600 和 0.817 个点，在 ScanNet++~\cite{scannetpp} 上分别提高 2.552 和 4.847 个点；全部 20 组“设置—注册”配对均有提升。'''))

# --- open-vocabulary supervision paragraph ---
R.append((r'''GFS-VL~\cite{gfsvl} 将视觉—语言伪标签与稀疏的支持标注一同用于联合分割，而双教师共识方法~\cite{du2026}按可靠性对监督信号加权。''',
          r'''GFS-VL~\cite{gfsvl} 在训练联合分割器时，用视觉—语言伪标签补充稀疏的人工标注。'''))

# --- table caption ---
R.append((r'''\caption{全场景比较。\textbf{左侧的 HM 衡量基类与新类的联合识别效果}；B、N、A 给出诊断指标 IoU（\%）。HOP3D 的文献结果取自原论文~\cite{hop3d}；读出及其对照使用相同的冻结模型检查点、五组注册和两个推理种子。带底纹的行为本文方法；颜色较深的 HM 单元格标出该列最优结果（不含全监督）。}''',
          r'''\caption{全场景比较（\%）。HOP3D（文献结果）给出原论文报告的成绩~\cite{hop3d}；HOP3D（本文源模型）为关闭读出时的对照。高亮的 HM 增益在同一批冻结权重上比较读出关闭与开启两种情形，使用未舍入的分数计算。B／N／A 分别为基类、新类和全部类别的平均 IoU。}'''))

# --- table rows ---
R.append((r'''HOP3D~\cite{hop3d} & 43.42 & 45.52 & 29.32 & 34.34 & 68.45 & 31.80 & 39.52 & 67.36 & 34.38 & 41.32 & 61.72 & 19.23 & 36.23 & 62.40 & 23.70 & 39.18 \\
\midrule
\multicolumn{17}{l}{\emph{冻结源模型对照（未启用本文读出）}} \\
HOP3D（本文源模型） & 43.15 & 44.58 & 31.10 & 34.34 & 69.58 & 31.27 & 39.34 & 67.04 & 33.39 & 40.47 & 61.83 & 20.78 & 37.20 & 61.72 & 23.79 & 38.96 \\
双教师（源模型） & 43.24 & 45.98 & 31.58 & 34.37 & 69.93 & 31.30 & 39.43 & \textbf{68.73} & 34.55 & 41.75 & 62.40 & 21.15 & 37.65 & 61.81 & 23.82 & 39.01 \\
\midrule
\multicolumn{17}{l}{\textbf{本文的支持引导读出：四种设置下均取得最优 HM}} \\
\rowcolor{readoutrow}\textbf{本文（HOP3D）} & \cellcolor{readoutbest}\textbf{43.75} & 45.39 & 33.65 & \cellcolor{readoutbest}\textbf{39.19} & 69.62 & \textbf{31.90} & \textbf{39.84} & 67.08 & 34.31 & 41.21 & 64.20 & 22.83 & 39.38 & \textbf{64.49} & \textbf{28.16} & \textbf{42.69} \\
\rowcolor{readoutrow}\textbf{本文（双教师）} & 43.64 & \cellcolor{readoutbest}\textbf{46.71} & \cellcolor{readoutbest}\textbf{34.13} & 39.17 & \textbf{70.12} & 31.68 & 39.77 & 68.53 & \textbf{35.42} & \textbf{42.39} & \textbf{64.83} & \textbf{23.19} & \textbf{39.84} & 64.44 & 28.14 & 42.66 \\''',
          r'''HOP3D（文献结果）~\cite{hop3d} & 43.42 & 45.52 & 29.32 & 34.34 & 68.45 & 31.80 & 39.52 & 67.36 & 34.38 & 41.32 & 61.72 & 19.23 & 36.23 & 62.40 & 23.70 & 39.18 \\
\midrule
\multicolumn{17}{l}{\emph{在本文冻结的 HOP3D 复现模型上进行匹配实验}} \\
HOP3D（本文源模型） & 43.15 & 44.58 & 31.10 & 34.34 & 69.58 & 31.27 & 39.34 & 67.04 & 33.39 & 40.47 & 61.83 & 20.78 & 37.20 & 61.72 & 23.79 & 38.96 \\
\rowcolor{readoutrow}\textbf{HOP3D + 本文读出} & 43.75 & 45.39 & 33.65 & 39.19 & 69.62 & 31.90 & 39.84 & 67.08 & 34.31 & 41.21 & 64.20 & 22.83 & 39.38 & 64.49 & 28.16 & 42.69 \\
配对 HM 增益（百分点） & \cellcolor{readoutbest}\textbf{+0.600} & \cellcolor{readoutbest}\textbf{+0.817} & \cellcolor{readoutbest}\textbf{+2.552} & \cellcolor{readoutbest}\textbf{+4.847} & \multicolumn{12}{l}{\emph{同一批权重、注册与查询前向计算下，读出开启减去关闭的结果。}} \\'''))

# --- experimental setup ---
R.append((r'''\textbf{基准。}ScanNet200~\cite{scannet200} 用于检验新类众多时的联合识别能力（12 个基类、45 个新类；312 个验证扫描）。ScanNet++~\cite{scannetpp} 在高保真场景中检验同一任务，其预采样会将多个原始点映射到同一个查询单元（12 个基类、18 个新类；50 个验证场景）。在一样本和五样本设置下，我们使用注册种子 10、20、30、40 和 50，按类别、以扫描或分块为单位选取新类支持样本。基类支持样本取自训练标注。每类至多采样八个半径为 0.5 m 的局部块，每块至多采样 16 个获准使用的原始点，随后去重。

\textbf{基线与对照。}表~\ref{tab:main} 比较了基于原型的类别扩展（PIFS~\cite{pifs}）、原型传播（AttMPTI~\cite{attmpti}）、支持与查询之间的相关性建模（COSeg~\cite{coseg}）、几何词（GW~\cite{gw}）、视觉语言监督（GFS-VL~\cite{gfsvl}）和分层正交原型（HOP3D~\cite{hop3d}）。HOP3D 的文献结果行给出原作者报告的分数。“HOP3D（本文源模型）”与“本文（HOP3D）”使用此前训练好的同一复现模型，共用同一次查询前向计算，区别仅在于前者关闭读出、后者启用读出。先前的评估~\cite{du2026} 在 ScanNet200 五样本设置下报告的 HM 为 44.56；按下文的汇总方式，本次配对对照得到 44.578。增益取本次配对内的分数差。HOP3D 保留其原有监督方式；双教师源模型~\cite{du2026} 使用支持场景的完整标注校准教师模型，并使用训练标注审计 ScanNet200 的噪声。

\textbf{实现。}两个冻结的 PTv3~\cite{ptv3} 源模型均根据颜色与法线生成 256 维特征。推理采用 0.02 m 体素，通过每块至多含 102,400 个点的球形裁剪覆盖全部点，并对同一点在各次访问中得到的概率和特征分别取平均。ScanNet++ 保留 0.01 m 预采样的逆映射。岭回归拟合与校准均使用双精度；查询推理在单张 A800 上进行，禁用混合精度和 TF32（PyTorch 2.1.0，CUDA 11.8）。

\textbf{指标。}每次运行的预测结果确定后，独立评价器在整个验证集上累积混淆矩阵，排除标记为忽略的标签，并将并集为空的类别的 IoU 记为零。B、N 和 A 分别是基类、新类和全部类别的平均类别 IoU；HM 用于衡量 B 与 N 的平衡表现。对每项指标，先在每组注册内对推理种子 20261106 和 20261107 取平均，再对五组注册等权平均。计算增益时，按模型检查点、注册和推理种子配对，使用未经舍入的分数。''',
          r'''\textbf{基准。}ScanNet200~\cite{scannet200} 在 312 个验证扫描中涵盖 12 个基类和 45 个新类。ScanNet++~\cite{scannetpp} 在 50 个高保真验证场景中涵盖 12 个基类和 18 个新类，其查询映射为多对一。种子 10、20、30、40 和 50 定义了五组一样本与五样本注册。基类支持样本取自训练标注；新类支持样本遵循各注册的类别—扫描或类别—分块范围。每类至多抽取八个半径 0.5 m 的局部块，每块至多 16 个获准使用的点，随后去重。

\textbf{比较对象。}表~\ref{tab:main} 涵盖原型扩展（PIFS~\cite{pifs}）、标签传播（AttMPTI~\cite{attmpti}）、支持—查询相关性（COSeg~\cite{coseg}）、几何词（GW~\cite{gw}）、视觉—语言监督（GFS-VL~\cite{gfsvl}）和分层正交原型（HOP3D~\cite{hop3d}）。

\textbf{为什么使用匹配的 HOP3D 对照？}HOP3D（文献结果）是原作者对其权重的评价~\cite{hop3d}。HOP3D（本文源模型）则是在我们此前训练的复现模型上、关闭读出时的评价。为了单独考察读出，我们在完全相同的权重、支持样本、查询前向计算和计分方式下，比较关闭与开启两种情形。在 ScanNet200 五样本设置下，原论文报告 45.52 HM；我们的匹配分数为关闭时 44.5777、开启时 45.3944，增益 0.817 个点。若与 45.52 直接相减，会把读出的作用与不同权重、不同评价流程之间的差异混在一起。我们先前的分数 44.56~\cite{du2026} 是对这批复现权重的另一次独立评价。

\textbf{实现。}本文的 HOP3D 复现模型使用 PTv3~\cite{ptv3}、颜色与法线输入，输出 256 维特征。推理在覆盖全部点的球形裁剪内对概率和特征取平均（0.02 m 体素，每块至多 102,400 个点）。ScanNet++ 保留 0.01 m 预采样的逆映射。拟合与校准使用双精度；查询推理在单张 A800 上禁用混合精度和 TF32（PyTorch 2.1.0，CUDA 11.8）。

\textbf{指标。}预测完成后，独立评价器根据每次运行在整个验证集上的混淆矩阵计算 B、N、A 和 HM，排除标记为忽略的标签，并将并集为空的类别的 IoU 记为零。先在每组注册内对推理种子 20261106 和 20261107 取平均，再对各组注册等权平均。配对增益使用未经舍入的分数。'''))

# --- main results ---
R.append((r'''在四种设置下，少样本方法中的最高 HM 均由两种读出变体之一取得（表~\ref{tab:main}）。启用读出的 HOP3D 在 ScanNet200 一样本（43.75）和 ScanNet++ 五样本（39.19）设置下领先；双教师变体在 ScanNet200 五样本（46.71）和 ScanNet++ 一样本（34.13）设置下领先。与各自的冻结对照相比，在一样本／五样本设置下，HOP3D 的 HM 在 ScanNet200 上提高 0.600／0.817 个点，在 ScanNet++ 上提高 2.552／4.847 个点；双教师在两个数据集上的对应增益分别为 0.399／0.722 和 2.549／4.794 个点。

在 ScanNet++ 五样本设置下，基类和新类均有提升：HOP3D 的基类／新类 IoU 提高 2.767／4.366 个点，双教师提高 2.628／4.323 个点。在 ScanNet200 五样本设置下，双教师的基类 IoU 从 68.73 降至 68.53，新类 IoU 从 34.55 升至 35.42，联合指标 HM 提高 0.722 个点。因此，即使基类与新类之间的权衡不同，同一决策规则仍能改善联合识别。''',
          r'''读出使 HOP3D 在全部 20 组“设置—注册”配对中都得到改善（图~\ref{fig:gains} 左侧）。一样本／五样本设置下，ScanNet200 上的平均 HM 增益为 0.600／0.817 个点，ScanNet++ 上为 2.552／4.847 个点（表~\ref{tab:main}）。在 ScanNet++ 五样本设置下，新类 IoU（23.79 升至 28.16）与基类 IoU（61.72 升至 64.49）共同促成 HM 从 34.339 升至 39.186。在 ScanNet200 五样本设置下，新类 IoU 从 33.39 升至 34.31，基类 IoU 从 67.04 变为 67.08。'''))

# --- fig 2 caption ---
R.append((r'''\caption{各冻结源模型启用读出后的配对 HM 增益。每个点表示一组支持注册在两个推理种子上的平均增益；线段表示五组注册所观测到的增益范围，各面板右侧列出相应均值。40 个“源模型与注册”配对中有 39 个取得正增益。}''',
          r'''\caption{各支持注册上的 HM 增益：左侧为 HOP3D（主要结果），右侧为双教师学生模型（迁移验证）。每个点对两个推理种子取平均；线段覆盖五组注册，右侧列出相应均值。}'''))

# --- transfer paragraph ---
R.append((r'''\textbf{更换支持样本后，增益能否保持？}HOP3D 的 20/20 个配对和双教师的 19/20 个配对均取得 HM 提升（图~\ref{fig:gains}）。在 ScanNet++ 五样本设置下，两者的增益分别为 $4.847\pm0.670$ 和 $4.794\pm0.438$ 个点（先在每组注册内对推理种子取平均，再报告五组注册的均值 $\pm$ 样本标准差）。对同一骨干网络采用两种不同的训练方式，都能观察到增益。''',
          r'''\textbf{向第二种训练来源迁移。}我们的第二个冻结 PTv3 源模型是双教师论文~\cite{du2026} 的学生模型，该论文已被 PDCAT 2026 录用，目前正在出版流程中。其教师模型使用支持场景的完整标注进行校准，并使用训练标注完成 ScanNet200 的噪声审计。本文读出使该学生模型自身的预测在 20 组配对中的 19 组得到改善（图~\ref{fig:gains} 右侧）。在 ScanNet++ 五样本设置下，增益为 $4.794\pm0.438$ 个 HM 点，而 HOP3D 的对应值为 $4.847\pm0.670$ 个点（均为各组注册上的均值 $\pm$ 样本标准差）。'''))

# --- capacity wording ---
R.append((r'''\textbf{读出需要多大容量？}表~\ref{tab:capacity} 给出了两组各自配对的比较，均使用 ScanNet200 五样本设置下的双教师源模型。''',
          r'''\textbf{读出需要多大容量？}表~\ref{tab:capacity} 给出了两组各自配对的比较，均使用同一冻结的双教师学生模型，设置为 ScanNet200 五样本。'''))

# --- reconstruction wording ---
R.append((r'''我们在五样本设置的 24 个开发场景上选定 $\beta=0.75$，随后使用推理种子 20261106 在全部 50 个验证场景上进行评估（表~\ref{tab:reconstruction}）。''',
          r'''我们在双教师学生模型上，于五样本设置的 24 个开发场景中选定 $\beta=0.75$，随后使用推理种子 20261106 在全部 50 个验证场景上进行评估（表~\ref{tab:reconstruction}）。'''))

# --- table IV caption ---
R.append((r'''\caption{在 ScanNet++ 的全部 50 个验证场景上比较重建权重。HM 根据推理种子 20261106 和五组注册计算。固定配置为 $\beta=0.75$。}''',
          r'''\caption{在冻结的双教师学生模型上比较重建权重，并在 ScanNet++ 的全部 50 个验证场景上评价。HM 根据推理种子 20261106 和五组注册计算。固定配置为 $\beta=0.75$。}'''))

# --- conclusion ---
R.append((r'''用于训练三维分割模型的标注，也能在训练结束后改善模型的决策。拟合时，各类别权重相等，每个类别的权重再由该类的各个支持房间平分；读出对共享地图的影响程度则由留出支持样本上的预测决定。每组注册只需拟合一次，八组配对比较的平均 HM 均有提升。在 ScanNet++ 五样本设置下，两个冻结源模型的基类和新类 IoU 均同时提高。''',
          r'''用于训练三维分割模型的标注，也能在训练结束后改善模型的决策。拟合时各类别权重相等，每个类别的权重再由该类的各个支持房间平分；读出对共享地图的影响程度由留出支持样本上的预测决定。每组注册只需拟合一次，读出使 HOP3D 在全部 20 组匹配比较中得到改善。在 ScanNet++ 五样本设置下，它带来 4.847 个 HM 点的提升，同时改善基类与新类 IoU。因此，既有标注无需改动编码器，即可细化共享的室内地图。'''))

# --- bibliography: move du2026, update wording ---
R.append((r'''\bibitem{du2026}
Q. Du, Y. Chen, and C. Chen, ``Efficient dual-teacher consensus distillation with reliability-aware re-weighting for generalized few-shot 3D semantic segmentation,'' in \emph{Proc. PDCAT}, 2026, accepted for publication.
\bibitem{scannet200}''',
          r'''\bibitem{scannet200}'''))
R.append((r'''\bibitem{ptv3}''',
          r'''\bibitem{du2026}
Q. Du, Y. Chen, and C. Chen, ``Efficient dual-teacher consensus distillation with reliability-aware re-weighting for generalized few-shot 3D semantic segmentation,'' accepted for publication in \emph{Proc. PDCAT 2026}, forthcoming.
\bibitem{ptv3}'''))

zh = src
for old, new in R:
    assert zh.count(old) == 1, ('replacement target not unique: ' + old[:80])
    zh = zh.replace(old, new)

# --- validation ---
assert zh.count(r'\begin{document}') == 1 and zh.count(r'\end{document}') == 1
for env in ('figure*', 'table*', 'table', 'tabular*', 'equation', 'align',
            'thebibliography', 'itemize', 'abstract', 'IEEEkeywords'):
    b, e = zh.count(r'\begin{' + env + '}'), zh.count(r'\end{' + env + '}')
    assert b == e, (env, b, e)
cites = [c.strip() for g in re.findall(r'\\cite\{([^}]+)\}', zh) for c in g.split(',')]
keys = re.findall(r'\\bibitem\{([^}]+)\}', zh)
assert set(cites) == set(keys) and len(keys) == len(set(keys)) == 20, (set(cites) ^ set(keys), len(keys))
# bibliography order must now match English v15
en_bib = ['dey_context', 'gfsvl', 'hop3d', 'attmpti', 'coseg', 'scannet200', 'scannetpp',
          'pifs', 'gw', 'openscene', 'pla', 'regionplc', 'open3dis', 'closerlook',
          'r2d2', 'metaoptnet', 'tipadapter', 'guo2017', 'du2026', 'ptv3']
assert keys == en_bib, keys
assert zh.count(r'\rowcolor{readoutrow}') == 2  # main table readout row + ablation full row
assert zh.count(r'\cellcolor{readoutbest}') == 4
graphics = re.findall(r'\\includegraphics\[[^\]]*\]\{([^}]+)\}', zh)
assert graphics == ['fig1.pdf', 'registration_gains.pdf', 'qualitative_comparison.pdf'], graphics

dest = HERE / 'main_zh.tex'
assert not dest.exists(), 'use a fresh output name'
dest.write_text(zh, encoding='utf-8', newline='\n')
print({'out': str(dest), 'bytes': dest.stat().st_size,
       'sha256': hashlib.sha256(dest.read_bytes()).hexdigest(),
       'replacements': len(R), 'bib_order': keys})
