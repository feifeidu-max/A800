"""Apply the v15-to-v16 English changes to the Chinese reading edition."""
import hashlib
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
zh = (HERE / '../中文版_v5/main_zh.tex').read_text(encoding='utf-8')

R = []

R.append((r'''% CSCWD 2027 中文阅读版 v5（对应英文版 2026-11-28 修订，
% 本地基准：english_v15/main.tex）''',
          r'''% CSCWD 2027 中文阅读版 v6（对应英文版 2026-11-28 修订，
% 本地基准：english_v16/main.tex）'''))

# --- introduction paragraphs 1-5 ---
R.append((r'''如果室内地图把白板标为窗框，那么即使人与机器人对位置的判断一致，两者所指的物体也可能不同。逐点语义标签为这类协作提供情境信息~\cite{dey_context}，但为每个新房间逐一标注的成本很高。广义少样本三维点云分割（GFS-PCS）要求系统为新的扫描数据赋予语义标签，标签既包括熟悉的基类，也包括由少量标注样例指定的新类~\cite{gfsvl,hop3d}。

对一块白板进行稠密扫描可以得到数千个点，但这些点只是该物体在某一特定房间中外观的一个样例。各类别的点数不同，出现这些类别的房间数也不同；少数几个场景无法涵盖所有查询场景中的几何形态与周边环境。此外，每个点只能获得一个标签，因此新类必须与监督更充分的基类直接竞争。

支持—查询匹配将标签从支持样例传递给查询点~\cite{attmpti,coseg}；视觉—语言监督~\cite{gfsvl}和分层原型~\cite{hop3d}有助于模型联合学习基类与新类。训练结束后，仍有一个不同的问题：对于已经冻结的模型，同一批标注还能发挥什么作用？若在其特征上拟合不加权的分类器，采样越密集的房间影响越大；分类器对这些房间的拟合效果也不能作为判断其在其他房间是否可靠的独立依据。若直接替换源预测头，还会丢失模型在训练中学到的类别区分能力。

我们将原预测头和已有标注视为同一决策的两种证据来源。预测头利用在多个训练场景中学到的类别差异，支持样本则指明特征空间中哪些已知位置应当判为哪一类。据此，我们调整标签分配规则，并依据新规则在未参与拟合的支持样本上的预测表现，确定调整的幅度。

图~\ref{fig:overview} 将这一决策过程分为支持建立与查询推理两个阶段。采用类别与场景均衡的岭回归拟合，可避免由采样点密度决定一个房间的影响。根据对留出支持样本的预测，确定正则化强度、温度，以及与冻结预测头融合时读出所占的权重。在全部支持样本上重新拟合后，所有查询场景均采用同一规则。当下采样导致多个原始点共用同一预测时，再通过独立的邻域处理步骤细化原始点的概率。''',
          r'''三维点云语义分割为室内导航、物体操作与人机交互提供物体标签。人与机器人工具可以把这些标签作为协作的情境信息共享~\cite{dey_context}。真实环境种类繁多，识别不能局限于预定义词表；而逐点标注需要判断三维结构、遮挡关系与物体边界。因此，用少量标注样例扩展感知能力，能以可接受的标注成本支撑协作。广义少样本三维点云分割（GFS-PCS）正是依据有限的新类支持，把基类与新类放在一起识别~\cite{gfsvl,hop3d}。

该任务包含三个相互关联的难点。第一，支持证据不均衡：各类别的点数、覆盖场景数与场景内数量差异明显，而相邻点往往描述同一物体。第二，少量场景只能覆盖有限的外观、几何与上下文，紧密拟合这些场景容易强化场景特有的关系。第三，基类与新类在共同标签空间中竞争，且监督规模与先验不同。因此，适配必须同时均衡证据、控制有限支持下的拟合，并协调基类—新类决策。

支持—查询匹配把标签从支持样例传递给查询点~\cite{attmpti,coseg}。在广义设置中，视觉—语言监督~\cite{gfsvl} 补充稀疏标注，分层原型~\cite{hop3d} 则在训练阶段组织基类与新类。我们要问的是一个互补的问题：模型用这些支持样本完成训练之后，同一批标注还能为它的预测贡献什么？

冻结的预测头保留了跨训练场景学到的类别区分；支持样本则指明在特征空间的哪些已知位置上，哪些标签应当胜出。不加权的拟合会让采样稠密的房间主导结果，而拟合点上的置信度也不足以说明该拟合在其他地方可靠。因此，我们在保留源预测头的同时调整决策规则。

由此形成三项设计选择（图~\ref{fig:overview}）。第一，按类别与物理场景为岭回归拟合赋权，以均衡证据。第二，利用拟合时留出的支持样本选择正则化强度。第三，这些支持样本上的分数决定读出的温度，以及它与冻结预测头并列时的权重。在全部支持上重新拟合后，同一规则服务于所有查询场景。当查询下采样复制概率时，再由独立的邻域步骤细化原始点的输出。'''))

# --- contributions: itemize -> enumerate with three titled items ---
R.append((r'''\noindent\textbf{本文贡献如下。}
\begin{itemize}
\item 我们使各类别对读出的影响相同，而不由各类点数决定其影响，并将每个类别的权重均分给包含该类的各个支持房间。新决策规则偏离冻结预测头的程度，由其对未参与拟合的支持样本的预测表现决定。
\item 我们表明，在 HOP3D~\cite{hop3d} 已用这些标注完成训练之后，标注仍能改善联合识别。在同一批冻结权重上，读出使 ScanNet200~\cite{scannet200} 在一样本和五样本设置下的 HM 分别提高 0.600 和 0.817 个点，在 ScanNet++~\cite{scannetpp} 上分别提高 2.552 和 4.847 个点；全部 20 组“设置—注册”配对均有提升。
\end{itemize}''',
          r'''\noindent\textbf{本文贡献如下。}
\begin{enumerate}
\item \textbf{类别—场景均衡。}赋权规则让每个类别在拟合中占相同份额，并在该类的各个物理场景间均分。因此，同一房间内更多的点不会增加它在该类中的总权重。
\item \textbf{少场景下的正则化。}我们通过预测未参与读出拟合的支持样本来选择岭正则化强度：五样本时留出整个房间，一样本时采用确定性的类内点折。重新拟合的一个分类器即可服务于该注册中的全部查询。
\item \textbf{校准的基类—新类决策。}由支持样本选出的混合权重，把读出与冻结预测头在其共享词表上结合起来。在匹配的 HOP3D~\cite{hop3d} 权重上，完整读出使 ScanNet200~\cite{scannet200} 在一样本和五样本设置下的 HM 分别提高 0.600 和 0.817 个点，在 ScanNet++~\cite{scannetpp} 上分别提高 2.552 和 4.847 个点；全部 20 组“设置—注册”配对均有提升。
\end{enumerate}'''))

# --- method overview paragraph ---
R.append((r'''图~\ref{fig:overview} 区分了支持建立与查询推理两个阶段。对于每组支持注册，我们先在岭回归拟合中均衡各类别和各房间的影响，再利用留出支持样本的分数校准读出，并确定读出的可信程度。这一过程每组注册只需执行一次。在查询阶段，重新拟合的读出与冻结的源预测头共享编码器特征；先融合二者的预测概率，再执行相应协议所需的重建。''',
          r'''图~\ref{fig:overview} 区分了支持建立与查询推理两个阶段。在建立阶段，类别与场景权重均衡证据，留出支持样本的分数引导岭正则化强度的选择，校准则在选定融合权重之前确定读出的置信度。在全部支持上重新拟合后，读出与冻结预测头对相同的查询特征打分，二者的概率在执行相应协议所需的重建之前完成混合。'''))

# --- table caption ---
R.append((r'''\caption{全场景比较（\%）。HOP3D（文献结果）给出原论文报告的成绩~\cite{hop3d}；HOP3D（本文源模型）为关闭读出时的对照。高亮的 HM 增益在同一批冻结权重上比较读出关闭与开启两种情形，使用未舍入的分数计算。B／N／A 分别为基类、新类和全部类别的平均 IoU。}''',
          r'''\caption{全场景比较（\%）。读出行中加粗的分数为所列少样本方法中的列最优。HOP3D（文献结果）给出原论文报告的成绩~\cite{hop3d}；高亮的 HM 增益以“HOP3D（本文源模型）”这一匹配的关闭读出对照为基准，使用未舍入的差值计算。B／N／A 分别为基类、新类和全部类别的平均 IoU。}'''))

# --- readout row: bold column bests ---
R.append((r'''\rowcolor{readoutrow}\textbf{HOP3D + 本文读出} & 43.75 & 45.39 & 33.65 & 39.19 & 69.62 & 31.90 & 39.84 & 67.08 & 34.31 & 41.21 & 64.20 & 22.83 & 39.38 & 64.49 & 28.16 & 42.69 \\''',
          r'''\rowcolor{readoutrow}\textbf{HOP3D + 本文读出} & \textbf{43.75} & 45.39 & \textbf{33.65} & \textbf{39.19} & \textbf{69.62} & \textbf{31.90} & \textbf{39.84} & 67.08 & 34.31 & 41.21 & \textbf{64.20} & \textbf{22.83} & \textbf{39.38} & \textbf{64.49} & \textbf{28.16} & \textbf{42.69} \\'''))

# --- comparisons paragraph: append provenance sentence ---
R.append((r'''\textbf{比较对象。}表~\ref{tab:main} 涵盖原型扩展（PIFS~\cite{pifs}）、标签传播（AttMPTI~\cite{attmpti}）、支持—查询相关性（COSeg~\cite{coseg}）、几何词（GW~\cite{gw}）、视觉—语言监督（GFS-VL~\cite{gfsvl}）和分层正交原型（HOP3D~\cite{hop3d}）。''',
          r'''\textbf{比较对象。}表~\ref{tab:main} 涵盖原型扩展（PIFS~\cite{pifs}）、标签传播（AttMPTI~\cite{attmpti}）、支持—查询相关性（COSeg~\cite{coseg}）、几何词（GW~\cite{gw}）、视觉—语言监督（GFS-VL~\cite{gfsvl}）和分层正交原型（HOP3D~\cite{hop3d}）。我们列出原始 HOP3D 成绩作为参照，并在本文冻结的复现模型~\cite{du2026} 上度量读出增益：对每组支持注册，在同一次查询前向计算中比较开启与关闭读出两种预测。'''))

# --- remove the "why matched control" paragraph ---
R.append((r'''
\textbf{为什么使用匹配的 HOP3D 对照？}HOP3D（文献结果）是原作者对其权重的评价~\cite{hop3d}。HOP3D（本文源模型）则是在我们此前训练的复现模型上、关闭读出时的评价。为了单独考察读出，我们在完全相同的权重、支持样本、查询前向计算和计分方式下，比较关闭与开启两种情形。在 ScanNet200 五样本设置下，原论文报告 45.52 HM；我们的匹配分数为关闭时 44.5777、开启时 45.3944，增益 0.817 个点。若与 45.52 直接相减，会把读出的作用与不同权重、不同评价流程之间的差异混在一起。我们先前的分数 44.56~\cite{du2026} 是对这批复现权重的另一次独立评价。
''', '\n'))

# --- bold run-in headers ---
R.append((r'''\textbf{哪些预测发生了变化？}图~\ref{fig:qualitative}''',
          r'''\textbf{逐点的标签变化。}图~\ref{fig:qualitative}'''))
R.append((r'''\textbf{哪些组件改善了对留出支持样本的拟合？}表~\ref{tab:ablation}''',
          r'''\textbf{支持加权、校准与融合。}表~\ref{tab:ablation}'''))
R.append((r'''\textbf{读出需要多大容量？}表~\ref{tab:capacity}''',
          r'''\textbf{特征表示与读出容量。}表~\ref{tab:capacity}'''))
R.append((r'''\textbf{邻域重建何时有效？}ScanNet++ 中''',
          r'''\textbf{跨查询映射的邻域重建。}ScanNet++ 中'''))

for old, new in R:
    assert zh.count(old) == 1, ('replacement target not unique: ' + old[:80])
    zh = zh.replace(old, new)

# --- validation ---
assert zh.count(r'\begin{document}') == 1 and zh.count(r'\end{document}') == 1
for env in ('figure*', 'table*', 'table', 'tabular*', 'equation', 'align',
            'thebibliography', 'enumerate', 'itemize', 'abstract', 'IEEEkeywords'):
    b, e = zh.count(r'\begin{' + env + '}'), zh.count(r'\end{' + env + '}')
    assert b == e, (env, b, e)
cites = [c.strip() for g in re.findall(r'\\cite\{([^}]+)\}', zh) for c in g.split(',')]
keys = re.findall(r'\\bibitem\{([^}]+)\}', zh)
assert set(cites) == set(keys) and len(keys) == len(set(keys)) == 20
labels = re.findall(r'\\label\{([^}]+)\}', zh)
refs = re.findall(r'\\(?:ref|eqref)\{([^}]+)\}', zh)
assert set(refs) <= set(labels), set(refs) - set(labels)
graphics = re.findall(r'\\includegraphics\[[^\]]*\]\{([^}]+)\}', zh)
assert graphics == ['fig1.pdf', 'registration_gains.pdf', 'qualitative_comparison.pdf'], graphics
assert zh.count(r'\textbf{为什么使用匹配的 HOP3D 对照？}') == 0
assert zh.count(r'\begin{enumerate}') == 1 and zh.count(r'\begin{itemize}') == 0

dest = HERE / 'main_zh.tex'
assert not dest.exists(), 'use a fresh output name'
dest.write_text(zh, encoding='utf-8', newline='\n')
print({'out': str(dest), 'bytes': dest.stat().st_size,
       'sha256': hashlib.sha256(dest.read_bytes()).hexdigest(),
       'replacements': len(R)})
