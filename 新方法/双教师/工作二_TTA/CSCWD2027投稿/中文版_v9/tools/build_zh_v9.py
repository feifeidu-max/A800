# -*- coding: utf-8 -*-
"""Build 中文版_v9/main_zh.tex from 中文版_v8/main_zh.tex (English v18 -> v19 sync).

English v19 highlights reflected here:
- method renamed to Support-Guided Classifier Adaptation (SGCA)
- title/abstract/contributions/method subsections rewritten
- main table moved before Problem Definition, gain row removed, no row shading
- registration_gains figure moved into Method; qualitative figure + ablation
  table moved to the top of Experiments
- \\sgprose/\\sgnormal paragraph-shape macros and microtype added
"""
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / '中文版_v8' / 'main_zh.tex'
EN = ROOT / '中文版_v8' / 'english_v19' / 'main.tex'
DEST = ROOT / '中文版_v9' / 'main_zh.tex'

zh = SRC.read_text(encoding='utf-8')
en = EN.read_text(encoding='utf-8')

R = []


def rep(old, new):
    R.append((old, new))


# ---- header comment ----
rep(r'''% CSCWD 2027 中文阅读版 v8（对应英文版 2026-11-28 修订，
% 本地基准：english_v18/main.tex）''',
    r'''% CSCWD 2027 中文阅读版 v9（对应英文版 2026-11-29 修订，
% 本地基准：english_v19/main.tex）''')

# ---- preamble: shading colors -> microtype + prose macros ----
rep(r'''\definecolor{readoutrow}{HTML}{EEF7F5}
\definecolor{readoutbest}{HTML}{CFE7DF}''',
    r'''\usepackage{iftex}
\ifPDFTeX
\usepackage[protrusion=false,expansion=true]{microtype}
\fi
% Use the conference measure for prose; preserve normal display and bibliography settings.
\newcommand{\sgprose}{\parfillskip=0pt\relax}
\setlength{\dbltextfloatsep}{13pt plus 2pt minus 2pt}
\setlength{\textfloatsep}{13pt plus 2pt minus 2pt}
\newcommand{\sgnormal}{\parfillskip=0pt plus 1fil\relax}''')

# ---- title ----
rep(r'\title{支持引导读出：面向广义少样本三维场景理解的冻结模型适配}',
    r'\title{面向广义少样本三维点云分割的支持引导分类器自适应}')

# ---- abstract ----
rep(r'''\begin{abstract}
共享室内地图需要在仅标注少量扫描的情况下，为新出现的物体赋予标签，同时不影响熟悉类别的识别。在广义少样本三维点云分割中，来自单个房间的大量标注点，几乎不能说明其他房间中的类别变化。我们复用训练时用过的标注来适配冻结模型的决策。线性读出为每个类别赋予相同的总权重，并在该类的各个支持场景间均分。留出的支持样本决定其正则化强度、温度，以及与原预测头并列时的融合权重。在我们复现的 HOP3D（一种基于分层正交原型的模型）上，读出使四个基准设置中的每一组支持注册都取得 HM 提升。在 ScanNet++ 五样本设置下，配对 HM 从 34.339 升至 39.186（+4.847 个点）；基类与新类 IoU 分别提高 2.767 和 4.366 个点。训练得到的权重与标注本身均未改变。
\end{abstract}''',
    r'''\begin{abstract}\sgprose
共享室内地图需要在仅标注少量扫描的情况下，为新出现的物体赋予标签，同时不影响熟悉类别的识别。在广义少样本三维点云分割中，来自单个房间的大量标注点，几乎不能说明其他房间中的类别变化。我们提出支持引导分类器自适应（SGCA），在分割模型冻结之后复用训练标注。岭回归分类器为每个类别赋予相同的权重，并在该类的各个支持场景间均分。留出支持样本上的预测决定岭惩罚强度，校准分类器的分数，并确定它与原分类器并列时的影响权重。在我们复现的 HOP3D（一种基于分层正交原型的模型）上，SGCA 使四个基准设置中的每一组支持注册都取得 HM 提升。在 ScanNet++ 五样本设置下，配对 HM 从 34.339 升至 39.186（+4.847 个点）；基类与新类 IoU 分别提高 2.767 和 4.366 个点，而标注与冻结的模型权重保持不变。
\end{abstract}''')

# ---- fig 1 caption ----
rep(r'\caption{支持引导读出。在建立阶段，类别—场景权重均衡岭回归拟合；留出的支持样本在全部支持重拟合之前选定正则化强度、温度 $T$ 和读出权重 $\alpha$。查询场景复用拟合得到的矩阵 $\mathbf W$、$T$ 和 $\alpha$，融合读出概率与源概率。}',
    r'\caption{支持引导分类器自适应（SGCA）。支持标签确定岭回归分类器、其分数温度 $T$ 与融合权重 $\alpha$。每个查询场景复用拟合得到的矩阵 $\mathbf W$、$T$ 和 $\alpha$，结合两个分类器并为原始点赋予标签。}')

# ---- introduction ----
rep(r'\section{引言}',
    r'\sgnormal\section{引言}\sgprose')

rep(r'由此形成三项设计选择（图~\ref{fig:overview}）。第一，按类别与物理场景为岭回归拟合赋权，以均衡证据。第二，利用拟合时留出的支持样本选择正则化强度。第三，这些支持样本上的分数决定读出的温度，以及它与冻结预测头并列时的权重。在全部支持上重新拟合后，同一规则服务于所有查询场景。当查询下采样复制概率时，再由独立的邻域步骤细化原始点的输出。',
    r'我们提出支持引导分类器自适应（SGCA；图~\ref{fig:overview}）。第一，按类别与物理场景均衡岭回归拟合。第二，利用拟合时留出的支持样本选择正则化强度。第三，同一批支持样本上的分数决定适配分类器的温度，以及它与冻结预测头并列时的权重。在全部支持上重新拟合后，SGCA 将同一决策规则应用于每个查询场景；当查询下采样复制点概率时，再由邻域步骤加以细化。')

rep(r'''\noindent\textbf{本文贡献如下。}
\begin{enumerate}
\item \textbf{类别—场景均衡。}赋权规则让每个类别在拟合中占相同份额，并在该类的各个物理场景间均分。因此，同一房间内更多的点不会增加它在该类中的总权重。
\item \textbf{少场景下的正则化。}我们通过预测未参与读出拟合的支持样本来选择岭正则化强度：五样本时留出整个房间，一样本时采用确定性的类内点折。重新拟合的一个分类器即可服务于该注册中的全部查询。
\item \textbf{校准的基类—新类决策。}由支持样本选出的混合权重，把读出与冻结预测头在其共享词表上结合起来。在匹配的 HOP3D~\cite{hop3d} 权重上，完整读出使 ScanNet200~\cite{scannet200} 在一样本和五样本设置下的 HM 分别提高 0.600 和 0.817 个点，在 ScanNet++~\cite{scannetpp} 上分别提高 2.552 和 4.847 个点；全部 20 组“设置—注册”配对均有提升。
\end{enumerate}''',
    r'''\noindent 我们的三项贡献依次应对上述挑战：
\begin{enumerate}\sgprose
\item \textbf{类别—场景均衡。}我们让每个类别在拟合中占相同份额，并在包含该类别的房间之间分配。对同一类别而言，标注点较多的房间与标注点较少的房间拥有相同的总权重。
\item \textbf{少场景下的正则化。}我们在留出的支持样本上选择岭惩罚强度：五样本时留出整个房间，一样本时采用类内点折。在全部支持上重新拟合一次，得到的分类器由所有查询场景共享。
\item \textbf{校准的基类—新类决策。}SGCA 在共享词表上结合两个分类器，融合权重在留出支持样本上选定。在匹配的 HOP3D~\cite{hop3d} 权重上，它使 ScanNet200~\cite{scannet200} 在一样本和五样本设置下的 HM 分别提高 0.600 和 0.817 个点，在 ScanNet++~\cite{scannetpp} 上分别提高 2.552 和 4.847 个点；全部 20 组“设置—注册”配对均有提升。
\end{enumerate}''')

# ---- related work ----
rep(r'\section{相关工作}',
    r'\sgnormal\section{相关工作}\sgprose')

rep(r'''\noindent\textbf{开放词汇监督。}OpenScene~\cite{openscene}、PLA~\cite{pla} 和 RegionPLC~\cite{regionplc} 将三维特征与语言关联，用于语义识别；Open3DIS~\cite{open3dis} 则使用二维掩码进行实例分割。GFS-VL~\cite{gfsvl} 在训练联合分割器时，用视觉—语言伪标签补充稀疏的人工标注。本文的读出在部署阶段利用的是另一种监督来源，即训练时已使用过的注册标签。''',
    r'''\noindent\textbf{三维分割中的语言线索。}OpenScene~\cite{openscene}、PLA~\cite{pla} 和 RegionPLC~\cite{regionplc} 将三维特征与语言关联，用于语义识别；Open3DIS~\cite{open3dis} 则使用二维掩码进行实例分割。在广义少样本分割中，GFS-VL~\cite{gfsvl} 在训练阶段把稠密的视觉—语言伪标签与稀疏人工标注结合。本文的区别在于适配的阶段：源模型一旦冻结，我们便用同一批注册标注拟合一个分类器。''')

# ---- main table: delete old copy in Experiments, open Experiments with
# qualitative figure + ablation table (v19 layout) ----
rep(r'''\section{实验}
\begin{table*}[t]
\centering
\caption{全场景比较（\%）。加粗标记所列少样本方法中的列最大值（含并列）；全监督结果仅作参照、不参与排名。HOP3D（文献结果）给出原论文报告的成绩~\cite{hop3d}。带底纹的 HM 增益（百分点）在舍入前比较读出与“HOP3D（本文源模型）”在同一批冻结权重上的差异。B／N／A 分别为基类、新类和全部类别的平均 IoU。}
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
GFS-VL~\cite{gfsvl} & 40.92 & 43.12 & 29.47 & 31.82 & 68.48 & 29.18 & 37.45 & \textbf{67.57} & 31.67 & 39.23 & 61.39 & 19.42 & 36.21 & 60.05 & 21.66 & 37.02 \\
HOP3D（文献结果）~\cite{hop3d} & 43.42 & \textbf{45.52} & 29.32 & 34.34 & 68.45 & 31.80 & 39.52 & 67.36 & \textbf{34.38} & \textbf{41.32} & 61.72 & 19.23 & 36.23 & 62.40 & 23.70 & 39.18 \\
\midrule
\multicolumn{17}{l}{\emph{在本文冻结的 HOP3D 复现模型上进行匹配实验}} \\
HOP3D（本文源模型） & 43.15 & 44.58 & 31.10 & 34.34 & 69.58 & 31.27 & 39.34 & 67.04 & 33.39 & 40.47 & 61.83 & 20.78 & 37.20 & 61.72 & 23.79 & 38.96 \\
\rowcolor{readoutrow}\textbf{HOP3D + 本文读出} & \textbf{43.75} & 45.39 & \textbf{33.65} & \textbf{39.19} & \textbf{69.62} & \textbf{31.90} & \textbf{39.84} & 67.08 & 34.31 & 41.21 & \textbf{64.20} & \textbf{22.83} & \textbf{39.38} & \textbf{64.49} & \textbf{28.16} & \textbf{42.69} \\
配对 HM 增益（百分点） & \cellcolor{readoutbest}+0.600 & \cellcolor{readoutbest}+0.817 & \cellcolor{readoutbest}+2.552 & \cellcolor{readoutbest}+4.847 & \multicolumn{12}{l}{\emph{同一批权重、注册与查询前向计算下，读出开启减去关闭的结果。}} \\
\bottomrule
\end{tabular*}
\end{table*}

\subsection{实验设置}''',
    r'''\sgnormal\section{实验}\sgprose

\begin{figure*}[!t]
\centering
\includegraphics[width=\linewidth]{qualitative_comparison.pdf}
\caption{匹配的 HOP3D 与 SGCA 五样本预测结果：（a）白板与窗框、（b）水槽与架子、（c）办公椅与普通椅。目标类 IoU 统计裁剪区内全部有效原始点，包括当前视角下被遮挡的点。}
\label{fig:qualitative}
\end{figure*}

\begin{table*}[!t]
\centering\small
\caption{SGCA 在 HOP3D 上的消融：所选参数对应的加权折外 NLL（$\downarrow$），对五组注册取平均。“类别”／“场景”表示拟合均衡；“温度”／“融合”表示校准与源模型融合。$\checkmark$、$\times$ 与 -- 分别表示启用、禁用与不适用。所有变体使用相同的评价权重与折划分。}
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
类别均衡拟合 & $\checkmark$ & $\times$ & $\checkmark$ & $\checkmark$ & 0.254 & 0.864 & 0.412 & 0.934 \\
不做温度校准 & $\checkmark$ & $\checkmark$ & $\times$ & $\checkmark$ & 0.391 & 0.925 & 0.711 & 1.228 \\
不做源融合 & $\checkmark$ & $\checkmark$ & $\checkmark$ & $\times$ & 0.219 & 1.065 & 0.316 & 0.967 \\
\textbf{SGCA} & $\checkmark$ & $\checkmark$ & $\checkmark$ & $\checkmark$ & 0.254 & 0.862 & 0.410 & 0.932 \\
\bottomrule
\end{tabular*}
\end{table*}

\sgnormal\subsection{实验设置}\sgprose''')

# ---- main table re-inserted before Problem Definition ----
rep(r'\section{问题定义}',
    r'''\begin{table*}[!t]
\centering
\caption{全场景比较（\%）。加粗标记少样本方法中的列最大值（含并列）；全监督结果仅作参照、不参与排名。HOP3D（文献结果）给出已发表的成绩~\cite{hop3d}。HOP3D（Our Impl.）与 SGCA 共享相同的冻结权重。B／N／A 分别为基类、新类和全部类别的平均 IoU。}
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
GFS-VL~\cite{gfsvl} & 40.92 & 43.12 & 29.47 & 31.82 & 68.48 & 29.18 & 37.45 & \textbf{67.57} & 31.67 & 39.23 & 61.39 & 19.42 & 36.21 & 60.05 & 21.66 & 37.02 \\
HOP3D（文献结果）~\cite{hop3d} & 43.42 & \textbf{45.52} & 29.32 & 34.34 & 68.45 & 31.80 & 39.52 & 67.36 & \textbf{34.38} & \textbf{41.32} & 61.72 & 19.23 & 36.23 & 62.40 & 23.70 & 39.18 \\

% \multicolumn{17}{l}{\emph{Matched experiment on our frozen HOP3D reproduction}} \\
HOP3D（Our Impl.）~\cite{hop3d} & 43.15 & 44.58 & 31.10 & 34.34 & 69.58 & 31.27 & 39.34 & 67.04 & 33.39 & 40.47 & 61.83 & 20.78 & 37.20 & 61.72 & 23.79 & 38.96 \\
\midrule
\textbf{SGCA} & \textbf{43.75} & 45.39 & \textbf{33.65} & \textbf{39.19} & \textbf{69.62} & \textbf{31.90} & \textbf{39.84} & 67.08 & 34.31 & 41.21 & \textbf{64.20} & \textbf{22.83} & \textbf{39.38} & \textbf{64.49} & \textbf{28.16} & \textbf{42.69} \\

\bottomrule
\end{tabular*}
\end{table*}

\sgnormal\section{问题定义}\sgprose''')

# ---- problem definition wording ----
rep(r'预测标签 $\hat y_j=\arg\max_{c\in\mathcal Y}p_{j,c}^{\rm out}$ 取概率最大的类别。查询标签仅用于评价。',
    r'我们以 $\hat y_j=\arg\max_{c\in\mathcal Y}p_{j,c}^{\rm out}$ 作出预测；查询标签仅用于评价。')

rep(r'联合线性读出矩阵 $\mathbf W\in\R^{d\times C}$ 求解如下岭回归问题',
    r'适配分类器通过求解下式学习 $\mathbf W\in\R^{d\times C}$')

# ---- method overview ----
rep(r'''\section{方法}
\subsection{概述}
图~\ref{fig:overview} 中的支持建立阶段产出三个供所有查询场景共享的参数：重新拟合的读出矩阵 $\mathbf W$、分数温度 $T$ 和读出概率权重 $\alpha$。类别—场景权重均衡拟合；留出的支持样本确定其正则化与校准。推理时，两个预测头对同一特征打分，然后进行概率融合。''',
    r'''\sgnormal\section{方法}\sgprose
支持引导分类器自适应（SGCA）为每组支持注册拟合一个决策规则，并将其应用于每个查询场景（图~\ref{fig:overview}）。在建立阶段，我们在冻结的支持特征上学习岭回归分类器；每个类别获得相同的权重，并在其各个房间之间共享，使采样稠密的房间不会主导拟合（第~\ref{sec:sglearn}~节）。我们预测未参与各候选拟合的带标注支持样本，并用这些预测校准该拟合类别分数的尺度（第~\ref{sec:sgcal}~节）。

同一批留出预测随后决定岭惩罚强度，以及校准后的分类器与原预测头并列时应得的权重。我们在全部支持上重新拟合选定的分类器。推理时，两个分类器对同一查询特征打分，我们在选定权重下混合其概率（第~\ref{sec:sgfusion}~节）。一一映射把这些概率传递给原始点；当多个点共享同一编码器输出时，邻近且表面相容的表面会细化其预测（第~\ref{sec:sgpred}~节）。''')

# ---- registration gains figure moves into Method (after ridge paragraph) ----
rep(r'其中 $\mathbf I_d$ 为 $d$ 维单位矩阵，$\operatorname{tr}$ 对对角元素求和。将 $\mathbf G$ 的对角均值乘以相对强度 $\gamma>0$，即得绝对岭惩罚 $\rho_\gamma$。我们在 $d=256$ 的原始特征上以双精度求解，不做中心化、归一化，也不设截距：共 $dC$ 个系数，57 类时为 14,592 个，30 类时为 7,680 个。',
    r'''其中 $\mathbf I_d$ 为 $d$ 维单位矩阵，$\operatorname{tr}$ 对对角元素求和。将 $\mathbf G$ 的对角均值乘以相对强度 $\gamma>0$，即得绝对岭惩罚 $\rho_\gamma$。我们在 $d=256$ 的原始特征上以双精度求解，不做中心化、归一化，也不设截距：共 $dC$ 个系数，57 类时为 14,592 个，30 类时为 7,680 个。

\begin{figure*}[!t]
\centering
\includegraphics[width=\linewidth]{registration_gains.pdf}
\caption{SGCA 在 HOP3D（左）与双教师学生模型~\cite{du2026}（右）上的增益。每个点对应一组注册、对两个推理种子取平均；线段覆盖五组注册，右侧列出均值。}
\label{fig:gains}
\end{figure*}''')

# ---- sglearn subsection ----
rep(r'\subsection{类别—场景均衡岭回归}',
    r'\sgnormal\subsection{类别—场景均衡的岭回归分类器学习}\label{sec:sglearn}\sgprose')

rep(r'$N_s\times N_s$ 矩阵 $\mathbf D=\operatorname{diag}(w_1,\ldots,w_{N_s})$ 的对角线上为各点权重，其余为零。',
    r'$N_s\times N_s$ 对角矩阵 $\mathbf D=\operatorname{diag}(w_1,\ldots,w_{N_s})$ 存放各点权重。')

# ---- sgcal subsection ----
rep(r'\subsection{折外校准与全支持重拟合}',
    r'\sgnormal\subsection{折外分类器校准}\label{sec:sgcal}\sgprose')

rep(r'五样本设置下，每一折从新的读出拟合中留出一个物理场景（含其全部扫描、分块和类别）。',
    r'五样本设置下，每一折从岭回归拟合中留出一个物理场景（含其全部扫描、分块和类别）。')

rep(r'共 $F$ 折，$f(i)\in\{1,\ldots,F\}$ 为包含点 $i$ 的折，上标 $(-f(i))$ 表示不含该折的拟合。',
    r'共 $F$ 折，$f(i)\in\{1,\ldots,F\}$ 表示包含点 $i$ 的折；$(-f(i))$ 表示拟合时排除该折。')

# ---- calibration end + fusion subsection + query intro ----
rep(r'''以 $y_i$ 为下标的方括号取出观测标签对应的概率；$\log$ 为自然对数。校准使用完整支持库的权重。逆温度 $1/T\in[10^{-4},10^4]$ 的端点导数可判断最优解是否位于边界；若不在边界，则进行 80 次二分。对候选集 $\mathcal A=\{0,0.05,0.1,0.2,0.4\}$ 中的读出权重 $\alpha$，点 $i$ 的混合类别分布为
\begin{equation}
 \mathbf p_i^{\gamma,\alpha}=(1-\alpha)\mathbf p_i^0+\alpha S_{T_\gamma}(\mathbf z_i^\gamma).\label{eq:supportfusion}
\end{equation}
我们以加权负对数似然 $-\sum_iw_i\log p_{i,y_i}^{\gamma,\alpha}$ 最小化来选出 $(\gamma^*,\alpha^*)$，其中 $p_{i,y_i}^{\gamma,\alpha}$ 是 $\mathbf p_i^{\gamma,\alpha}$ 在候选组合 $(\gamma,\alpha)$ 下对应观测类别 $y_i$ 的分量。共享的源端点 $\alpha=0$ 使不同候选共 13 个。损失与最小值之差在 $10^{-12}$ 以内时优先较小的 $\alpha$，其次较大的 $\gamma$；除非选定的混合比源预测改善超过该容差，否则保留源预测。星号标记选定值。当 $\alpha^*>0$ 时，我们在全部支持上重新计算权重与岭回归统计量，并重新拟合 $\mathbf W_{\gamma^*}$。该矩阵及其校准温度 $T_{\gamma^*}$ 与 $\alpha^*$ 即图~\ref{fig:overview} 中复用的参数。

\subsection{查询概率融合}
设 $\mathcal C$ 为编码器处理的查询单元集合，$m$ 为其中一个单元的索引。上标 $\mathrm q$ 标记同一次前向计算给出的查询特征 $\mathbf x_m^{\rm q}$ 与冻结预测头概率 $\mathbf p_m^{0,\rm q}$。融合概率行向量 $\mathbf p_m^{\rm unit}$ 以权重 $1-\alpha^*$ 取源预测、$\alpha^*$ 取读出：''',
    r'''以 $y_i$ 为下标的方括号取出观测标签对应的概率；$\log$ 为自然对数。校准使用完整支持库的权重。逆温度 $1/T\in[10^{-4},10^4]$ 的端点导数可判断最优解是否位于边界；若不在边界，则进行 80 次二分。至此，校准后的概率便可在同一批支持样本上与源预测进行比较。

\sgnormal\subsection{源—适配概率融合}\label{sec:sgfusion}\sgprose
每个支持点在相同的类别顺序下有两行概率：源行来自冻结预测头，另一行来自校准后的岭回归分类器。我们为适配行赋以候选集 $\mathcal A=\{0,0.05,0.1,0.2,0.4\}$ 中的权重 $\alpha$。支持点 $i$ 的混合类别分布为
\begin{equation}
 \mathbf p_i^{\gamma,\alpha}=(1-\alpha)\mathbf p_i^0+\alpha S_{T_\gamma}(\mathbf z_i^\gamma).\label{eq:supportfusion}
\end{equation}
我们以加权负对数似然 $-\sum_iw_i\log p_{i,y_i}^{\gamma,\alpha}$ 最小化来选出 $(\gamma^*,\alpha^*)$，其中 $p_{i,y_i}^{\gamma,\alpha}$ 为候选混合分布在观测类别 $y_i$ 上的概率。共享的源端点 $\alpha=0$ 使不同候选共 13 个。损失与最小值之差在 $10^{-12}$ 以内时优先较小的 $\alpha$，其次较大的 $\gamma$；除非选定的混合比源预测改善超过该容差，否则保留源预测。星号标记选定值。当 $\alpha^*>0$ 时，我们在全部支持上重新计算权重与岭回归统计量，并重新拟合 $\mathbf W_{\gamma^*}$。最终的矩阵、留出温度 $T_{\gamma^*}$ 与 $\alpha^*$ 在所有查询之间保持不变。

设 $\mathcal C$ 为编码器处理的查询单元集合，$m$ 为其中一个单元的索引。上标 $\mathrm q$ 标记同一次前向计算给出的查询特征 $\mathbf x_m^{\rm q}$ 与冻结预测头概率 $\mathbf p_m^{0,\rm q}$。融合概率行向量 $\mathbf p_m^{\rm unit}$ 以权重 $1-\alpha^*$ 取源预测、$\alpha^*$ 取适配分类器：''')

# ---- query fusion ending ----
rep(r'若选中的是源端点，则直接取 $\mathbf p_m^{\rm unit}=\mathbf p_m^{0,\rm q}$，无需针对查询数据的任何拟合。',
    r'当 $\alpha^*=0$ 时，SGCA 直接返回源概率 $\mathbf p_m^{\rm unit}=\mathbf p_m^{0,\rm q}$，无需计算岭回归分类器。权重非零时，两个分类器共享相同的冻结特征。拟合与混合权重都不会随查询场景而改变。')

# ---- sgpred subsection ----
rep(r'\subsection{按协议进行邻域重建}',
    r'\sgnormal\subsection{查询点语义预测}\label{sec:sgpred}\sgprose')

rep(r'''\beta=0.75.\label{eq:reconstruction}
\end{equation}''',
    r'''\beta=0.75.\label{eq:reconstruction}
\end{equation}
$\mathbf p_j^{\rm out}$ 中最大的分量给出原始点的标签 $\hat y_j$，无论其概率是复制的还是经邻域细化的。''')

# ---- experiments: setup wording ----
rep(r'''\textbf{比较对象。}表~\ref{tab:main} 包含原型扩展（PIFS~\cite{pifs}）、标签传播（AttMPTI~\cite{attmpti}）、支持—查询相关性（COSeg~\cite{coseg}）、几何词（GW~\cite{gw}）、视觉—语言监督（GFS-VL~\cite{gfsvl}）和分层原型（HOP3D~\cite{hop3d}）。已发表的 HOP3D 分数提供背景参照；增益则在本文冻结的复现模型~\cite{du2026} 上，用相同的支持样本与查询前向计算比较读出开启与关闭。''',
    r'''\textbf{比较方法。}我们比较原型扩展（PIFS~\cite{pifs}）、标签传播（AttMPTI~\cite{attmpti}）、支持—查询相关性（COSeg~\cite{coseg}）、几何词（GW~\cite{gw}）、视觉—语言伪标签（GFS-VL~\cite{gfsvl}）和分层原型（HOP3D~\cite{hop3d}）。已发表的 HOP3D 分数提供背景参照；适配增益在本文冻结的复现模型~\cite{du2026} 上测得。''')

rep(r'拟合与校准使用双精度；推理在单张 A800 上禁用混合精度与 TF32（PyTorch 2.1.0，CUDA 11.8）。',
    r'''拟合与校准使用双精度；推理在单张 A800 上禁用混合精度与 TF32（PyTorch 2.1.0，CUDA 11.8）。
表~\ref{tab:main} 在相同的权重、支持样本与查询前向计算上比较 HOP3D（Our Impl.）与支持引导分类器自适应（SGCA）：前者使用原分类器，后者启用适配。''')

# ---- main results ----
rep(r'''\subsection{主要结果}
HOP3D 在全部 20 组“设置—注册”配对中都得到改善（图~\ref{fig:gains} 左侧）。一样本／五样本的 HM 增益在 ScanNet200 上为 0.600／0.817，在 ScanNet++ 上为 2.552／4.847（表~\ref{tab:main}）。在 ScanNet++ 五样本设置下，新类 IoU（23.79 升至 28.16）与基类 IoU（61.72 升至 64.49）同时提高，使 HM 从 34.339 升至 39.186。在 ScanNet200 五样本设置下，新类 IoU 从 33.39 升至 34.31，基类 IoU 保持在 67 附近（67.04 至 67.08）。''',
    r'''\sgnormal\subsection{主要结果}\sgprose
SGCA 使冻结的 HOP3D 复现模型在全部 20 组“设置—注册”配对中都得到改善（图~\ref{fig:gains} 左侧）。一样本与五样本下的配对 HM 增益在 ScanNet200 上分别为 0.600 和 0.817 个点，在 ScanNet++ 上分别为 2.552 和 4.847 个点（表~\ref{tab:main}）。在 ScanNet++ 五样本设置下，新类 IoU 从 23.79 升至 28.16，基类 IoU 从 61.72 升至 64.49，使 HM 从 34.339 升至 39.186。在 ScanNet200 五样本设置下，新类 IoU 从 33.39 升至 34.31，基类 IoU 保持在 67 附近（67.04 至 67.08）。''')

# ---- further experiments: drop old gains figure, reword transfer ----
rep(r'''\subsection{进一步实验}
\begin{figure*}[t]
\centering
\includegraphics[width=\linewidth]{registration_gains.pdf}
\caption{各支持注册上的 HM 增益：左侧为 HOP3D（主要结果），右侧为双教师学生模型（迁移验证）。每个点对两个推理种子取平均；线段覆盖五组注册，右侧列出相应均值。}
\label{fig:gains}
\end{figure*}
\textbf{向第二种训练来源迁移。}我们的第二个冻结 PTv3 源模型是先前双教师研究~\cite{du2026} 中的学生模型。其教师模型使用支持场景的完整标注进行校准，并使用训练标注完成 ScanNet200 的噪声审计。本文读出使该学生模型自身的预测在 20 组配对中的 19 组得到改善（图~\ref{fig:gains} 右侧）。在 ScanNet++ 五样本设置下，增益为 $4.794\pm0.438$ 个 HM 点，而 HOP3D 的对应值为 $4.847\pm0.670$ 个点（均为各组注册上的均值 $\pm$ 样本标准差）。''',
    r'''\sgnormal\subsection{进一步实验}\sgprose

\textbf{向第二种训练来源迁移。}我们的第二个冻结 PTv3 源模型是先前双教师研究~\cite{du2026} 中的学生模型。其教师模型使用支持场景的完整标注进行校准，并使用训练标注完成 ScanNet200 的噪声审计。SGCA 使该学生模型自身的预测在 20 组配对中的 19 组得到改善（图~\ref{fig:gains} 右侧）。在 ScanNet++ 五样本设置下，增益为 $4.794\pm0.438$ 个 HM 点，而 HOP3D 的对应值为 $4.847\pm0.670$ 个点（均为各组注册上的均值 $\pm$ 样本标准差）。''')

# ---- qualitative figure: old copy removed (new copy lives at Experiments top) ----
rep(r'''\begin{figure*}[t]
\centering
\includegraphics[width=\linewidth]{qualitative_comparison.pdf}
\caption{匹配的 HOP3D 五样本局部裁剪：（a）白板与窗框、（b）水槽与架子、（c）办公椅与普通椅。目标类 IoU 统计裁剪区内全部有效原始点，包括当前视角下被遮挡的点。}
\label{fig:qualitative}
\end{figure*}
''', '')

# ---- point-level label changes ----
rep(r'\textbf{逐点的标签变化。}在固定的裁剪与相机视角下（HOP3D 五样本、第~1 组注册、种子 20261106），图~\ref{fig:qualitative} 显示目标类 IoU 的变化：白板（ScanNet++ \texttt{21d970d8de}）从 44.70 升至 88.51，水槽（ScanNet++ \texttt{3864514494}）从 6.29 升至 62.71，办公椅（ScanNet200 \texttt{scene0575\_02}）从 4.38 升至 84.86。水槽上许多点的标签由架子改为水槽，使共享地图在有人提到水槽时能够识别该设施。',
    r'\textbf{逐点的标签变化。}图~\ref{fig:qualitative} 保持裁剪、相机视角与推理过程不变（五样本 HOP3D、第~1 组注册、种子 20261106）。目标类 IoU 的变化为：白板（ScanNet++ \texttt{21d970d8de}）从 44.70 升至 88.51，水槽（ScanNet++ \texttt{3864514494}）从 6.29 升至 62.71，办公椅（ScanNet200 \texttt{scene0575\_02}）从 4.38 升至 84.86。原先被标为架子的点，如今勾勒出水槽的轮廓。')

# ---- ablation: header + new NLL paragraph ----
rep(r'''\subsection{消融实验}
\textbf{支持加权、校准与融合。}表~\ref{tab:ablation} 使用 HOP3D 的选参准则：支持样本的加权折外负对数似然（NLL）。各变体在相同的折划分与评价权重上重新选择其允许的参数。ScanNet200／ScanNet++ 上的五样本 NLL：均匀拟合为 0.908／1.011，类别均衡为 0.864／0.934，类别—场景均衡为 0.862／0.932。去掉温度校准则为 0.925／1.228。仅用读出（$\alpha=1$）时一样本 NLL 最低；五样本下融合把 1.065／0.967 降至 0.862／0.932。在 ScanNet++ 一样本设置下，完整读出使源 NLL 降低 42.4\%。''',
    r'''\sgnormal\subsection{消融实验}\sgprose
\textbf{支持加权、校准与融合。}表~\ref{tab:ablation} 使用 HOP3D 的选参准则：支持样本的加权折外负对数似然（NLL）。各变体在相同的折划分与评价权重上重新选择其允许的参数。ScanNet200／ScanNet++ 上的五样本 NLL：均匀拟合为 0.908／1.011，类别均衡为 0.864／0.934，类别—场景均衡为 0.862／0.932。去掉温度校准则为 0.925／1.228。仅用适配分类器（$\alpha=1$）时一样本 NLL 最低；五样本下融合把 1.065／0.967 降至 0.862／0.932。在 ScanNet++ 一样本设置下，SGCA 使源 NLL 降低 42.4\%。

NLL 衡量的是真实支持标签概率的提升，即使胜出类别不变也会体现。查询 IoU 只在预测标签变化时才会改变，因此表~\ref{tab:main} 检验的是对标签而非置信度的影响。在 ScanNet++ 一样本设置下，支持 NLL 的下降伴随查询场景上 2.552 个 HM 点的增益。''')

# ---- ablation table: old copy removed (new copy lives at Experiments top) ----
rep(r'''\begin{table*}[t]
\centering\small
\caption{本文 HOP3D 复现模型的组件消融：所选参数对应的加权折外 NLL（$\downarrow$），对五组注册取平均。“类别”／“场景”表示拟合均衡；“温度”／“融合”表示校准与源模型融合。$\checkmark$、$\times$ 与 -- 分别表示启用、禁用与不适用。所有变体共享评价权重与折划分。}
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
类别均衡拟合 & $\checkmark$ & $\times$ & $\checkmark$ & $\checkmark$ & 0.254 & 0.864 & 0.412 & 0.934 \\
不做温度校准 & $\checkmark$ & $\checkmark$ & $\times$ & $\checkmark$ & 0.391 & 0.925 & 0.711 & 1.228 \\
不做源融合 & $\checkmark$ & $\checkmark$ & $\checkmark$ & $\times$ & 0.219 & 1.065 & 0.316 & 0.967 \\
\rowcolor{readoutrow}\textbf{完整读出} & $\checkmark$ & $\checkmark$ & $\checkmark$ & $\checkmark$ & 0.254 & 0.862 & 0.410 & 0.932 \\
\bottomrule
\end{tabular*}
\end{table*}
''', '')

# ---- capacity table wording + [t]->[!t] ----
rep(r'''\textbf{特征表示与读出容量。}在 ScanNet200 五样本设置下（表~\ref{tab:capacity}），双教师读出在原始特征上取得 46.705 HM，逐点 L2 归一化后为 46.492，归一化前做支持加权中心化为 46.778（在两组注册中优于原始特征）。在另一组配对测试中，512 维随机投影得到 46.703 HM，加 ReLU 后为 46.680。原始特征以一半的系数（14,592 对 29,184）达到同等水平。''',
    r'''\textbf{特征表示与分类器容量。}在 ScanNet200 五样本设置下（表~\ref{tab:capacity}），双教师学生模型上的 SGCA 在原始特征上取得 46.705 HM，L2 归一化后为 46.492，归一化前做支持加权中心化为 46.778（在两组注册中高于原始特征）。在另一组配对测试中，512 维随机投影得到 46.703 HM，加 ReLU 后为 46.680。原始特征以一半的系数（14,592 对 29,184）达到同等区间。''')

rep(r'''\begin{table}[t]
\centering\small
\caption{ScanNet200 五样本设置下的读出设计：使用双教师源模型、五组注册和两个推理种子。每个分组单独进行配对比较，并各自选择读出参数。}''',
    r'''\begin{table}[!t]
\centering\small
\caption{ScanNet200 五样本设置下的分类器设计：使用双教师源模型、五组注册和两个推理种子。每个分组单独进行配对比较，并各自选择适配参数。}''')

rep(r'\multicolumn{3}{l}{\emph{读出扩展}} \\',
    r'\multicolumn{3}{l}{\emph{分类器扩展}} \\')

rep(r'''\begin{table}[t]
\centering\small
\caption{在冻结的双教师学生模型上比较重建权重''',
    r'''\begin{table}[!t]
\centering\small
\caption{在冻结的双教师学生模型上比较重建权重''')

# ---- conclusion ----
rep(r'''\section{结论}
用于训练三维分割模型的标注，也能在训练结束后改善模型的决策。拟合时各类别权重相等，每个类别的权重再由该类的各个支持房间平分；读出对共享地图的影响程度由留出支持样本上的预测决定。每组注册只需拟合一次，读出使 HOP3D 在全部 20 组匹配比较中得到改善。在 ScanNet++ 五样本设置下，它带来 4.847 个 HM 点的提升，同时改善基类与新类 IoU。因此，既有标注无需改动编码器，即可细化共享的室内地图。''',
    r'''\sgnormal\section{结论}\sgprose
支持引导分类器自适应（SGCA）复用训练标注，在冻结的三维特征空间中细化决策。类别与场景权重均衡拟合；留出支持样本上的预测决定适配分类器对共享地图的影响强度。每组注册只需拟合一次，SGCA 使 HOP3D 在全部 20 组匹配比较中得到改善。在 ScanNet++ 五样本设置下，SGCA 带来 4.847 个 HM 点的提升，同时以相同的编码器与标注预算改善基类与新类 IoU。''')

# ---- acknowledgment ----
rep(r'''\section*{致谢}
广东省基础与应用基础研究基金（No.~2026A1515010388）与中国博士后科学基金会博士后资助计划（No.~GZC20251043）为本研究提供了部分资助。''',
    r'''\sgnormal\section*{致谢}\sgprose
本研究得到广东省基础与应用基础研究基金（No.~2026A1515010388）与中国博士后科学基金会博士后资助计划（No.~GZC20251043）的部分资助。

\parfillskip=0pt plus 1fil\relax''')

# ---------------- apply with uniqueness assertions ----------------
for i, (old, new) in enumerate(R):
    n = zh.count(old)
    assert n == 1, f'replacement #{i} matches {n} times: {old[:70]!r}'
    zh = zh.replace(old, new)

# ---------------- structural validation ----------------
ENVS = ['document', 'abstract', 'IEEEkeywords', 'figure*', 'figure', 'table*',
        'table', 'tabular*', 'equation', 'enumerate', 'thebibliography']
for e in ENVS:
    b, t = zh.count(f'\\begin{{{e}}}'), zh.count(f'\\end{{{e}}}')
    assert b == t, f'env {e} unbalanced: {b} vs {t}'
    be, te = en.count(f'\\begin{{{e}}}'), en.count(f'\\end{{{e}}}')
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
missing = [r for r in refs_of(zh) if r not in zh_lab]
assert not missing, f'dangling refs: {missing}'
zh_cit, en_cit = set(cites_of(zh)), set(cites_of(en))
assert zh_cit == en_cit, zh_cit ^ en_cit
zh_bib, en_bib = bibs_of(zh), bibs_of(en)
assert zh_bib == en_bib and len(zh_bib) == 20, len(zh_bib)

zh_gr = re.findall(r'\\includegraphics\[[^\]]*\]\{([^}]+)\}', zh)
en_gr = re.findall(r'\\includegraphics\[[^\]]*\]\{([^}]+)\}', en)
assert zh_gr == en_gr == ['fig1.pdf', 'registration_gains.pdf',
                          'qualitative_comparison.pdf'], zh_gr

# equation bodies byte-identical after whitespace normalization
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

# macro parity with english
for mac in ('\\sgprose', '\\sgnormal'):
    assert zh.count(mac) == en.count(mac), (mac, zh.count(mac), en.count(mac))

# retired vocabulary must be gone
for gone in ('读出', 'readoutrow', 'readoutbest', '\\rowcolor', '本文源模型'):
    assert gone not in zh, f'retired token still present: {gone}'

# table/figure placement canaries
assert zh.count('\\begin{table*}[t]') == 0 and zh.count('\\begin{table}[t]') == 0
assert zh.count('\\begin{figure*}[t]') == 1  # only fig1 keeps [t]
assert zh.count('\\begin{figure*}[!t]') == 2  # gains + qualitative

DEST.write_text(zh, encoding='utf-8', newline='\n')
digest = hashlib.sha256(zh.encode('utf-8')).hexdigest()
print(f'OK: {len(R)} replacements applied')
print(f'wrote {DEST} ({len(zh.encode("utf-8"))} bytes)')
print(f'sha256: {digest}')
