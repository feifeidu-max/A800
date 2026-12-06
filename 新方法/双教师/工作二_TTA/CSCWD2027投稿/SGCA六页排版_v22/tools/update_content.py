"""Apply the requested content edits to the author's v137, before layout changes."""
from pathlib import Path
import re

root=Path(__file__).resolve().parents[1]
base=(root/'inbound/v137/main_tex/main.tex').read_text(encoding='utf-8')
lines=base.splitlines()
def setline(i, anchor, new):
    assert lines[i-1].startswith(anchor), (i,anchor)
    lines[i-1]=new

def subst(i, old, new):
    assert lines[i-1].count(old)==1, (i,old)
    lines[i-1]=lines[i-1].replace(old,new)

setline(14,r'\title',r'\title{Support-Guided Classifier Adaptation for Generalized Few-Shot 3D Point Cloud Segmentation}')
setline(21,'A shared indoor map',r"A shared indoor map must label unfamiliar objects from a few annotated scans while retaining familiar categories. In generalized few-shot 3D point cloud segmentation, many labeled points from one room provide little evidence about variation across rooms. We introduce Support-Guided Classifier Adaptation (SGCA), which reuses the training annotations after the segmenter is frozen. A ridge classifier gives every class equal weight and divides that weight equally among its support scenes. Predictions on held-out supports determine the ridge penalty, calibrate the classifier's scores, and set its influence alongside the original classifier. On our reproduction of HOP3D, a model based on hierarchical orthogonal prototypes, SGCA improves HM in all five support registrations for each of four benchmark settings. On ScanNet++ five-shot, matched HM rises from 34.339 to 39.186 (+4.847 points); base and novel IoU increase by 2.767 and 4.366 points, respectively, with the same annotations and frozen model weights.")
setline(30,r'\caption',r'\caption{Support-Guided Classifier Adaptation (SGCA). Support labels determine the ridge classifier, its score temperature $T$, and its fusion weight $\alpha$. Every query scene reuses the fitted matrix $\mathbf W$, $T$, and $\alpha$ to combine the two classifiers and label the original points.}')
setline(43,'Three design',r'We introduce Support-Guided Classifier Adaptation (SGCA; Fig.~\ref{fig:overview}). First, we balance the ridge fit across classes and physical scenes. Second, we choose its regularization using supports held out from the fit. Third, scores on those same supports determine the temperature of the adapted classifier and its weight alongside the frozen head. After refitting on all supports, SGCA applies the same decision rule to every query scene; a neighborhood step refines point probabilities replicated by downsampling.')
setline(47,r'\item',r'\item \textbf{Class--scene balance.} Each class receives an equal share of the ridge fit, divided equally among the rooms that contain it. Within a given class, a densely sampled room therefore has no more influence than a sparsely sampled one.')
subst(48,'the readout fit','the ridge fit')
setline(49,r'\item',r'\item \textbf{Calibrated base--novel decisions.} SGCA combines the two classifiers over their shared vocabulary using a weight selected on held-out supports. On matched HOP3D~\cite{hop3d} checkpoints, it raises HM by 0.600 and 0.817 points on ScanNet200~\cite{scannet200} at one and five shots, and by 2.552 and 4.847 on ScanNet++~\cite{scannetpp}; all 20 setting--registration pairs improve.')
setline(56,r'\noindent',r'\noindent\textbf{Language cues in 3D segmentation.} OpenScene~\cite{openscene}, PLA~\cite{pla}, and RegionPLC~\cite{regionplc} connect 3D features to language for semantic recognition; Open3DIS~\cite{open3dis} uses 2D masks for instance segmentation. In generalized few-shot segmentation, GFS-VL~\cite{gfsvl} combines dense vision--language pseudo-labels with sparse manual annotations during training. The distinction here is the stage of adaptation: once the source model is frozen, we fit a classifier with the same registered annotations.')
subst(65,'joint linear readout matrix','adapted linear classifier with coefficient matrix')
setline(72,r'\subsection',r'''Support-Guided Classifier Adaptation (SGCA) maps a frozen 3D feature vector to one decision over base and novel classes. Figure~\ref{fig:overview} separates what happens once per support registration from what happens for every query scene. During setup, we first learn a ridge classifier on labeled support features. Its weights give each class an equal share of the fit and prevent a densely sampled room from dominating that share (Sec.~\ref{sec:sglearn}). We then predict supports held out from each candidate fit. These predictions reveal how the classifier scores labels outside its fitting set and provide a common scale for calibration (Sec.~\ref{sec:sgcal}).

A calibrated classifier need not replace the original one. We use the held-out predictions to select the ridge penalty and the mixing weight, then refit the selected classifier on the full support bank. At inference, the two classifiers score the same query features, and their probabilities are mixed with this fixed weight (Sec.~\ref{sec:sgfusion}). Finally, we transfer the probabilities to the original query points. A one-to-one map passes them through; when several points share an encoder output, compatible nearby surfaces guide the pointwise prediction (Sec.~\ref{sec:sgpred}).''')
setline(73,'Support setup','')
setline(75,r'\subsection',r'\subsection{Class--Scene-Balanced Ridge Classifier Learning}\label{sec:sglearn}')
setline(86,r'\subsection',r'\subsection{Out-of-Fold Classifier Calibration}\label{sec:sgcal}')
subst(87,'out of the new readout fit','out of the ridge fit')
setline(95,'Brackets indexed',r'''Brackets indexed by $y_i$ select the probability of the observed label; $\log$ is the natural logarithm. Calibration uses the full bank's weights. Endpoint derivatives in inverse temperature $1/T\in[10^{-4},10^4]$ identify a boundary optimum; otherwise we bisect 80 times. Each penalty therefore yields calibrated probabilities on the same held-out points before the adapted and source classifiers are compared.

\subsection{Source--Adapted Probability Fusion}\label{sec:sgfusion}
The source and adapted classifiers predict the same $C$ classes, so we mix their probabilities rather than adding scores on different scales. For an adapted-classifier weight $\alpha$ in the candidate set $\mathcal A=\{0,0.05,0.1,0.2,0.4\}$, the mixed distribution on support point $i$ is''')
setline(101,r'\subsection','')
subst(99,'This matrix, its calibrated temperature $T_{\u03b3^*}$', 'This matrix, its calibrated temperature $T_{\u03b3^*}$') if False else None
subst(99,r'This matrix, its calibrated temperature $T_{\gamma^*}$, and $\alpha^*$ are the parameters reused in Fig.~\ref{fig:overview}.',r'The refitted matrix, the temperature $T_{\gamma^*}$ obtained from held-out scores, and $\alpha^*$ stay fixed across query scenes.')
subst(102,'to the readout:', 'to the adapted classifier:')
setline(106,'At the source',r'At the source endpoint ($\alpha^*=0$), we use $\mathbf p_m^{\rm unit}=\mathbf p_m^{0,\rm q}$ directly. Otherwise both classifiers use the same encoder output; fusion requires neither a second encoder pass nor a fit to the query scene.')
setline(108,r'\subsection',r'\subsection{Query-Point Semantic Prediction}\label{sec:sgpred}')
setline(123,'',r'''The final label $\hat y_j$ is the class with the largest entry in $\mathbf p_j^{\rm out}$. Thus fusion decides between classes at the encoder resolution, while the inverse map determines where each decision applies in the original scan. Under a one-to-one map, every label follows directly from the fused classifier probabilities.
''')
setline(127,r'\caption',r'\caption{Full-scene comparison (\%). Bold marks column maxima among the few-shot methods, including ties; the fully supervised reference is not ranked. HOP3D (reported) gives the published results~\cite{hop3d}. HOP3D (Our Impl.) and SGCA share the same frozen checkpoints. B/N/A denote base, novel, and all-class mean IoU.}')
for i in [152,207]: subst(i,r'\rowcolor{readoutrow}\textbf{XXXX (Ours)}',r'\textbf{SGCA}')
setline(153,'% Paired HM gain','')
setline(8,r'\definecolor{readoutrow}','');setline(9,r'\definecolor{readoutbest}','')
setline(161,r'\textbf{Compared Methods.}',r'\textbf{Compared Methods.} We compare prototype extension (PIFS~\cite{pifs}), label propagation (AttMPTI~\cite{attmpti}), support--query correlations (COSeg~\cite{coseg}), geometric words (GW~\cite{gw}), vision--language pseudo-labeling (GFS-VL~\cite{gfsvl}), and hierarchical prototypes (HOP3D~\cite{hop3d}). The published HOP3D row provides a literature reference; we measure adaptation gains on our own frozen HOP3D implementation~\cite{du2026}.')
setline(164,'XXXX',r'In Table~\ref{tab:main}, HOP3D (Our Impl.) uses the original classifier, and Support-Guided Classifier Adaptation (SGCA) uses the same checkpoints, supports, and query forward passes with adaptation enabled.')
setline(165,'XXXX','')
setline(170,'HOP3D improves',r'SGCA improves the frozen HOP3D implementation in all 20 setting--registration pairs (Fig.~\ref{fig:gains}, left). The paired HM gains at one and five shots are 0.600 and 0.817 points on ScanNet200, and 2.552 and 4.847 points on ScanNet++ (Table~\ref{tab:main}). On ScanNet++ five-shot, novel IoU rises from 23.79 to 28.16 and base IoU from 61.72 to 64.49, taking HM from 34.339 to 39.186. On ScanNet200 five-shot, novel IoU rises from 33.39 to 34.31 while base IoU stays near 67 (67.04 to 67.08).')
setline(176,r'\caption',r'\caption{Paired HM gains from SGCA on HOP3D (left) and the dual-teacher student~\cite{du2026} (right). Each dot is one registration averaged over two inference seeds; segments span the five registrations, and the right-hand values give their means.}')
subst(179,'Our readout improves', 'SGCA improves')
setline(184,r'\caption',r'\caption{Matched five-shot predictions from the frozen HOP3D source and SGCA: (a) whiteboard versus window frame, (b) sink versus shelf, and (c) office chair versus chair. Target IoU counts all valid original crop points, including those hidden in this view.}')
subst(190,'Readout alone','The adapted classifier alone');subst(190,'the full readout','SGCA')
subst(193,'Component ablation on our HOP3D reproduction','SGCA component ablation on our HOP3D reproduction')
subst(212,'readout capacity','classifier capacity');subst(212,'the dual-teacher readout attains','SGCA on the dual-teacher student attains')
subst(215,'Readout design','Classifier design');subst(215,'readout parameters','adaptation parameters')
subst(226,'Readout expansion','Classifier expansion')
setline(250,'The annotations',r'Support-Guided Classifier Adaptation (SGCA) gives the annotations that trained a 3D segmenter a second use: they determine how its frozen features are classified. Each class and each room within a class contribute balanced evidence, while held-out support predictions determine how strongly the adapted classifier influences the shared map. With one fit per registration, SGCA improves HOP3D in all 20 matched comparisons. On ScanNet++ five-shot it adds 4.847 HM points while improving both base and novel IoU, with no change to the encoder or annotation budget.')
text='\n'.join(lines)+'\n'
text=re.sub(r'\n{3,}','\n\n',text)
pat=r'\\begin\{equation\}.*?\\end\{equation\}'
assert len(re.findall(pat,text,re.S))==10 and re.findall(pat,base,re.S)==re.findall(pat,text,re.S)
for key in ('tab:main','tab:capacity','tab:ablation','tab:reconstruction'):
    def cells(t):
        t=t[t.index('\\label{'+key+'}'):].split(r'\bottomrule',1)[0].split(r'\toprule',1)[1]
        t='\n'.join(l for l in t.splitlines() if not l.lstrip().startswith('%'))
        return re.findall(r'(?<!\w)[+-]?\d+\.\d+',t)
    assert cells(base)==cells(text),key
assert base.split(r'\begin{thebibliography}')[1]==text.split(r'\begin{thebibliography}')[1]
assert len(re.findall(r'\\subsection\{',text.split(r'\section{Method}')[1].split(r'\section{Experiments}')[0]))==4
assert 'XXXX' not in text and 'readout' not in text.lower()
with (root/'content-v137.tex').open('x',encoding='utf-8',newline='\n') as f: f.write(text)
print('v137 content patch: four stages; registered labels and scores preserved; ten equations, all table numbers and bibliography unchanged.')
