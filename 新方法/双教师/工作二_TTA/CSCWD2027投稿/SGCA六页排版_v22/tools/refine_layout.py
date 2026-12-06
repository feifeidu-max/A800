"""Keep headings at IEEE spacing; give prose a small amount of optical end flexibility."""
from pathlib import Path
import re
root=Path(__file__).resolve().parents[1]
s=(root/'layout-01.tex').read_text(encoding='utf-8')
def once(a,b):
    global s
    assert s.count(a)==1,a[:80]
    s=s.replace(a,b)
# Do not justify section titles or the standalone Contributions heading.
once(r'\newcommand{\sgprose}{\parfillskip=0pt\relax}',r'''\newcommand{\sgprose}{\parfillskip=0pt plus .035\linewidth\relax}
\newcommand{\sgnormal}{\parfillskip=0pt plus 1fil\relax}''')
s=re.sub(r'^(\\(?:sub)?section\*?\{[^}]+\}(?:\\label\{[^}]+\})?)(?:\\sgprose)?$',lambda m:r'\sgnormal'+m[1]+r'\sgprose',s,flags=re.M)
once(r'\noindent\textbf{Contributions.}',r'\sgnormal\noindent\textbf{Contributions.}')
# Queue the registration figure one page earlier, near the experimental setup.
a=s.index(r'\begin{figure*}',s.index(r'\label{sec:sgfusion}')); b=s.index(r'\end{figure*}',a)+len(r'\end{figure*}')
fig=s[a:b];assert '{registration_gains.pdf}' in fig
s=s[:a]+s[b:];idx=s.index(r'\sgnormal\subsection{Out-of-Fold');s=s[:idx]+fig+'\n\n'+s[idx:]
# Reduce duplicated wording without removing protocol details or numerical evidence.
once('These predictions reveal how the classifier scores labels outside its fitting set and provide a common scale for calibration', 'The resulting scores provide the evidence for temperature calibration')
once('At inference, the two classifiers score the same query features, and their probabilities are mixed with this fixed weight', 'At inference, both classifiers score the same features and mix their probabilities with that fixed weight')
once('The final label $\\hat y_j$ is the class with the largest entry in $\\mathbf p_j^{\\rm out}$. Thus fusion decides between classes at the encoder resolution, while the inverse map determines where each decision applies in the original scan. Under a one-to-one map, every label follows directly from the fused classifier probabilities.',r'The largest entry of $\mathbf p_j^{\rm out}$ determines the final label $\hat y_j$. Fusion thus selects among classes at encoder resolution; the inverse map locates those decisions in the original scan.')
once('Each penalty therefore yields calibrated probabilities on the same held-out points before the adapted and source classifiers are compared.', 'These calibrated probabilities can now be compared with the source predictions on the same supports.')
once('The source and adapted classifiers predict the same $C$ classes, so we mix their probabilities rather than adding scores on different scales. For an adapted-classifier weight', 'Both classifiers predict the same $C$ classes. For an adapted-classifier weight')
once('The refitted matrix, the temperature $T_{\\gamma^*}$ obtained from held-out scores, and $\\alpha^*$ stay fixed across query scenes.',r'The final matrix, held-out temperature $T_{\gamma^*}$, and $\alpha^*$ remain fixed across queries.')
once('Paired HM gains from SGCA on HOP3D (left) and the dual-teacher student~\\cite{du2026} (right). Each dot is one registration averaged over two inference seeds; segments span the five registrations, and the right-hand values give their means.',r'SGCA gains on HOP3D (left) and the dual-teacher student~\cite{du2026} (right). Each dot averages two inference seeds for one registration; segments span five registrations, with means at right.')
once('Matched five-shot predictions from the frozen HOP3D source and SGCA:', 'Matched HOP3D and SGCA five-shot predictions:')
s=re.sub(r'\n{3,}','\n\n',s)
with (root/'layout-02.tex').open('x',encoding='utf-8',newline='\n') as f:f.write(s)
