"""Apply anchored prose/caption updates and check all numbered equations and table scores."""
import os
import re
from decimal import Decimal
from pathlib import Path

root = Path(__file__).resolve().parents[1]
base = (root / 'inbound/v113/main_tex/main.tex').read_text(encoding='utf-8')
path = root / 'main.tex'
text = path.read_text(encoding='utf-8')


def once(old, new):
    global text
    assert text.count(old) == 1, old[:90]
    text = text.replace(old, new, 1)


def paragraph(prefix, replacement):
    matches = [line for line in text.splitlines() if line.startswith(prefix)]
    assert len(matches) == 1, prefix
    once(matches[0], replacement)


once('Shared parameters $\\mathbf W$, $T$, and $\\alpha$ connect the stages.',
     r'The stages share a readout matrix $\mathbf W$, a temperature $T$, and a readout weight $\alpha$.')
once('For evaluation, $B$ and $N$ are the base- and novel-class mean IoUs;',
     'Query labels are used only for evaluation. The base- and novel-class mean IoUs are $B$ and $N$;')
once(r'We fit the linear readout matrix $\mathbf W\in\R^{d\times C}$ by minimizing',
     r'The joint linear readout matrix $\mathbf W\in\R^{d\times C}$ solves the ridge problem')
once(r'The diagonal matrix $\mathbf D=\operatorname{diag}(w_1,\ldots,w_{N_s})$ places point weights on its diagonal.',
     r'The $N_s\times N_s$ matrix $\mathbf D=\operatorname{diag}(w_1,\ldots,w_{N_s})$ has point weights on its diagonal and zeros elsewhere.')
once(r'We form the weighted feature Gram matrix $\mathbf G=',r'We form the $d\times d$ weighted feature Gram matrix $\mathbf G=')
once(r'and feature--target cross-product $\mathbf Q=',r'and $d\times C$ feature--target cross-product $\mathbf Q=')

paragraph('To judge the added readout', r"Each five-shot fold holds one physical scene (all scans, blocks, and classes) out of the new readout fit. For one shot, we sort each class's points lexicographically by original coordinates, scan name, and original point index. The first halves form one fold (taking the extra point for odd counts); the rest form the other. Scenes may be shared across these two folds. We require at least two scenes per class at five shots or two distinct original points per class at one shot, with every class retained in each training fold. For each relative penalty $\gamma$ in the candidate set $\Gamma=\{0.01,0.1,1\}$, we recompute $w_i$ and $\rho_\gamma$ on the training fold. The out-of-fold score row $\mathbf z_i^\gamma$ contains one score per class for held-out point $i$:")
paragraph('Here $f(i)',r'Of $F$ folds, $f(i)\in\{1,\ldots,F\}$ contains point $i$; the superscript $(-f(i))$ denotes a fit without that fold. For a score row $\mathbf z$, $z_k$ is its entry for class $k$. At temperature $T>0$, softmax assigns class $c$ probability $S_T(\mathbf z)_c=\exp(z_c/T)/\sum_{k=1}^C\exp(z_k/T)$, with $\exp$ the natural exponential. For each $\gamma$, the fitted temperature $T_\gamma$ minimizes the loss on all $N_s$ out-of-fold predictions~\cite{guo2017}:')
paragraph('We solve in inverse temperature',r'Brackets indexed by $y_i$ select the probability of the observed label; $\log$ is the natural logarithm. Calibration uses the full bank\'s weights. Endpoint derivatives in inverse temperature $1/T\in[10^{-4},10^4]$ identify a boundary optimum; otherwise we bisect 80 times. For a readout weight $\alpha$ in the candidate set $\mathcal A=\{0,0.05,0.1,0.2,0.4\}$, the mixed class distribution for point $i$ is'.replace("bank\\'s", "bank's"))
paragraph('For readout weights',r'We select $(\gamma^*,\alpha^*)$ by minimizing the weighted negative log-likelihood $-\sum_iw_i\log p_{i,y_i}^{\gamma,\alpha}$, where $p_{i,y_i}^{\gamma,\alpha}$ is the true-class entry for candidate pair $(\gamma,\alpha)$. The shared source endpoint $\alpha=0$ leaves 13 distinct candidates. Losses within $10^{-12}$ of the minimum favor smaller $\alpha$, then larger $\gamma$; we keep the source unless the selected mixture improves its loss by more than this tolerance. Stars mark selected values. For $\alpha^*>0$, we recompute weights and ridge statistics and refit $\mathbf W_{\gamma^*}$ on all supports. This matrix, its calibrated temperature $T_{\gamma^*}$, and $\alpha^*$ are the parameters reused in Fig.~\ref{fig:overview}.')

paragraph('Let $m$ index a query unit',r'Let $\mathcal C$ be the set of query units processed by the encoder and $m$ index one such unit. Superscript $\mathrm q$ marks query features $\mathbf x_m^{\rm q}$ and frozen-head probabilities $\mathbf p_m^{0,\rm q}$ from the same forward pass. The fused probability row $\mathbf p_m^{\rm unit}$ assigns weight $1-\alpha^*$ to the source and $\alpha^*$ to the readout:')
paragraph('Let $\\pi(j)$ map original point',r'The inverse map $\pi(j)$ gives the unit in $\mathcal C$ assigned to original point $j$. The ratio $r=|\mathcal P|/|\mathcal C|$ counts original points per unit on average. Copying the unit prediction gives the initial row $\mathbf p_j=\mathbf p_{\pi(j)}^{\rm unit}$. Under the identity protocol ($r=1$), $\mathbf p_j^{\rm out}=\mathbf p_j$. For $r>1$, nearby anchors on compatible surfaces refine the copied rows.')
paragraph('Unit $m$ contributes',r'The anchor index $a(m)=\min\{j:\pi(j)=m\}$ selects the lowest-index original point assigned to unit $m$; its representative probability row is $\mathbf p_m^{\rm rep}=\mathbf p_{a(m)}$. At point $j$, $\mathbf v_j$ is RGB scaled to $[0,1]$ and $\mathbf n_j$ the recorded normal. Bars mark anchor attributes: $\bar{\mathbf u}_m$, $\bar{\mathbf v}_m$, and $\bar{\mathbf n}_m$ are the coordinate, color, and normal at $a(m)$. The candidate set $\mathcal N_j$ contains the unit indices of the three nearest anchors within $0.03$~m, or fewer if necessary. For $m\in\mathcal N_j$, $\mathbf t_{jm}=\mathbf u_j-\bar{\mathbf u}_m$ is the anchor-to-point displacement, $d_{jm}=\|\mathbf t_{jm}\|_2$ its length, and $q_{jm}=|\mathbf n_j^\top\bar{\mathbf n}_m|$ the absolute normal agreement. The plane offset $h_{jm}$ is the smaller absolute projection onto either endpoint normal $\mathbf n$:')
paragraph('The indicator $\\delta_{jm}$',r'The binary gate $\delta_{jm}$ is one if $\|\mathbf n_j\|_2>0$, $q_{jm}\ge0.8660254$, and $h_{jm}\le0.01$~m, and zero otherwise. Rejected anchors are not replaced. With RGB distance $b_{jm}=\|\mathbf v_j-\bar{\mathbf v}_m\|_2$, the unnormalized weight of anchor $m$ for point $j$ is')
paragraph('The spatial, color, and normal scales',r'The spatial, color, and normal scales are $\sigma_u=0.02$~m, $\sigma_v=0.10$, and $\sigma_n=0.10$. Let $s_j=\sum_{m\in\mathcal N_j}\kappa_{jm}$ be the total anchor weight. For $s_j>0$, the neighborhood estimate is $\tilde{\mathbf p}_j=\sum_{m\in\mathcal N_j}\kappa_{jm}\mathbf p_m^{\rm rep}/\max(s_j,\varepsilon)$, with denominator floor $\varepsilon=10^{-300}$; otherwise $\tilde{\mathbf p}_j=\mathbf p_j$. The mixing coefficient $\beta$ weights this estimate against the copied row. Superscript $\mathrm B$ denotes the reconstruction branch, whose final point probabilities are')

# Exact acceptance status as stated by the authors; do not change the cited title or authors.
once('the student from our dual-teacher paper~\\cite{du2026}, accepted for PDCAT 2026 and awaiting publication.', 'the student from our earlier dual-teacher study~\\cite{du2026}.')
once(r'accepted for publication in \emph{Proc. PDCAT 2026}, forthcoming.', 'accepted for PDCAT 2026.')

# Format Table I by column, never by method, with a separate encoding for paired gains.
once('Bold scores in our readout row mark column bests among the listed few-shot methods.', 'Bold scores mark column bests among the listed few-shot methods, including ties; full supervision is a separate reference.')
once('highlighted HM gains use unrounded differences', 'shaded gains are HM differences in percentage points (pp) computed from unrounded scores')
anchor=text.index(r'\label{tab:main}')
lo=text.index(r'\begin{tabular*}',anchor)
hi=text.index(r'\end{tabular*}',lo)
table=text[lo:hi].splitlines(keepends=True)
rows=[]
for j,l in enumerate(table):
    s=l.rstrip()
    if s.count('&')!=16 or not s.endswith(r'\\'):
        continue
    c=[x.strip() for x in s[:-2].split('&')]
    values=[re.sub(r'\\textbf\{([^}]+)\}',r'\1',v) for v in c[1:]]
    if c[0]=='Fully supervised' or not all(re.fullmatch(r'\d+\.\d+',v) for v in values):
        continue
    rows.append((j,c[0],values))
assert len(rows)==8
maxima=[max(Decimal(vals[k]) for _,_,vals in rows) for k in range(16)]
for j,name,vals in rows:
    fmt=[r'\textbf{'+v+'}' if Decimal(v)==best else v for v,best in zip(vals,maxima)]
    table[j]=name+' & '+' & '.join(fmt)+r' \\'+'\n'
    if any(Decimal(v)==best for v,best in zip(vals,maxima)):
        print(name, [v for v,best in zip(vals,maxima) if Decimal(v)==best])
for j,l in enumerate(table):
    if l.startswith('Paired HM gain (pp)'):
        table[j]=re.sub(r'\\textbf\{(\+\d+\.\d+)\}',r'\1',l)
text=text[:lo]+''.join(table)+text[hi:]
once('Class/Scene indicate fitting balance; Temp./Fusion indicate calibration and source fusion. All variants share validation weights and folds.',r'Class/Scene denote fitting balance; Temp./Fusion denote calibration and source fusion. $\checkmark$, $\times$, and -- mean enabled, disabled, and not applicable. All variants share evaluation weights and folds.')

# All equations, scores, and references other than the approved status must compare with the cloud baseline.
pattern=r'\\begin\{equation\}.*?\\end\{equation\}'
assert len(re.findall(pattern,base,re.S))==10
assert re.findall(pattern,base,re.S)==re.findall(pattern,text,re.S)
assert r'\includegraphics[width=\textwidth]{fig1.pdf}' in text
b0,b1=base.split(r'\begin{thebibliography}{20}')[1],text.split(r'\begin{thebibliography}{20}')[1]
assert b0.replace(r'accepted for publication in \emph{Proc. PDCAT 2026}, forthcoming.','accepted for PDCAT 2026.')==b1
for key in ('tab:main','tab:capacity','tab:ablation','tab:reconstruction'):
    def numbers(t):
        q=t.index('\\label{'+key+'}')
        a=t.index(r'\toprule',q); b=t.index(r'\bottomrule',a)
        return re.findall(r'[-+]?\d+\.\d+',t[a:b])
    assert numbers(base)==numbers(text),key
stage=root/'main-symbols-first-pass.tex'
with stage.open('x',encoding='utf-8',newline='\n') as f:
    f.write(text)
from shutil import copyfile
copyfile(stage,path)
print('Ten display equations unchanged; all tabulated numeric results unchanged; exact status and PDF figure retained.')
