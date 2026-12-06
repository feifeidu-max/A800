from pathlib import Path
import difflib
import json

ROOT = Path('C:/Ai/a800/新方法/双教师')
SOURCE = ROOT / 'output/PDCAT_submit_20261029/ol_push/main.tex'
AUDIT = ROOT / 'output/PDCAT_camera_ready/recheck_20261109'
s = SOURCE.read_text(encoding='utf-8')

old = r'''\begin{table}[t]
\centering
\caption{Loss allocation before and after supervision re-weighting, measured on a frozen student. The absolute population behind these shares is 4.07M anchors on average per support split (3.85M--4.25M across folds) drawn from 174.35M supervised training points, of which 2.09M anchors belong to the 22 high-noise classes and 0.09M to the 17 anchor-poor classes.}
\label{tab:weight}
\setlength{\tabcolsep}{2pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccc}
\hline
\textbf{Metric} & \textbf{Original} & \textbf{Re-Weighted} & \textbf{Change} \\
\hline
Effective anchor share & 1.93\% & 4.24\% & $2.20\times$ \\
Long-tail anchor mass & 1.00 & 51.8 & $51.8\times$ \\
High-noise loss mass & 100\% & 66.8\% & $-33.2\%$ \\
Clean supervision loss ratio & 1.000 & 1.019 & $+1.9\%$ \\
\hline
\end{tabular*}
\end{table}'''
new = r'''\begin{table}[t]
\centering
\caption{Anchor-bank point counts for ScanNet200 5-shot. Each bank contains 174{,}350{,}109 cached training points, including points without an anchor. Coverage is the anchor count divided by this population. High-noise counts refer to anchors in the 22 deployed suppression classes; anchor-poor counts refer to the 17 novel classes with stored scarcity weight at least 1.5. These are point counts, not loss shares.}
\label{tab:weight}
\setlength{\tabcolsep}{2pt}
\small
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}crrcr}
\hline
\textbf{Split} & \textbf{All anchors} & \textbf{High-noise} & \textbf{Coverage} & \textbf{Anchor-poor} \\
\hline
1 & 4{,}117{,}620 & 2{,}231{,}172 & 2.36\% & 325{,}342 \\
2 & 3{,}853{,}998 & 2{,}057{,}604 & 2.21\% & 3{,}996 \\
3 & 4{,}184{,}994 & 2{,}020{,}815 & 2.40\% & 23{,}986 \\
4 & 4{,}246{,}295 & 2{,}241{,}744 & 2.44\% & 18{,}181 \\
5 & 3{,}938{,}116 & 1{,}878{,}274 & 2.26\% & 78{,}952 \\
\hline
Mean & 4{,}068{,}205 & 2{,}085{,}922 & 2.33\% & 90{,}091 \\
\hline
\end{tabular*}
\end{table}'''
assert s.count(old) == 1
s = s.replace(old,new)

old = r'''\noindent\textbf{Supervision Re-Weighting Effects.} Table~\ref{tab:weight} evaluates re-weighting on frozen student $f_{\theta_0}$ through the loss share of a point set,
\begin{equation}
\phi(S)=\frac{\sum_{p\in S}w_p\,\mathrm{CE}\big(f_{\theta_0}(p),\tilde y(p)\big)}{\sum_{p\in\mathcal{B}}w_p\,\mathrm{CE}\big(f_{\theta_0}(p),\tilde y(p)\big)},
\label{eq:share}
\end{equation}
where $S\subseteq\mathcal{B}$ is a supervised subset and $\phi(S)$ its weighted-loss share, a proxy for optimization influence rather than a gradient norm. Table~\ref{tab:weight} shows that re-weighting raises anchor share from 1.93\% to 4.24\%, amplifies long-tail loss mass by $51.8\times$, and reduces high-noise loss mass by 33.2\%, with a clean-supervision ratio of 1.019. The denominators behind these ratios are small enough to state explicitly. The 17 anchor-poor classes hold 0.09M of the 4.07M anchors on average, and as few as 4.0k in one fold, which is 0.05\% of the 174.35M supervised points; a $51.8\times$ amplification of such a population still leaves it a minor share of the total loss, so the effect should be read as targeted redistribution rather than as a shift of the overall objective.'''
new = r'''\noindent\textbf{Anchor Population and Re-Weighting Interpretation.} Table~\ref{tab:weight} reports the absolute point counts underlying the sparse-anchor analysis. Across five splits, the 17 anchor-poor classes contain 90{,}091 anchors on average, or 0.052\% of the 174{,}350{,}109 cached training points; their counts range from 3{,}996 to 325{,}342. The denominator includes non-anchor and potentially unsupervised points, so these percentages do not represent the training loss or the supervised set $\mathcal B$. Quantifying a change in loss allocation additionally requires per-point cross-entropy values from a fixed student under identical sampling. Those records were not retained; consequently, no quantitative loss-amplification factor is asserted here. The sequential ablation in Table~\ref{tab:ablation} measures the performance change associated with re-weighting, but does not identify its point-wise loss contribution.'''
assert s.count(old) == 1
s = s.replace(old,new)

SOURCE.write_text(s, encoding='utf-8', newline='\n')
before = SOURCE.with_name('main_before_recheck_20261109.tex').read_text(encoding='utf-8')
(AUDIT/'evidence/main_recheck.patch').write_text(''.join(difflib.unified_diff(before.splitlines(True),s.splitlines(True),fromfile='v51/main.tex',tofile='audited/main.tex')),encoding='utf-8')
print(json.dumps({'table3':'absolute point populations only','removed_unsupported_loss_statistics':True,'chars':len(s)}))
