from pathlib import Path
import json
import difflib

ROOT=Path('C:/Ai/a800/新方法/双教师')
p=ROOT/'output/PDCAT_submit_20261029/ol_push/main.tex'
a=ROOT/'output/PDCAT_camera_ready/recheck_20261109'
s=p.read_text(encoding='utf-8')
old=r'''\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccc}
\hline
\multicolumn{5}{c}{\textbf{(c) Paired Differences vs.\ Reproduced HOP3D (HM IoU, pt)}} \\
\hline
\textbf{Setting} & \textbf{Mean} & \textbf{SD} & \textbf{Folds $>0$} & \textbf{Range} \\
\hline
ScanNet200 5-shot & $+1.42$ & 1.22 & 5/5 & $+0.30$ to $+3.02$ \\
ScanNet200 1-shot & $+0.08$ & 0.66 & 3/5 & $-0.64$ to $+1.03$ \\
ScanNet++ 5-shot & $+0.13$ & 1.09 & 3/5 & $-1.27$ to $+1.59$ \\
ScanNet++ 1-shot & $+0.49$ & 1.28 & 3/5 & $-0.91$ to $+2.05$ \\
\hline
\end{tabular*}'''
new=r'''\small
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrc}
\hline
\multicolumn{7}{c}{\textbf{(c) Paired HM Differences (Ours $-$ HOP3D, pt)}} \\
\hline
\textbf{Setting} & \textbf{Split 1} & \textbf{2} & \textbf{3} & \textbf{4} & \textbf{5} & \textbf{Mean $\pm$ SD} \\
\hline
ScanNet200 5-shot & $+2.42$ & $+0.30$ & $+0.82$ & $+3.02$ & $+0.53$ & $+1.42\pm1.22$ \\
ScanNet200 1-shot & $-0.64$ & $+0.43$ & $-0.31$ & $+1.03$ & $-0.09$ & $+0.08\pm0.66$ \\
ScanNet++ 5-shot & $+1.59$ & $+0.69$ & $-0.42$ & $-1.27$ & $+0.05$ & $+0.13\pm1.09$ \\
ScanNet++ 1-shot & $+1.55$ & $+0.26$ & $+2.05$ & $-0.49$ & $-0.91$ & $+0.49\pm1.28$ \\
\hline
\end{tabular*}'''
assert s.count(old)==1
s=s.replace(old,new)
old='\\noindent\\textbf{Paired Analysis.} Table~\\ref{tab:main}(c) reports paired per-fold differences, which are the appropriate statistic here because both methods are evaluated on the same five support splits. The ScanNet200 5-shot gain is positive in all five folds (mean $+1.42$pt, SD $1.22$). The ScanNet200 1-shot difference is $+0.08$pt with an SD of $0.66$ and is positive in three of five folds, so it lies inside the fold-to-fold variability of the protocol and is reported as directional rather than as an established improvement. Both ScanNet++ settings show the same three-of-five pattern (5-shot $+0.13$pt, SD $1.09$; 1-shot $+0.49$pt, SD $1.28$), which is consistent with support-set resampling dominating those splits. We therefore claim a consistent, robust gain only where the paired statistic supports it.'
new='\\noindent\\textbf{Paired Analysis.} Table~\\ref{tab:main}(c) lists the five paired HM differences and their sample SD (divisor $5-1$). ScanNet200 5-shot improves on all five splits ($+1.42\\pm1.22$pt). ScanNet200 1-shot improves on two of five splits ($+0.08\\pm0.66$pt), while ScanNet++ improves on three of five splits in each setting ($+0.13\\pm1.09$pt for 5-shot; $+0.49\\pm1.28$pt for 1-shot). The small mean differences are below the corresponding between-split SDs and do not establish a reliable gain. All splits use the same validation set, so these statistics describe sensitivity to support-set selection and do not constitute independent replications or establish statistical significance.'
assert s.count(old)==1
s=s.replace(old,new)
s=s.replace('Those records were not retained; consequently, no quantitative loss-amplification factor is asserted here.', 'The original per-point records could not be recovered; consequently, no quantitative loss-amplification factor is asserted here.')
s=s.replace('covering 2.2--2.4\\% of training points at 76.7\\% precision.', 'covering 2.2--2.4\\% of cached training points at 76.7\\% precision.')
p.write_text(s,encoding='utf-8',newline='\n')
before=p.with_name('main_before_recheck_20261109.tex').read_text(encoding='utf-8')
(a/'evidence/main_recheck.patch').write_text(''.join(difflib.unified_diff(before.splitlines(True),s.splitlines(True),fromfile='v51/main.tex',tofile='audited/main.tex')),encoding='utf-8')
print('Added five paired differences per setting; corrected ScanNet200 1-shot to 2/5; sample SD unchanged.')
