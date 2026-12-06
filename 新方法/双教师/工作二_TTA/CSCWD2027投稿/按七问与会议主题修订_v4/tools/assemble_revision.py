"""Assemble the revised English paper from the checked cloud baseline."""
import hashlib
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = (ROOT / 'inputs/cloud_baseline/main.tex').read_text(encoding='utf-8')
assert hashlib.sha256(source.encode()).hexdigest() == '1be8da64791d0d20287cbe52bd3910167a4f1de04f03df9bda21146d6540e53a'

def replace_once(text, old, new):
    assert text.count(old) == 1, old[:120]
    return text.replace(old, new, 1)

opening = (ROOT / 'opening.tex').read_text(encoding='utf-8')
start = source.index(r'\begin{abstract}')
end = source.index(r'\begin{figure*}', start)
text = source[:start] + opening + '\n' + source[end:]
start = text.index(r'\section{Method}')
end = text.index(r'\subsection{Balanced Ridge}', start)
text = text[:start] + (ROOT / 'definition.tex').read_text(encoding='utf-8') + text[end:]
text = replace_once(text,
    r'\subsection{Balanced Ridge}',
    r'\subsection{Class--Scene-Balanced Ridge}')
text = replace_once(text,
    'Stack support features into $\\mathbf X$, target rows into $\\mathbf Y$, and weights into $\\mathbf D=\\operatorname{diag}(w_1,\\ldots,w_{N_s})$.',
    'Stack features into $\\mathbf X\\in\\R^{N_s\\times d}$, target rows into $\\mathbf Y\\in\\R^{N_s\\times C}$, and weights into $\\mathbf D=\\operatorname{diag}(w_1,\\ldots,w_{N_s})$. The superscript $\\top$ denotes transpose.')
text = replace_once(text,
    'We solve this system in double precision using the original features.',
    'We solve this system in double precision on raw features, without centering, pointwise normalization, or an added intercept.')
text = replace_once(text,
    'These folds hold points out of the ridge fit. Each training fold retains all classes and recomputes its fitting weights and regularization scale.',
    'These folds hold points out of the new ridge fit. Five-shot requires at least two physical scenes per class, and one-shot requires two distinct original points per class. Each training fold retains all classes and recomputes its weights and regularization scale.')
text = replace_once(text,
    'where $f(i)$ identifies its held-out fold.',
    'where $f(i)\\in\\{1,\\ldots,F\\}$ identifies the held-out fold among $F$ folds, and the superscript $(-f(i))$ denotes a fit on the remaining supports.')
text = replace_once(text,
    'The complete support bank\'s class--scene weights aggregate the held-out evidence.',
    'The full support bank\'s class--scene weights aggregate this evidence. For score row $\\mathbf z$, $[\\operatorname{softmax}(\\mathbf z/T)]_c=\\exp(z_c/T)/\\sum_{k=1}^C\\exp(z_k/T)$, where $k$ indexes classes.')
text = replace_once(text,
    'We select $(\\gamma^*,\\alpha^*)$ by minimizing',
    'The coefficient $\\alpha$ is the readout probability weight. We select $(\\gamma^*,\\alpha^*)$, with stars denoting selected values, by minimizing')
text = replace_once(text, r'\section{Experiments}',
    (ROOT / 'reconstruction.tex').read_text(encoding='utf-8') + '\n' + r'\section{Experiments}')
text = replace_once(text,
    'The sources are our same-protocol HOP3D~\\cite{hop3d} reproduction and a dual-teacher student~\\cite{du2026}, both using PTv3~\\cite{ptv3} and 256-dimensional features. Each retains its original training regime.',
    'The sources are our HOP3D~\\cite{hop3d} reproduction and a dual-teacher student~\\cite{du2026}, both using PTv3~\\cite{ptv3}, six-channel color and normal inputs, and 256-dimensional output features. HOP3D values in this paper come from our reproduction. We re-evaluate its fixed checkpoints in the paired protocol below; the two inference seeds are repeated evaluations of each checkpoint. Each source retains its own training regime.')
text = replace_once(text,
    'Experiments use Python 3.8.20, PyTorch 2.1.0+cu118, NumPy 1.24.3, and one A800; readout fitting and calibration run in double precision on CPU.',
    'Experiments use Python 3.8.20, PyTorch 2.1.0+cu118, NumPy 1.24.3, and one A800. Readout fitting and calibration use double precision. Query inference disables automatic mixed precision and TF32; adaptation adds no backbone optimization.')
text = replace_once(text,
    'and joint $\\mathrm{HM}=2BN/(B+N)$.',
    'and the joint HM defined above. Ignored labels are excluded and zero-union classes receive zero IoU.')
old_caption = 'Unified benchmark comparison for both datasets and shot settings. B, N, and A are base, novel, and all-class mean IoU (\\%); HM measures joint recognition. Reported benchmark values~\\cite{gfsvl,hop3d} appear above our five-registration, two-inference-seed evaluation. Fully supervised results are an unranked reference. Shading denotes the support-guided readout; bold marks column maxima excluding full supervision.'
new_caption = 'Unified comparison on both datasets and shot settings. B, N, and A denote base, novel, and all-class mean IoU (\\%). Other benchmark entries follow the reported comparisons~\\cite{gfsvl,hop3d}. All HOP3D results are from our reproduction, re-evaluated with five support registrations and two inference seeds, as are the dual-teacher paired results. Shading denotes our readout; bold marks column maxima excluding the fully supervised reference. The main results use balanced readout and calibration--fusion before optional reconstruction.'
text = replace_once(text, old_caption, new_caption)
text = re.sub(r'^HOP3D~\\cite\{hop3d\}[^\n]*\n', '', text, flags=re.M)
text = replace_once(text, r'\emph{Our paired evaluation}', r'\emph{Our reproduced sources: paired evaluation}')
text = replace_once(text, 'HOP3D (reeval.)', 'HOP3D (our repro.)')
text = replace_once(text, 'HOP3D + readout &', 'HOP3D + readout &') if False else text
text = replace_once(text, 'Dual teacher (reeval.)', 'Dual teacher (ours)')
text = replace_once(text,
    'Table~\\ref{tab:main} compares the readout with prototype, geometric, and vision-language approaches in both shot settings. On ScanNet++ five-shot, HOP3D plus readout reaches 39.186 HM from its 34.339 re-evaluated source, and the dual-teacher readout reaches 39.167 from 34.374. The gains are 4.847 and 4.794 points. Both adapted HM values are above the reported GFS-VL and HOP3D values in the benchmark reference block. On ScanNet200 five-shot, the dual-teacher readout reaches 46.705 HM from 45.983, also above the reported HOP3D value of 45.52.',
    'Table~\\ref{tab:main} compares prototype, geometric, and vision-language approaches with the support-guided readout. On ScanNet++ five-shot, our HOP3D reproduction rises from 34.339 to 39.186 HM, while the dual-teacher source rises from 34.374 to 39.167, gains of 4.847 and 4.794 points. On ScanNet200 five-shot, the dual-teacher readout reaches 46.705 HM from 45.983. Its one-shot result increases from 43.238 to 43.637. The same annotations thus provide measurable decision improvements after source training has finished.')
text = replace_once(text,
    'The dual-teacher five-shot result combines a 0.872-point novel increase with a $-0.201$-point base adjustment and raises joint HM by 0.722. Probability fusion thus supports the joint recognition objective while retaining the source predictor as an explicit decision path.',
    'The dual-teacher five-shot readout attains 35.42 novel IoU and 68.53 base IoU, improving joint HM by 0.722. This balances task-specific category evidence with the trained source decisions in the shared vocabulary.')
start = text.index(r'\subsection{Component Analysis')
end = text.index(r'\begin{table*}', start)
text = text[:start] + (ROOT / 'components.tex').read_text(encoding='utf-8') + '\n' + text[end:]
text = replace_once(text,
    'Support-side component ablation: weighted out-of-fold NLL ($\\downarrow$), averaged over five registrations. Class and Scene indicate balancing in ridge fitting; all rows retain the same validation weights and folds. Temp. and Fusion indicate temperature calibration and source-probability fusion. Scores are the criterion used for support-side selection.',
    'Component ablation on our HOP3D reproduction. Entries are weighted out-of-fold NLL ($\\downarrow$), averaged over five registrations. Class/Scene indicate ridge-fitting balance; Temp./Fusion indicate calibration and source-probability fusion. All variants use the same folds and validation weights. Entries are the support criterion minimized during parameter selection.')
start = text.index(r'\subsection{The Compact Balanced-Ridge Layer}')
end = text.index(r'\section{Conclusion}', start)
text = text[:start] + (ROOT / 'design_studies.tex').read_text(encoding='utf-8') + '\n' + text[end:]
start = text.index(r'\section{Conclusion}')
end = text.index(r'\section*{Acknowledgment}', start)
conclusion = r'''\section{Conclusion}
Support annotations remain a useful source of task-specific decisions after model training. Our framework balances class--scene evidence, fits a closed-form readout on frozen features, and calibrates its fusion with the source head. Across two datasets, two shot settings, and two training sources, all eight mean HM comparisons improve and 39 of 40 source--registration pairs are positive. Gains reach 4.847 HM points on ScanNet++, with simultaneous base and novel improvements. Mapping-aware neighborhood reconstruction further refines replicated predictions. The resulting support-to-decision workflow offers a compact perception component for collaborative indoor systems: human-provided examples shape a common semantic output while the trained representation is retained.

'''
text = text[:start] + conclusion + text[end:]
# Preserve all twenty verified references and order them by first use.
start = text.index(r'\begin{thebibliography}')
end = text.index(r'\end{thebibliography}', start)
bibliography = text[start:end]
items = {}
for match in re.finditer(r'\\bibitem\{([^}]+)\}\s*([\s\S]*?)(?=\\bibitem\{|\Z)', bibliography):
    items[match.group(1)] = match.group(0).strip()
order = []
for match in re.finditer(r'\\cite\{([^}]+)\}', text[:start]):
    for key in match.group(1).split(','):
        if key not in order:
            order.append(key)
assert len(items) == 20 and set(order) == set(items), (order, items.keys())
text = text[:start] + '\\begin{thebibliography}{20}\n' + '\n'.join(items[key] for key in order) + '\n' + text[end:]
assert 'CPU' not in text
assert 'HOP3D~\\cite{hop3d} & 68.45' not in text
assert text.count(r'\bibitem{') == 20
assert text.count(r'\begin{table*}') == 2
assert r'\section{Problem Definition}' in text
assert r'\subsection{Neighborhood Probability Reconstruction}' in text
with (ROOT / 'main.tex').open('x', encoding='utf-8', newline='\n') as stream:
    stream.write(text)
for name in ('fig1.png', 'qualitative.png'):
    target = ROOT / name
    assert not target.exists()
    shutil.copyfile(ROOT / 'inputs/cloud_baseline' / name, target)
print('main.tex', len(text.encode()), hashlib.sha256(text.encode()).hexdigest())
print('references', len(order), 'figures', text.count(r'\begin{figure*}'), 'tables', text.count(r'\begin{table'))
