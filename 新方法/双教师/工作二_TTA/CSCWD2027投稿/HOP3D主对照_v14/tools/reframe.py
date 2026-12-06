"""Reframe the CSCWD paper around the matched HOP3D readout-off/on experiment."""
import argparse
import json
import re
import shutil
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('baseline', type=Path)
parser.add_argument('plot_data', type=Path)
parser.add_argument('out', type=Path)
args = parser.parse_args()
base = (args.baseline / 'main.tex').read_text(encoding='utf-8')
old_md = (args.baseline / 'intro_versions.md').read_text(encoding='utf-8')
stat = json.loads(args.plot_data.read_text(encoding='utf-8'))['statistics']
settings = ('sc200_k1', 'sc200_k5', 'scpp_k1', 'scpp_k5')
deltas = [f"+{stat[s]['HOP3D']['mean']:.3f}" for s in settings]
assert deltas == ['+0.600', '+0.817', '+2.552', '+4.847']


def once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f'Unexpected baseline near {before[:70]}')
    return text.replace(before, after, 1)


def line(text, prefix, after):
    matches = [l for l in text.splitlines() if l.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f'Expected one line for {prefix}, got {len(matches)}')
    return once(text, matches[0], after)


src = base
src = once(src,
    'Across two frozen models, two indoor benchmarks, and two shot counts, this readout raises mean HM in all eight comparisons. On ScanNet++ five-shot, it adds 4.847 HM points to a hierarchical-prototype model and 4.794 to a dual-teacher model. On the latter, base and novel IoU rise together by 2.628 and 4.323 points, with no new annotations.',
    'On our frozen reproduction of HOP3D, a model based on hierarchical orthogonal prototypes, the readout improves HM in all five support registrations for each of four benchmark settings. On ScanNet++ five-shot, it raises HM from 34.339 to 39.186 (+4.847 points), with gains of 2.767 points in base IoU and 4.366 in novel IoU. The comparison uses the same trained weights and requires no new annotations.')
contrib = r'We show that annotations still improve joint recognition after HOP3D~\cite{hop3d} has trained on them. Against the same frozen checkpoints, the readout gains 0.600 and 0.817 HM points on ScanNet200~\cite{scannet200} at one and five shots, and 2.552 and 4.847 on ScanNet++~\cite{scannetpp}; all 20 setting--registration pairs improve.'
src = line(src, r'\item We show that annotations retain value', r'\item '+contrib)
src = once(src, r'GFS-VL~\cite{gfsvl} brings vision-language pseudo-labels into joint segmentation alongside sparse support annotations, while dual-teacher consensus~\cite{du2026} weights supervision by reliability.', r'GFS-VL~\cite{gfsvl} uses vision--language pseudo-labels to supplement sparse manual annotations when training a joint segmenter.')

at = src.index(r'\label{tab:main}')
start = src.rindex(r'\begin{table*}', 0, at)
end = src.index(r'\end{table*}', at) + len(r'\end{table*}')
table = src[start:end]
table = line(table, r'\caption', r'\caption{Full-scene segmentation (\%). The literature rows report benchmark results; HOP3D (reported) is from the original paper~\cite{hop3d}. In the paired block, HOP3D (our source) has the readout off. The final row subtracts this control from the readout-on result using unrounded scores, not the literature row. HM measures joint recognition; B/N/A are mean class IoU for base, novel, and all classes.}')
table = line(table, r'HOP3D~\cite{hop3d} &', next(l for l in table.splitlines() if l.startswith(r'HOP3D~\cite{hop3d} &')).replace('HOP3D~', 'HOP3D (reported)~', 1))
old_source = next(l for l in table.splitlines() if l.startswith('HOP3D (our source) &'))
old_ours = next(l for l in table.splitlines() if l.startswith(r'\rowcolor{readoutrow}\textbf{Ours (HOP3D)} &'))
cells = old_ours.split(' & ')[1:]
assert len(cells) == 16
clean = lambda x: re.sub(r'\\textbf\{([^{}]*)\}', r'\1', x.replace(r'\cellcolor{readoutbest}', ''))
ours = r'\rowcolor{readoutrow}\textbf{HOP3D + our readout} & ' + ' & '.join(clean(x) for x in cells)
delta_row = r'Paired HM gain (pp) & ' + ' & '.join(r'\cellcolor{readoutbest}\textbf{' + v + '}' for v in deltas) + r' & \multicolumn{12}{l}{\emph{Readout on minus off; same checkpoints, registrations, and query passes.}} \\'
lo = table.index(r'\multicolumn{17}{l}{\emph{Frozen source controls')
hi = table.index(r'\bottomrule', lo)
table = (table[:lo] + '\n'.join([r'\multicolumn{17}{l}{\emph{Matched experiment on our frozen HOP3D reproduction}} \\', old_source, ours, delta_row]) + '\n' + table[hi:])
assert 'Dual teacher' not in table and 'best HM' not in table
src = src[:start] + table + src[end:]

src = line(src, r'\textbf{Baselines and controls.}',
    r'''\textbf{Literature comparisons.} Table~\ref{tab:main} includes prototype-based category extension (PIFS~\cite{pifs}), label propagation (AttMPTI~\cite{attmpti}), support--query correlations (COSeg~\cite{coseg}), geometric words (GW~\cite{gw}), vision--language supervision (GFS-VL~\cite{gfsvl}), and hierarchical orthogonal prototypes (HOP3D~\cite{hop3d}).

\textbf{Why use a matched HOP3D control?} HOP3D (reported) gives the original authors' scores on their trained models~\cite{hop3d}. HOP3D (our source) is the original prediction head on our previously trained reproduction checkpoints, evaluated here with the readout disabled. It is a different set of weights and a separate evaluation, not a second measurement of the authors' predictions. To isolate the readout, we obtain the off and on predictions from the same frozen query forward pass, for the same supports and seeds, and score both with the same evaluator. For ScanNet200 five-shot, the original paper reports 45.52 HM; our matched scores are 44.578 (off) and 45.394 (on), a gain of 0.817 points from unrounded results. Subtracting 45.52 would also count differences between experiments. The 44.56 HM in our earlier evaluation of the reproduction~\cite{du2026} is a historical result; all gains here use the current off/on pair.''')
src = once(src, r'Both frozen PTv3~\cite{ptv3} sources produce 256-dimensional features from color and normals.', r'Our frozen HOP3D reproduction uses PTv3~\cite{ptv3} with color and normals and returns 256-dimensional point features.')
src = line(src, 'The two readout variants together attain',
    r'Enabling the readout on the same HOP3D checkpoints raises mean HM in all four settings (Table~\ref{tab:main}). On ScanNet200, the paired gains are 0.600 points at one shot and 0.817 at five shots. On ScanNet++, the corresponding gains are 2.552 and 4.847 points. All five registrations improve within each setting, yielding 20 positive matched comparisons (Fig.~\ref{fig:gains}, left).')
src = line(src, 'On ScanNet++ five-shot, the gain spans both class groups:',
    'The ScanNet++ five-shot result shows what drives the joint gain: HM rises from 34.339 to 39.186 as both novel IoU (23.79 to 28.16) and base IoU (61.72 to 64.49) increase. On ScanNet200 five-shot, novel IoU rises from 33.39 to 34.31 while base IoU stays near 67 (67.04 to 67.08). The readout thus improves novel recognition alongside preserved or stronger base predictions.')
transfer = r'''\textbf{Transfer to a second training source.} We repeat the paired test on a frozen PTv3 student from our dual-teacher study~\cite{du2026}, accepted for PDCAT 2026 and awaiting publication. That study trained the student; the readout and the gains reported here are from the present work. The teachers were calibrated using full support-scene labels, and the ScanNet200 noise audit used training annotations. Each student is compared with its own readout-off prediction. HM gains are 0.399/0.722 points on ScanNet200 and 2.549/4.794 on ScanNet++ (one/five shot), with positive gains in 19 of 20 setting--registration pairs (Fig.~\ref{fig:gains}, right). On ScanNet++ five-shot, the gain is $4.794\pm0.438$ points for the student and $4.847\pm0.670$ for HOP3D (mean $\pm$ sample standard deviation across five registrations after seed averaging).'''
src = once(src, r'\subsection{Further Experiments}'+'\n'+r'\begin{figure*}', r'\subsection{Further Experiments}'+'\n'+transfer+'\n\n'+r'\begin{figure*}')
src = line(src, r'\caption{Paired HM gains from enabling', r'\caption{Within-checkpoint HM gains. Left: the primary HOP3D experiment. Right: transfer to our dual-teacher student. Each dot is one support registration averaged over two inference seeds; segments show the observed range. Gains are positive for 20/20 HOP3D and 19/20 student setting--registration pairs.}')
src = line(src, r'\textbf{Does the gain persist across supports?}', '').replace('\\end{figure*}\n\n\n\\begin{figure*}', '\\end{figure*}\n\n\\begin{figure*}')
src = once(src, 'Two separately paired comparisons use the dual-teacher source', 'Two separately paired comparisons use the same frozen dual-teacher student')
src = once(src, 'We chose $\\beta=0.75$ on 24 five-shot development scenes and evaluated all 50 validation scenes at inference seed 20261106', 'On the dual-teacher student, we chose $\\beta=0.75$ on 24 five-shot development scenes and evaluated all 50 validation scenes at inference seed 20261106')
src = once(src, 'Reconstruction weight on all 50 ScanNet++ validation scenes.', 'Reconstruction weight on the frozen dual-teacher student, evaluated on all 50 ScanNet++ validation scenes.')
src = once(src, 'With one fit per registration, mean HM rises in all eight paired comparisons. On ScanNet++ five-shot, base and novel IoU rise together on both frozen sources.', 'With one fit per registration, the readout improves HOP3D in all 20 matched comparisons. On ScanNet++ five-shot it adds 4.847 HM points while improving both base and novel IoU. Existing annotations can therefore refine a shared indoor map without changing its encoder.')
src = once(src, r'in \emph{Proc. PDCAT}, 2026, accepted for publication.', r'accepted for publication in \emph{Proc. PDCAT 2026}, forthcoming.')

# Reorder the same IEEE entries by first citation and carry those numbers into the two-version handout.
begin = r'\begin{thebibliography}{20}'
endbib = r'\end{thebibliography}'
body, rest = src.split(begin)
bib, tail = rest.split(endbib)
entries = {m[1]:m[0].strip() for m in re.finditer(r'\\bibitem\{([^}]+)\}.*?(?=\\bibitem\{|\Z)', bib, re.S)}
order = list(dict.fromkeys(k for cluster in re.findall(r'\\cite\{([^}]+)\}', body) for k in cluster.split(',')))
assert len(order) == len(entries) == 20 and set(order) == set(entries)
main = body + begin + '\n' + '\n'.join(entries[k] for k in order) + '\n' + endbib + tail

def readable(s):
    s = re.sub(r'~?\\cite\{([^}]+)\}', lambda m: ' [' + ', '.join(str(order.index(k)+1) for k in m[1].split(','))+']', s)
    s = s.replace(r'Figure~\ref{fig:overview}', 'Figure 1').replace(r'Fig.~\ref{fig:overview}', 'Fig. 1')
    return s.replace('--', '\N{EN DASH}').replace('~',' ')

unmerged = (args.baseline/'sections'/'intro_unmerged.tex').read_text(encoding='utf-8').strip()
unmerged = once(unmerged, r'vision--language supervision supplements sparse manual labels~\cite{gfsvl}, hierarchical orthogonal prototypes organize base and novel categories~\cite{hop3d}, and agreement between semantic and instance teachers provides training targets~\cite{du2026}.', r'vision--language supervision supplements sparse manual labels~\cite{gfsvl}, while hierarchical orthogonal prototypes organize base and novel categories~\cite{hop3d}.')
unmerged = once(unmerged, r'On ScanNet++~\cite{scannetpp} five-shot, the main readout improves HM by 4.794 points on the dual-teacher source and 4.847 on the HOP3D reproduction, without new annotations.', r'On ScanNet++~\cite{scannetpp} five-shot, turning on the readout raises HM from 34.339 to 39.186 on the same frozen HOP3D reproduction, with no new annotations.')
merged = body.split(r'\section{Introduction}')[1].split(r'\noindent\textbf{Contributions.}')[0].strip()
assert len(unmerged.split('\n\n')) == 6 and len(merged.split('\n\n')) == 5
headings = list(re.finditer(r'^## .+$',old_md,re.M)); assert len(headings)==3
md = (old_md[:headings[0].end()]+'\n\n'+readable(unmerged)+'\n\n'+headings[1][0]+'\n\n'+readable(merged)+'\n\n'+headings[2][0]+'\n\n'
    +'\n\n'.join(str(i)+'. '+readable(v) for i,v in enumerate(re.findall(r'\\item (.+)', body[body.index(r'\section{Introduction}'):body.index(r'\section{Related Work}')]),1))+'\n')
assert 'dual-teacher' not in md and 'awaiting publication' in main
args.out.mkdir(parents=True,exist_ok=True)
for fname, text in [('main.tex',main), ('intro_versions.md',md)]:
    with (args.out/fname).open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(text)
for fname in ('fig1.png','registration_gains.pdf','qualitative_comparison.pdf'):
    if (args.out/fname).exists():
        raise FileExistsError(fname)
    shutil.copyfile(args.baseline/fname,args.out/fname)
print('Prepared main manuscript and accompanying introductions; same three artwork files.')
