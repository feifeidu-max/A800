"""Reformat the main comparison around the primary HM scores."""
import re
import shutil
from decimal import Decimal
from pathlib import Path

root = Path(__file__).resolve().parents[1]
previous = root.parent / '结果来源澄清_v7'
text = (previous / 'main.tex').read_text(encoding='utf-8')
label_at = text.index(r'\label{tab:main}')
start = text.rfind(r'\begin{table*}', 0, label_at)
end = text.index(r'\end{table*}', label_at) + len(r'\end{table*}')
old_table = text[start:end]
rows = []
for line in old_table.splitlines():
    if ' & ' not in line or line.count('&') != 16:
        continue
    cells = line.split('&')
    name = cells[0].strip().replace(r'\rowcolor{readoutrow}', '')
    values = [re.sub(r'\\\\\s*$', '', x.strip()).strip() for x in cells[1:]]
    if not all(re.fullmatch(r'(?:\\textbf\{)?\d+\.\d+\}?', value) for value in values):
        continue
    rows.append((name, values))
assert len(rows) == 11
by_name = dict(rows)
hm_indices = (3, 7, 11, 15)
diag_indices = (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14)

def plain(value):
    return re.sub(r'\\textbf\{([^}]+)\}', r'\1', value)

hm_best = [max(Decimal(plain(values[i])) for name, values in rows if name != 'Fully supervised')
           for i in hm_indices]

def render(name, display=None, ours=False):
    values = by_name[name]
    scores = []
    for col, i in enumerate(hm_indices):
        value = plain(values[i])
        if name != 'Fully supervised' and Decimal(value) == hm_best[col]:
            value = r'\cellcolor{readoutbest}\textbf{' + value + '}'
        scores.append(value)
    label = display or name
    if ours:
        label = r'\textbf{' + label + '}'
    prefix = r'\rowcolor{readoutrow}' if ours else ''
    return prefix + label + ' & ' + ' & '.join(scores + [values[i] for i in diag_indices]) + r' \\'

parts = [r'''\begin{table*}[t]
\centering
\caption{Full-scene comparison. \textbf{HM (left) measures joint base--novel recognition}; B/N/A report diagnostic IoU (\%). Literature HOP3D uses original-paper results~\cite{hop3d}; controls and readouts use matched frozen checkpoints, five registrations, and two inference seeds. Shaded rows identify our method; darker HM cells mark column bests, excluding full supervision.}
\label{tab:main}
\fontsize{7.5}{9}\selectfont
\setlength{\tabcolsep}{1.6pt}
\renewcommand{\arraystretch}{1.10}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrr@{\hspace{6pt}}rrrrrrrrrrrr@{}}
\toprule
 & \multicolumn{4}{c}{\cellcolor{metrichead}\textbf{Primary score: HM $\uparrow$}} & \multicolumn{6}{c}{ScanNet200: diagnostic IoU} & \multicolumn{6}{c}{ScanNet++: diagnostic IoU} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-11}\cmidrule(lr){12-17}
Method & \multicolumn{2}{c}{ScanNet200} & \multicolumn{2}{c}{ScanNet++} & \multicolumn{3}{c}{1-shot} & \multicolumn{3}{c}{5-shot} & \multicolumn{3}{c}{1-shot} & \multicolumn{3}{c}{5-shot} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){12-14}\cmidrule(lr){15-17}
 & 1-shot & 5-shot & 1-shot & 5-shot & B & N & A & B & N & A & B & N & A & B & N & A \\
\midrule''']
parts.append(render('Fully supervised'))
parts.append(r'\midrule')
for name, _ in rows:
    if name in ('Fully supervised', 'HOP3D (our source)', 'Dual teacher (ours)',
                'HOP3D + readout', 'Dual teacher + readout'):
        continue
    parts.append(render(name))
parts.extend([r'\midrule', r'\multicolumn{17}{l}{\emph{Frozen source controls (without our readout)}} \\'])
parts.append(render('HOP3D (our source)'))
parts.append(render('Dual teacher (ours)', 'Dual teacher (source)'))
parts.extend([r'\midrule', r'\multicolumn{17}{l}{\textbf{Our support-guided readout}} \\'])
parts.append(render('HOP3D + readout', 'Ours (HOP3D)', ours=True))
parts.append(render('Dual teacher + readout', 'Ours (Dual teacher)', ours=True))
parts.extend([r'\midrule',
              r'\multicolumn{17}{l}{\textbf{Our readout variants attain the best HM in all four settings.}} \\',
              r'\bottomrule', r'\end{tabular*}', r'\end{table*}'])
text = text[:start] + '\n'.join(parts) + text[end:]
text = text.replace(r'\definecolor{readoutrow}{HTML}{EEF7F5}',
                    '\\definecolor{readoutrow}{HTML}{EEF7F5}\n'
                    '\\definecolor{readoutbest}{HTML}{CFE7DF}\n'
                    '\\definecolor{metrichead}{HTML}{EDF1F4}', 1)
text = text.replace('HOP3D + readout enables our module on those same checkpoints',
                    'Ours (HOP3D) enables our module on those same checkpoints', 1)
with (root / 'main.tex').open('x', encoding='utf-8', newline='\n') as stream:
    stream.write(text)
for name in ('fig1.png', 'qualitative.png'):
    assert not (root / name).exists()
    shutil.copyfile(previous / name, root / name)
with (root / 'tools/transfer.py').open('x', encoding='utf-8', newline='\n') as stream:
    stream.write((previous / 'tools/transfer.py').read_text(encoding='utf-8'))
print('Main table: four leading HM columns; separate controls and two highlighted readout variants.')
print('All eleven result rows and all sixteen metrics per row retained.')
