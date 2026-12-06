"""Restore the HOP3D/readout experiment while retaining published comparisons."""
import hashlib
import re
import shutil
from pathlib import Path

root = Path(__file__).resolve().parents[1]
v5 = root.parent / 'HOP3D原文对照_v5'
v4 = root.parent / '按七问与会议主题修订_v4'
text = (v5 / 'main.tex').read_text(encoding='utf-8')
previous = (v4 / 'main.tex').read_text(encoding='utf-8')
assert hashlib.sha256(text.encode()).hexdigest() == 'a5c7d4dd54568ef84e66ebd920c998addc45b57797e7aeccf9bfc7f23a823403'
assert hashlib.sha256(previous.encode()).hexdigest() == 'c89b321aa78b10eecefe98271b850e3dd8c09dbf754b53e7f385e4e78ed17a23'

def once(old, new):
    global text
    assert text.count(old) == 1, old[:100]
    text = text.replace(old, new, 1)

def paragraph(prefix, new):
    global text
    rows = text.split('\n')
    found = [i for i, row in enumerate(rows) if row.startswith(prefix)]
    assert len(found) == 1, prefix
    rows[found[0]] = new
    text = '\n'.join(rows)

def old_line(prefix):
    rows = [line for line in previous.splitlines() if line.startswith(prefix)]
    assert len(rows) == 1, prefix
    return rows[0]

def figure(source, label):
    at = source.index('\\label{' + label + '}')
    start = source.rfind(r'\begin{figure*}', 0, at)
    end = source.index(r'\end{figure*}', at) + len(r'\end{figure*}')
    return source[start:end]

once(' The readout connects human-provided evidence',
     ' A second reproduced source gains up to 4.847 HM points. The readout connects human-provided evidence')
once('Mean HM improves in all four dataset--shot comparisons.',
     'Mean HM improves in all eight source-by-setting comparisons.')
paragraph('\\caption{Unified comparison.', r'''\caption{Unified comparison. B/N/A are base/novel/all-class mean IoU (\%). Literature rows, including HOP3D, use published results~\cite{gfsvl,hop3d}. Our frozen-source rows use reproduced checkpoints and matched source/readout evaluations, averaging five support registrations and two inference seeds before optional reconstruction. Shading marks readouts; bold marks maxima excluding full supervision.}''')
# Preserve the original-paper HOP3D row separately from our paired experiment.
paper_row = next(line for line in text.splitlines() if line.startswith(r'HOP3D~\cite{hop3d} &'))
once(paper_row, paper_row.replace(r'\textbf{31.80}', '31.80'))
source_row = old_line('HOP3D (our repro.) &').replace('HOP3D (our repro.)', 'HOP3D (our source)')
readout_row = old_line(r'\rowcolor{readoutrow}HOP3D + readout &')
header = r'\multicolumn{17}{l}{\emph{Our frozen-source paired evaluation}} \\'
once(header, header + '\n' + source_row + '\n' + readout_row)
current_dual = next(line for line in text.splitlines() if line.startswith(r'\rowcolor{readoutrow}Dual teacher + readout &'))
once(current_dual, old_line(r'\rowcolor{readoutrow}Dual teacher + readout &'))
once(r'\textbf{Frozen source and implementation.}', r'\textbf{Frozen sources and implementation.}')
paragraph('Our main source is the dual-teacher', r'''Our frozen sources are a HOP3D~\cite{hop3d} reproduction and a dual-teacher student~\cite{du2026}, using PTv3~\cite{ptv3}, color--normal inputs, and 256-dimensional features. The published HOP3D row is a literature reference; our source/readout rows use locally reproduced checkpoints. Dual-teacher calibration uses complete support-scene labels and audits high-noise ScanNet200 classes using training annotations; HOP3D retains its native supervision. Readout supports follow each registration's annotation scope. Inference uses 0.02-m voxels, full-coverage spherical crops capped at 102,400 points, and visit-averaged probabilities and features. ScanNet++ adds 0.01-m presampling with an original-point inverse map. We use one A800, Python 3.8.20, PyTorch 2.1.0+cu118, and NumPy 1.24.3. Ridge fitting and calibration use double precision; query inference disables automatic mixed precision and TF32.''')
paragraph('Table~\\ref{tab:main} compares', r'''Table~\ref{tab:main} combines published benchmarks with our frozen-source paired experiments. The HOP3D readout gains 0.600/0.817 HM points on ScanNet200 and 2.552/4.847 on ScanNet++ for one/five shot. Dual-teacher gains are 0.399/0.722 and 2.549/4.794 points, respectively. On ScanNet++ five-shot, the adapted HOP3D and dual-teacher sources reach 39.186 and 39.167 HM. Both training sources therefore support further decision improvement from the existing annotations.''')
paragraph('On ScanNet++ five-shot, novel IoU', r'''On ScanNet++ five-shot, HOP3D's novel and base IoU increase by 4.366 and 2.767 points; dual-teacher gains are 4.323 and 2.628. Both class groups improve in one-shot as well. Novel IoU rises in all four source--shot combinations on ScanNet200. The dual-teacher five-shot readout attains 35.42 novel and 68.53 base IoU, raising joint HM by 0.722. Fusion coordinates support evidence with trained category knowledge.''')
once(figure(text, 'fig:gains'), figure(previous, 'fig:gains'))
paragraph('Figure~\\ref{fig:gains} reports', old_line('Figure~\\ref{fig:gains} shows'))
once('yield gains in all four dataset--shot mean comparisons, reaching 4.794 HM points',
     'yield gains in all eight source-by-setting mean comparisons, reaching 4.847 HM points')
assert text.count(r'HOP3D~\cite{hop3d} &') == 1
assert text.count('HOP3D (our source) &') == 1
assert text.count(r'\rowcolor{readoutrow}HOP3D + readout &') == 1
assert '39 of 40' in text and '4.847' in text
assert text.count(r'\bibitem{') == 20 and text.count(r'\begin{figure*}') == 3
with (root / 'main.tex').open('x', encoding='utf-8', newline='\n') as stream:
    stream.write(text)
for name in ('fig1.png', 'qualitative.png'):
    assert not (root / name).exists()
    shutil.copyfile(v5 / name, root / name)
# Use the existing loopback transfer utility with a new, isolated output root.
with (root / 'tools/transfer.py').open('x', encoding='utf-8', newline='\n') as stream:
    stream.write((v5 / 'tools/transfer.py').read_text(encoding='utf-8'))
print('bytes', len(text.encode()), 'sha256', hashlib.sha256(text.encode()).hexdigest())
print('HOP3D reported + our source + our source/readout: all retained')
