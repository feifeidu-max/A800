"""Use HOP3D's published benchmark row and retain the primary paired experiment."""
import hashlib
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT.parent / '按七问与会议主题修订_v4'
text = (PREVIOUS / 'main.tex').read_text(encoding='utf-8')
assert hashlib.sha256(text.encode()).hexdigest() == 'c89b321aa78b10eecefe98271b850e3dd8c09dbf754b53e7f385e4e78ed17a23'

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

once(' A second reproduced source gains up to 4.847 HM points.', '')
once('All eight source-by-setting mean comparisons improve.', 'Mean HM improves in all four dataset--shot comparisons.')
once(r'\textbf{Frozen sources and implementation.}', r'\textbf{Frozen source and implementation.}')
paragraph('The sources are our HOP3D', r'''Our main source is the dual-teacher student~\cite{du2026}, using PTv3~\cite{ptv3}, color--normal inputs, and 256-dimensional features. Its offline teacher calibration uses complete support-scene labels, and high-noise ScanNet200 classes are audited using training annotations. Readout supports follow each registration's annotation scope. Inference uses 0.02-m voxels, full-coverage spherical crops capped at 102,400 points, and visit-averaged probabilities and features. ScanNet++ adds 0.01-m presampling with an original-point inverse map. We use one A800, Python 3.8.20, PyTorch 2.1.0+cu118, and NumPy 1.24.3. Ridge fitting and calibration use double precision; query inference disables automatic mixed precision and TF32. HOP3D's benchmark scores are taken from its paper~\cite{hop3d}. The component and qualitative studies use our locally reproduced HOP3D implementation as an auxiliary frozen evaluation source.''')
paragraph('\\caption{Unified comparison.', r'''\caption{Unified comparison. B/N/A are base/novel/all-class mean IoU (\%). Literature rows, including HOP3D, use published benchmark results~\cite{gfsvl,hop3d}. Our dual-teacher source and readout rows average five support registrations and two inference seeds, before optional reconstruction. Shading marks our readout; bold marks maxima excluding full supervision.}''')
once(r'\emph{Our reproduced sources: paired evaluation}', r'\emph{Our frozen-source paired evaluation}')
# The sixteen benchmark values below were verified against HOP3D Table I.
published = r'HOP3D~\cite{hop3d} & 68.45 & \textbf{31.80} & 39.52 & 43.42 & 67.36 & 34.38 & 41.32 & 45.52 & 61.72 & 19.23 & 36.23 & 29.32 & 62.40 & 23.70 & 39.18 & 34.34 \\'
needle = r'\midrule' + '\n' + r'\multicolumn{17}{l}{\emph{Our frozen-source paired evaluation}}'
once(needle, published + '\n' + needle)
text, n = re.subn(r'^HOP3D \(our repro\.\)[^\n]*\n', '', text, flags=re.M)
assert n == 1
text, n = re.subn(r'^\\rowcolor\{readoutrow\}HOP3D \+ readout[^\n]*\n', '', text, flags=re.M)
assert n == 1
# Restore maxima after removing the auxiliary HOP3D paired rows.
old = next(row for row in text.splitlines() if row.startswith(r'\rowcolor{readoutrow}Dual teacher + readout'))
new = r'\rowcolor{readoutrow}Dual teacher + readout & \textbf{70.12} & 31.68 & \textbf{39.77} & \textbf{43.64} & 68.53 & \textbf{35.42} & \textbf{42.39} & \textbf{46.71} & \textbf{64.83} & \textbf{23.19} & \textbf{39.84} & \textbf{34.13} & \textbf{64.44} & \textbf{28.14} & \textbf{42.66} & \textbf{39.17} \\'
once(old, new)
paragraph('Table~\\ref{tab:main} places', r'''Table~\ref{tab:main} compares published prototype, geometric, and vision-language methods with our support-guided readout. On ScanNet++ five-shot, the readout improves the frozen dual-teacher source from 34.374 to 39.167 HM, a paired gain of 4.794 points. Its one-shot HM rises from 31.580 to 34.129, gaining 2.549 points. On ScanNet200, it reaches 43.637/46.705 HM for one/five shot, improving by 0.399/0.722 points. HOP3D's published HM values are 43.42/45.52 on ScanNet200 and 29.32/34.34 on ScanNet++. Our paired gains quantify the effect of adapting the fixed source with the existing annotations.''')
paragraph('The ScanNet++ five-shot HOP3D', r'''On ScanNet++ five-shot, novel IoU increases from 23.82 to 28.14 and base IoU from 61.81 to 64.44, paired gains of 4.323 and 2.628 points. Both class groups improve in one-shot as well. Novel IoU rises in all four dataset--shot settings. The ScanNet200 five-shot readout attains 35.42 novel IoU and 68.53 base IoU, raising joint HM by 0.722. Probability fusion coordinates the new support evidence with trained category knowledge in a common output vocabulary.''')
# Keep the original dual-teacher registration points; remove the auxiliary series.
start = text.index(r'\begin{tikzpicture}')
end = text.index(r'\end{tikzpicture}', start) + len(r'\end{tikzpicture}')
plot = text[start:end]
lines = []
for line in plot.splitlines():
    if 'definecolor{gainDT}' in line:
        lines.append(r'\definecolor{gainDT}{HTML}{427AA1}')
    elif 'Dual teacher' in line and 'gainHOP' in line:
        lines.append(r'\node[anchor=west,font=\sffamily\fontsize{7}{8}\selectfont] at (193,130) {\textcolor{gainDT}{\rule{10pt}{1.5pt}} Dual-teacher source};')
    elif 'gainHOP' in line:
        continue
    elif 'gainDT' in line:
        line = re.sub(r'\((\d+(?:\.\d+)?),([\d.]+)\)',
                      lambda m: f'({float(m.group(1)) + 17:.4f},{m.group(2)})', line)
        lines.append(line)
    else:
        lines.append(line)
plot = '\n'.join(lines)
assert plot.count(r'\fill[gainDT!70]') == 20 and 'HOP3D' not in plot
text = text[:start] + plot + text[end:]
paragraph('\\caption{Paired HM gain', r'''\caption{Paired HM gain on the frozen dual-teacher source. Each dot is one support registration after averaging two inference seeds; horizontal segments and labels show five-registration means. Both datasets share the same scale. All four means improve, with positive gains in 19 of 20 registrations.}''')
paragraph('Figure~\\ref{fig:gains} shows', r'''Figure~\ref{fig:gains} shows the five registrations separately. The paired gains are $0.399\pm0.648$ and $0.722\pm0.362$ on ScanNet200, and $2.549\pm1.019$ and $4.794\pm0.438$ on ScanNet++ for one/five shot; SD describes registration variation after averaging inference seeds. Five-shot ScanNet200 and both ScanNet++ settings improve in all five registrations, while one-shot ScanNet200 improves in four. On ScanNet++ five-shot, gains range from 4.127 to 5.135 points. The repeated improvements establish that support reuse remains effective across different annotated examples, with the five-shot configuration combining strong mean improvement and a concentrated gain distribution.''')
once('yield gains in all eight source-by-setting mean comparisons, reaching 4.847 HM points',
     'yield gains in all four dataset--shot mean comparisons, reaching 4.794 HM points')
assert '4.847' not in text and '39 of 40' not in text and 'all eight' not in text
assert '44.58' not in text and 'HOP3D (our repro.) &' not in text
assert text.count(r'\bibitem{') == 20
assert text.count(r'\begin{figure*}') == 3 and text.count(r'\begin{table') == 4
with (ROOT / 'main.tex').open('x', encoding='utf-8', newline='\n') as stream:
    stream.write(text)
for name in ('fig1.png', 'qualitative.png'):
    assert not (ROOT / name).exists()
    shutil.copyfile(PREVIOUS / name, ROOT / name)
print('bytes', len(text.encode()), 'sha256', hashlib.sha256(text.encode()).hexdigest())
print('HOP3D published HM: 43.42 / 45.52 / 29.32 / 34.34')
print('Primary paired means: four settings; registration gains: 19/20')
