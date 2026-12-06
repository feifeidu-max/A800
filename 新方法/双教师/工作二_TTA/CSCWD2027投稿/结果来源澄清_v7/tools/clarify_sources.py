"""Clarify published, historical, and current paired HOP3D result provenance."""
import hashlib
import shutil
from pathlib import Path

root = Path(__file__).resolve().parents[1]
previous = root.parent / '恢复HOP3D推理模块_v6'
text = (previous / 'main.tex').read_text(encoding='utf-8')
assert hashlib.sha256(text.encode()).hexdigest() == 'af111d18d773f120922b1e2317e46536e10d660b6cfdf7267c0a64b1af7d6d2b'
original = text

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

paragraph('\\caption{Unified comparison.', r'''\caption{Unified comparison. B/N/A are base/novel/all-class mean IoU (\%). HOP3D reports original-paper results~\cite{hop3d}; ``our source'' is our frozen reproduction; ``+ readout'' adds our module to that source. Paired rows average five registrations and two inference seeds before reconstruction. Shading marks readouts; bold marks maxima excluding full supervision.}''')
once(' The published HOP3D row is a literature reference; our source/readout rows use locally reproduced checkpoints.', '')
provenance = r'''\textbf{Result provenance.}
The literature HOP3D row reports the original authors' scores~\cite{hop3d}. HOP3D (our source) evaluates our previously trained reproduced checkpoints with the readout disabled; HOP3D + readout enables our module on those same checkpoints and query forward passes. The earlier reproduction~\cite{du2026} reported 44.56 HM on ScanNet200 five-shot; the present paired control yields 44.578 under the aggregation below. These are separate evaluation records of existing checkpoints, without source retraining. Readout gains use the present matched control.

'''
once(r'\textbf{Paired evaluation.}', provenance + r'\textbf{Paired evaluation.}')
paragraph('Each run computes B, N, A, and HM', r'''Each run computes B, N, A, and HM from the full-validation confusion matrix, excluding ignored labels and assigning zero IoU to zero-union classes. We average inference seeds 20261106/20261107 within each registration, then average five registrations. Paired $\Delta$HM uses matched unrounded metrics. An independent evaluator reads query labels after prediction.''')
paragraph('\\caption{Support-guided readout in two stages.', r'''\caption{Two-stage support-guided readout. \textbf{Support setup:} frozen features and class--scene weights define ridge fitting; held-out supports choose regularization, temperature, and fusion, followed by all-support refitting. \textbf{Query inference:} calibrated readout and source-head probabilities are fused. Shared parameters $\mathbf W$, $T$, and $\alpha$ connect the stages.}''')
assert text.count('HOP3D (our source) &') == 1
assert text.count(r'\rowcolor{readoutrow}HOP3D + readout &') == 1
assert text.count(r'HOP3D~\cite{hop3d} &') == 1
assert text.count(r'\bibitem{') == 20 and '39 of 40' in text
# All table bodies and the paired-gain plot are unchanged.
for label in ('tab:main', 'tab:ablation', 'tab:capacity', 'tab:reconstruction'):
    def table_body(source):
        at = source.index('\\label{' + label + '}')
        start = source.index(r'\begin{tabular*}', at)
        end = source.index(r'\end{tabular*}', start) + len(r'\end{tabular*}')
        return source[start:end]
    assert table_body(text) == table_body(original), label
with (root / 'main.tex').open('x', encoding='utf-8', newline='\n') as stream:
    stream.write(text)
for name in ('fig1.png', 'qualitative.png'):
    assert not (root / name).exists()
    shutil.copyfile(previous / name, root / name)
with (root / 'tools/transfer.py').open('x', encoding='utf-8', newline='\n') as stream:
    stream.write((previous / 'tools/transfer.py').read_text(encoding='utf-8'))
print('words before/after', len(original.split()), len(text.split()))
print('bytes', len(text.encode()), 'sha256', hashlib.sha256(text.encode()).hexdigest())
print('All benchmark and ablation table bodies are byte-identical to the retained version.')
