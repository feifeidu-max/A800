"""Replace just the two experimental figure floats in the latest cloud manuscript."""
import argparse
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument('baseline', type=Path)
parser.add_argument('destination', type=Path)
args = parser.parse_args()
with args.baseline.open(encoding='utf-8', newline='') as inp:
    source = inp.read()
new_line = '\r\n' if '\r\n' in source else '\n'

captions = {
    'fig:gains': ('registration_gains.pdf', 'Paired HM gains from enabling the readout on each frozen source. Each dot is a support registration averaged over two inference seeds; lines span the five observed gains, and each panel lists their mean at right. Gains are positive in 39 of 40 source--registration pairs.'),
    'fig:qualitative': ('qualitative_comparison.pdf', 'Five-shot point-cloud crops from our HOP3D reproduction. The readout distinguishes (a) whiteboards from window frames, (b) sinks from shelves, and (c) office chairs from chairs. All four columns share the same crop and camera; target IoU includes valid points occluded in the displayed view.'),
}
for label, (asset, caption) in captions.items():
    marker = r'\label{' + label + '}'
    assert source.count(marker) == 1
    anchor = source.index(marker)
    start = source.rindex(r'\begin{figure*}', 0, anchor)
    end = source.index(r'\end{figure*}', anchor) + len(r'\end{figure*}')
    old = source[start:end]
    assert (r'\begin{tikzpicture}' if label == 'fig:gains' else '{qualitative.png}') in old
    assert old.count(r'\caption{') == old.count(r'\label{') == 1
    new = new_line.join((r'\begin{figure*}[t]', r'\centering',
                         r'\includegraphics[width=\linewidth]{' + asset + '}',
                         r'\caption{' + caption + '}', marker, r'\end{figure*}'))
    source = source[:start] + new + source[end:]
with args.destination.open('x', encoding='utf-8', newline='') as out:
    out.write(source)
print('Replaced only the two experimental figure floats.')
