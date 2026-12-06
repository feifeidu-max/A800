"""Remove repeated result narration without changing any reported data."""
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
path = root / 'main.tex'
text = path.read_text(encoding='utf-8')
assert hashlib.sha256(text.encode()).hexdigest() == '52cc1f52f05a14df81d31747a53ca6d46aeaba96e450bed1ba37f49e6890c0bf'
with (root / 'verification/main-a2.tex').open('x', encoding='utf-8', newline='\n') as stream:
    stream.write(text)
before = len(text.split())

def paragraph(prefix, new):
    global text
    lines = text.split('\n')
    indices = [i for i, line in enumerate(lines) if line.startswith(prefix)]
    assert len(indices) == 1, prefix
    lines[indices[0]] = new
    text = '\n'.join(lines)

paragraph('Table~\\ref{tab:main} compares', r'''Table~\ref{tab:main} compares published methods with our readout. On ScanNet++, dual-teacher HM rises from 31.580/34.374 to 34.129/39.167 for one/five shot, paired gains of 2.549/4.794 points. On ScanNet200, it reaches 43.637/46.705, gaining 0.399/0.722 points. These paired comparisons measure the benefit of reusing existing annotations after source training.''')
paragraph('On ScanNet++ five-shot, novel IoU', r'''On ScanNet++ five-shot, novel IoU rises from 23.82 to 28.14 and base IoU from 61.81 to 64.44, gains of 4.323/2.628 points. Both groups also improve in one-shot. Novel IoU increases in all four settings; ScanNet200 five-shot attains 35.42 novel and 68.53 base IoU. Fusion coordinates support evidence with trained category knowledge.''')
paragraph('Figure~\\ref{fig:gains} shows', r'''Figure~\ref{fig:gains} reports gains of $0.399\pm0.648$/$0.722\pm0.362$ on ScanNet200 and $2.549\pm1.019$/$4.794\pm0.438$ on ScanNet++ for one/five shot. All five registrations improve in ScanNet200 five-shot and both ScanNet++ settings; four improve in ScanNet200 one-shot. ScanNet++ five-shot gains span 4.127--5.135 points. SD describes registration variation after averaging inference seeds.''')
text = text.replace(' These are repeated evaluations of fixed checkpoints.', '')
with path.open('w', encoding='utf-8', newline='\n') as stream:
    stream.write(text)
print('words before/after', before, len(text.split()))
print('bytes', len(text.encode()), 'sha256', hashlib.sha256(text.encode()).hexdigest())
