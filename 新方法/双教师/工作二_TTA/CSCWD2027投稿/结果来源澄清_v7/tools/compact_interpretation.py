"""Keep the provenance explanation intact and shorten repeated interpretation."""
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
path = root / 'main.tex'
text = path.read_text(encoding='utf-8')
assert hashlib.sha256(text.encode()).hexdigest() == 'c98602044f5742ad6872985e5c908c6e5e0b0e9457ab9deb7f2ac093cbeaf42a'
before = len(text.split())

def paragraph(prefix, new):
    global text
    rows = text.split('\n')
    found = [i for i, row in enumerate(rows) if row.startswith(prefix)]
    assert len(found) == 1, prefix
    rows[found[0]] = new
    text = '\n'.join(rows)

paragraph('\\caption{Paired HM gain across', r'''\caption{Paired HM gains. Dots represent source--registration pairs averaged over two inference seeds; segments and labels give five-registration means. Both datasets share a scale. All eight means improve, with positive gains in 39 of 40 pairs.}''')
paragraph('Figure~\\ref{fig:qualitative} compares saved', r'''Figure~\ref{fig:qualitative} compares HOP3D and readout predictions (five-shot registration 1; inference seed 20261106). The whiteboard/sink crops are ScanNet++ \texttt{21d970d8de} and \texttt{3864514494}; office chairs are ScanNet200 \texttt{scene0575\_02}. Target-class IoU rises from 44.70 to 88.51, 6.29 to 62.71, and 4.38 to 84.86 using all original crop points. Geometry, cameras, crops, and colors are fixed.''')
paragraph('Table~\\ref{tab:capacity} compares separately', r'''Table~\ref{tab:capacity} compares separately selected readouts. L2 normalization attains 46.492 HM; support-weighted centering plus L2 attains 46.778, improving in two of five registrations. Raw 256-dimensional features attain 46.705 with 14,592 coefficients. The 512-dimensional projection and projection--ReLU variants attain 46.703/46.680 with 29,184 coefficients. Raw features match their performance with half the coefficients.''')
paragraph('Support setup connects human annotations', r'''Support setup connects human annotations to a shared scene model. Class--scene balance structures the evidence, and one readout configuration serves all query scenes. Collaborative systems can retain a common representation and vocabulary while incorporating task-specific decisions. The simultaneous base and novel gains support shared semantic context for indoor inspection, assistive robotics, planning, and interaction.''')
old = 'This support-to-decision workflow provides a compact perception component for collaborative indoor systems: human-labeled examples strengthen shared semantic predictions while the trained representation remains fixed.'
new = 'Human-labeled supports thus strengthen shared indoor perception on a fixed representation.'
assert text.count(old) == 1
text = text.replace(old, new)
assert r'\textbf{Result provenance.}' in text and 'the present paired control yields 44.578' in text
with path.open('w', encoding='utf-8', newline='\n') as stream:
    stream.write(text)
print('words before/after', before, len(text.split()))
print('bytes', len(text.encode()), 'sha256', hashlib.sha256(text.encode()).hexdigest())
