"""Verify unchanged experimental tables and the clarified result provenance."""
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

import pymupdf

root = Path(__file__).resolve().parents[1]
source = (root / 'main.tex').read_text(encoding='utf-8')
previous = (root.parent / '恢复HOP3D推理模块_v6/main.tex').read_text(encoding='utf-8')
with zipfile.ZipFile(root / 'verification/remote-a2.zip') as archive:
    assert archive.read('main.tex').decode('utf-8').replace('\r\n', '\n') == source
    for name in ('fig1.png', 'qualitative.png'):
        assert archive.read(name) == (root / name).read_bytes()
for label in ('tab:main', 'tab:ablation', 'tab:capacity', 'tab:reconstruction'):
    def body(text):
        at = text.index('\\label{' + label + '}')
        start = text.index(r'\begin{tabular*}', at)
        end = text.index(r'\end{tabular*}', start) + len(r'\end{tabular*}')
        return text[start:end]
    assert body(source) == body(previous), label
for phrase in (r'\textbf{Result provenance.}', 'with the readout disabled',
               'those same checkpoints and query forward passes',
               'reported 44.56 HM on ScanNet200 five-shot',
               'present paired control yields 44.578',
               'without source retraining', 'gains use the present matched control'):
    assert phrase in source, phrase
references = re.findall(r'\\bibitem\{([^}]+)\}', source)
citations = []
for group in re.findall(r'\\cite\{([^}]+)\}', source):
    for key in group.split(','):
        if key not in citations:
            citations.append(key)
assert len(references) == 20 and references == citations
pdf_path = root / 'verification/overleaf-a2.pdf'
pdf = pymupdf.open(pdf_path)
assert len(pdf) == 6, len(pdf)
visible = ' '.join(' '.join(page.get_text().split()) for page in pdf)
assert '44.56' in visible and '44.578' in visible and 'Result provenance.' in visible
output = root / 'CSCWD2027_result_provenance_clarified.pdf'
assert not output.exists()
shutil.copyfile(pdf_path, output)
report = {'project': '6b08f7b548be0fb580a48892',
          'main_bytes': len(source.encode()), 'main_sha256': hashlib.sha256(source.encode()).hexdigest(),
          'cloud_lf_equal': True, 'all_four_table_bodies_unchanged': True,
          'hop3d_published_source_readout_rows': 'All retained',
          'provenance_explanation': 'Original paper, local fixed-checkpoint control, same-source readout, and historical evaluation example',
          'source_retraining': False, 'references': 20, 'pages': len(pdf),
          'figures': source.count(r'\begin{figure*}'), 'tables': source.count(r'\begin{table'),
          'pdf': output.name, 'pdf_bytes': output.stat().st_size,
          'pdf_sha256': hashlib.sha256(output.read_bytes()).hexdigest()}
with (root / 'verification/final_receipt.json').open('x', encoding='utf-8') as stream:
    json.dump(report, stream, ensure_ascii=False, indent=2)
print(json.dumps(report, ensure_ascii=False, indent=2))
