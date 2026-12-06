"""Verify the published HOP3D benchmark row and export the cloud PDF."""
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

import pymupdf

root = Path(__file__).resolve().parents[1]
source = (root / 'main.tex').read_text(encoding='utf-8')
with zipfile.ZipFile(root / 'verification/remote-a3.zip') as archive:
    assert archive.read('main.tex').decode('utf-8').replace('\r\n', '\n') == source
    for name in ('fig1.png', 'qualitative.png'):
        assert archive.read(name) == (root / name).read_bytes()
row = [line for line in source.splitlines() if line.startswith(r'HOP3D~\cite{hop3d} &')]
assert len(row) == 1
values = [float(x) for x in re.findall(r'\d+\.\d+', row[0])]
expected = [68.45, 31.80, 39.52, 43.42, 67.36, 34.38, 41.32, 45.52,
            61.72, 19.23, 36.23, 29.32, 62.40, 23.70, 39.18, 34.34]
assert values == expected, values
for stale in ('44.58', '4.847', 'all eight', '39 of 40', 'HOP3D (our repro.) &'):
    assert stale not in source, stale
plot = source.split(r'\begin{tikzpicture}', 1)[1].split(r'\end{tikzpicture}', 1)[0]
assert 'HOP3D' not in plot and plot.count(r'\fill[gainDT!70]') == 20
references = re.findall(r'\\bibitem\{([^}]+)\}', source)
citations = []
for group in re.findall(r'\\cite\{([^}]+)\}', source):
    for key in group.split(','):
        if key not in citations:
            citations.append(key)
assert len(references) == 20 and citations == references
assert source.count(r'\begin{figure*}') == 3 and source.count(r'\begin{table') == 4
assert 'our locally reproduced HOP3D implementation' in source
pdf_path = root / 'verification/overleaf-a3.pdf'
document = pymupdf.open(pdf_path)
assert len(document) == 6, len(document)
output = root / 'CSCWD2027_HOP3D_published_results.pdf'
assert not output.exists()
shutil.copyfile(pdf_path, output)
report = {'project': '6b08f7b548be0fb580a48892', 'cloud_version': 87,
          'main_bytes': len(source.encode()), 'main_sha256': hashlib.sha256(source.encode()).hexdigest(),
          'cloud_lf_equal': True, 'hop3d_published_row_values': values,
          'hop3d_published_hm': [43.42, 45.52, 29.32, 34.34],
          'main_paired_source': 'dual-teacher', 'mean_comparisons': 4,
          'positive_registration_pairs': '19/20', 'references': 20, 'figures': 3, 'tables': 4,
          'pages': len(document), 'pdf': output.name, 'pdf_bytes': output.stat().st_size,
          'pdf_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
          'auxiliary_evidence': 'Component NLL and qualitative panels retain their actual local reproduction provenance'}
with (root / 'verification/final_receipt.json').open('x', encoding='utf-8') as stream:
    json.dump(report, stream, ensure_ascii=False, indent=2)
print(json.dumps(report, ensure_ascii=False, indent=2))
