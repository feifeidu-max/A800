"""Verify restored HOP3D pairs against sealed machine results and cloud source."""
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

import pymupdf

root = Path(__file__).resolve().parents[1]
source = (root / 'main.tex').read_text(encoding='utf-8')
with zipfile.ZipFile(root / 'verification/remote-a1.zip') as archive:
    assert archive.read('main.tex').decode('utf-8').replace('\r\n', '\n') == source
    for name in ('fig1.png', 'qualitative.png'):
        assert archive.read(name) == (root / name).read_bytes()

sealed_path = root.parents[1] / '实验记录/20261123_hop3d_transfer/final_results_a1/reports/final_summary_a1/summary.json'
sealed = json.loads(sealed_path.read_text(encoding='utf-8'))
settings = ('sc200_k1', 'sc200_k5', 'scpp_k1', 'scpp_k5')
fields = ('base_iou', 'novel_iou', 'miou', 'hm')

def values(prefix):
    matches = [line for line in source.splitlines() if line.startswith(prefix)]
    assert len(matches) == 1, prefix
    return re.findall(r'\d+\.\d+', matches[0])

published = values(r'HOP3D~\cite{hop3d} &')
assert published == ['68.45','31.80','39.52','43.42','67.36','34.38','41.32','45.52',
                     '61.72','19.23','36.23','29.32','62.40','23.70','39.18','34.34']
for branch, prefix in [('source', 'HOP3D (our source) &'),
                       ('raw', r'\rowcolor{readoutrow}HOP3D + readout &')]:
    expected = [f'{sealed["main_table"]["values"][setting]["branches"][branch][field]:.2f}'
                for setting in settings for field in fields]
    assert values(prefix) == expected, (branch, values(prefix), expected)
plot = source.split(r'\begin{tikzpicture}', 1)[1].split(r'\end{tikzpicture}', 1)[0]
assert plot.count(r'\fill[gainHOP!70]') == 20 and plot.count(r'\fill[gainDT!70]') == 20
assert '39 of 40' in source and 'all eight' in source
refs = re.findall(r'\\bibitem\{([^}]+)\}', source)
citations = []
for group in re.findall(r'\\cite\{([^}]+)\}', source):
    for key in group.split(','):
        if key not in citations:
            citations.append(key)
assert len(refs) == 20 and refs == citations
pdf_path = root / 'verification/overleaf-a1.pdf'
pdf = pymupdf.open(pdf_path)
assert len(pdf) == 6, len(pdf)
output = root / 'CSCWD2027_HOP3D_readout_restored.pdf'
assert not output.exists()
shutil.copyfile(pdf_path, output)
report = {'project': '6b08f7b548be0fb580a48892',
          'main_bytes': len(source.encode()), 'main_sha256': hashlib.sha256(source.encode()).hexdigest(),
          'cloud_lf_equal': True, 'published_hop3d_retained': True,
          'paired_hop3d_source_and_readout': '16 metrics per row checked against sealed machine results',
          'hop3d_readout_hm': [43.75, 45.39, 33.65, 39.19],
          'hop3d_paired_delta_hm': [sealed['main_table']['values'][setting]['delta']['hm']['mean'] for setting in settings],
          'mean_comparisons': 8, 'positive_registration_pairs': '39/40',
          'references': 20, 'figures': source.count(r'\begin{figure*}'), 'tables': source.count(r'\begin{table'),
          'pages': len(pdf), 'pdf': output.name, 'pdf_bytes': output.stat().st_size,
          'pdf_sha256': hashlib.sha256(output.read_bytes()).hexdigest()}
with (root / 'verification/final_receipt.json').open('x', encoding='utf-8') as stream:
    json.dump(report, stream, ensure_ascii=False, indent=2)
print(json.dumps(report, ensure_ascii=False, indent=2))
