"""Check the final manuscript against the requested content and export the verified PDF."""
import base64
import hashlib
import io
import json
import re
import shutil
import zipfile
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
source = (ROOT / 'main.tex').read_text(encoding='utf-8')
reference_keys = re.findall(r'\\bibitem\{([^}]+)\}', source)
citation_keys = []
for keys in re.findall(r'\\cite\{([^}]+)\}', source):
    for key in keys.split(','):
        if key not in citation_keys:
            citation_keys.append(key)
assert len(reference_keys) == 20 and reference_keys == citation_keys
contributions = source.split(r'\begin{itemize}', 1)[1].split(r'\end{itemize}', 1)[0]
assert contributions.count(r'\item') == 2
for item in ('Problem Definition', 'Class--Scene-Balanced Ridge', 'Calibrate and Refit',
             'Query Inference: Calibrated Readout and Probability Fusion',
             'Neighborhood Probability Reconstruction', 'Component Ablation',
             'Implications for Collaborative Indoor Perception'):
    assert item in source, item
assert 'CPU' not in source and 'reported HOP3D' not in source
assert 'HOP3D (our repro.) & 69.58 & 31.27 & 39.34 & 43.15' in source
assert 'HOP3D~\\cite{hop3d} & 68.45' not in source
assert all(value in contributions for value in ('0.399/0.722', '2.549/4.794', '2.628', '4.323'))
assert source.count(r'\begin{figure*}') == 3
assert source.count(r'\begin{table') == 4
envelope = json.loads((ROOT / 'verification/history-after.json').read_text(encoding='utf-8'))
with zipfile.ZipFile(io.BytesIO(base64.b64decode(envelope['source_zip_base64']))) as archive:
    assert set(archive.namelist()) == {'main.tex', 'fig1.png', 'qualitative.png'}
    assert archive.read('main.tex').decode('utf-8').replace('\r\n', '\n') == source
    for name in ('fig1.png', 'qualitative.png'):
        assert archive.read(name) == (ROOT / name).read_bytes()
pdf_path = ROOT / 'verification/overleaf-a4.pdf'
document = pymupdf.open(pdf_path)
assert len(document) == 6, len(document)
text = '\n'.join(page.get_text() for page in document)
for value in ('34.111', '34.332', '39.137', '39.343', '0.254', '0.862', '0.410', '0.932'):
    assert value in text, value
final_path = ROOT / 'CSCWD2027_support_guided_revision.pdf'
assert not final_path.exists()
shutil.copyfile(pdf_path, final_path)
report = {
    'project': '6b08f7b548be0fb580a48892',
    'official_scope_url': 'https://cscwd2027.dailyeliteevents.com.au/',
    'official_sessions_url': 'https://cscwd2027.dailyeliteevents.com.au/special-sessions.html',
    'seven_questions_source': '工作二_TTA/论文/论文写作七问_第二工作_20261114.md（正文2026-11-25修订）',
    'main_bytes': len(source.encode()), 'main_sha256': hashlib.sha256(source.encode()).hexdigest(),
    'pdf': final_path.name, 'pdf_bytes': final_path.stat().st_size,
    'pdf_sha256': hashlib.sha256(final_path.read_bytes()).hexdigest(),
    'pages': len(document), 'references': len(reference_keys),
    'contributions': 2, 'figures': 3, 'tables': 4,
    'hop3d_origin': 'Our reproduced checkpoints, re-evaluated with five registrations and two inference seeds',
    'reconstruction_protocol': 'Separate single inference seed 20261106, five registrations',
    'source_numeric_checks': 'PASS', 'citation_order': 'PASS',
    'cloud_lf_equal': True, 'cloud_version': envelope['version'],
}
with (ROOT / 'verification/final_a3_receipt.json').open('x', encoding='utf-8') as stream:
    json.dump(report, stream, ensure_ascii=False, indent=2)
print(json.dumps(report, ensure_ascii=False, indent=2))
