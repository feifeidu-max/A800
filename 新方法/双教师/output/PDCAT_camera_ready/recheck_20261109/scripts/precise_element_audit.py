"""精确到文字原点与各元素字号的逐项复核。"""
from pathlib import Path
import json
import re
from collections import Counter
import pymupdf

BASE = Path('C:/Ai/a800/新方法/双教师/output/PDCAT_camera_ready/recheck_20261109')
MM = 72 / 25.4
OFF = BASE / 'evidence/lncs_doc/samplepaper.pdf'
OUR = BASE / 'du_pdcat_final_v59.pdf'


def spans(doc, pno):
    for b in doc[pno].get_text('dict')['blocks']:
        if b['type'] != 0:
            continue
        for ln in b.get('lines', []):
            for sp in ln['spans']:
                if sp['text'].strip():
                    yield sp


def geometry(doc):
    lefts, rights = [], []
    for pno in range(len(doc)):
        for sp in spans(doc, pno):
            lefts.append(sp['origin'][0])
            rights.append(sp['bbox'][2])
    return {'left_origin_mm': round(min(lefts) / MM, 2), 'right_edge_mm': round(max(rights) / MM, 2)}


def elem(doc, pattern, maxpage=4):
    rx = re.compile(pattern)
    for pno in range(min(maxpage, len(doc))):
        for sp in spans(doc, pno):
            if rx.search(sp['text']):
                return round(sp['size'], 1)
    return None


def mode_size(doc):
    c = Counter()
    for pno in range(len(doc)):
        for sp in spans(doc, pno):
            c[round(sp['size'], 1)] += len(sp['text'])
    return c.most_common(3)


rows = {}
for tag, p in (('official', OFF), ('ours', OUR)):
    d = pymupdf.open(p)
    g = geometry(d)
    rows[tag] = {
        'pages': len(d),
        'page_pt': [round(d[0].rect.width, 1), round(d[0].rect.height, 1)],
        **g,
        'title': max(round(sp['size'], 1) for sp in spans(d, 0)),
        'abstract_kw': elem(d, r'^Abstract\.'),
        'keywords': elem(d, r'Keywords'),
        'section': elem(d, r'^\d+\s+[A-Z][a-z]+'),
        'body_mode': mode_size(d)[0][0],
        'figure_caption': elem(d, r'^Fig\.\s*\d'),
        'table_caption': elem(d, r'^Table\s*\d'),
        'footnote': elem(d, r'(contributed equally|Corresponding author|Please note)'),
        'reference_entry': elem(d, r'^\d+\.\s+[A-Z][a-z]+,\s+[A-Z]'),
        'running_head': elem(d, r'(Du et al\.|Q\. Du)'),
    }

print(json.dumps(rows, ensure_ascii=False, indent=1))
