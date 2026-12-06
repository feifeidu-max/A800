from pathlib import Path
import json
import re
import hashlib
import pymupdf

PDF = Path('C:/Ai/a800/新方法/双教师/output/PDCAT_camera_ready/recheck_20261109/du_pdcat_final_v59.pdf')
doc = pymupdf.open(PDF)
MM = 72 / 25.4
text = ' '.join(' '.join(p.get_text() for p in doc).split())

sizes = sorted({tuple(round(v, 1) for v in (p.rect.width, p.rect.height)) for p in doc})
fonts = {}
for i in range(len(doc)):
    for f in doc.get_page_fonts(i):
        fonts[f[3]] = f[2]
imgs = []
for i, pg in enumerate(doc, 1):
    for im in pg.get_images(full=True):
        info = doc.extract_image(im[0])
        for rc in pg.get_image_rects(im[0]):
            if rc.width > 1:
                imgs.append(round(min(info['width'] / (rc.width / 72), info['height'] / (rc.height / 72))))

widths = []
for pg in doc:
    xs = [sp['bbox'] for b in pg.get_text('dict')['blocks'] if b['type'] == 0
          for ln in b.get('lines', []) for sp in ln['spans'] if sp['text'].strip()]
    if xs:
        widths.append((min(b[0] for b in xs) / MM, max(b[2] for b in xs) / MM))

report = {
    'file': PDF.name,
    'bytes': PDF.stat().st_size,
    'sha256': hashlib.sha256(PDF.read_bytes()).hexdigest(),
    'pages': len(doc),
    'page_sizes_pt': sizes,
    'fonts_all_embedded': all(t in ('Type1', 'Type0', 'TrueType') for t in fonts.values()),
    'font_types': sorted(set(fonts.values())),
    'n_fonts': len(fonts),
    'text_left_mm': round(min(w[0] for w in widths), 2),
    'text_right_mm': round(max(w[1] for w in widths), 2),
    'text_width_mm': round(max(w[1] for w in widths) - min(w[0] for w in widths), 2),
    'min_image_dpi': min(imgs) if imgs else None,
    'metadata_title': doc.metadata.get('title', '')[:60],
    'metadata_author': doc.metadata.get('author', ''),
}
checks = {
    'caption_same_protocol': 'reproduced under the same protocol' in text,
    'no_51_8': '51.8' not in text,
    'no_1_93': '1.93' not in text,
    'no_66_8': '66.8' not in text,
    'no_does_not': 'does not' not in text,
    'paired_block': 'Paired HM Differences' in text,
    'table3_counts': '4,117,620' in text and '174,350,109' in text,
    'efficiency_scope': 'efficiency reported here concerns the student stage' in text,
    'annotation_scope': 'annotated training set' in text and 'scene-level annotations' in text,
    'no_unresolved_refs': '??' not in text,
}
print(json.dumps({**report, 'content_checks': checks}, ensure_ascii=False, indent=1))
