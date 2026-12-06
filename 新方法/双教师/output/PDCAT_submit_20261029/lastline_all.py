import pymupdf
import sys

pdf = sys.argv[1] if len(sys.argv) > 1 else 'du_pdcat_v8.pdf'
doc = pymupdf.open(pdf)
COL_W = 345.9
THRESH = 0.70 * COL_W

for pno, page in enumerate(doc, 1):
    for b in page.get_text('dict')['blocks']:
        if b['type'] != 0:
            continue
        lines = [l for l in b['lines'] if ''.join(s['text'] for s in l['spans']).strip()]
        if not lines:
            continue
        last = lines[-1]
        w = last['bbox'][2] - last['bbox'][0]
        size = round(last['spans'][0]['size'], 1)
        text = ''.join(s['text'] for s in last['spans']).strip()
        if size not in (9.0, 10.0):
            continue
        if w >= THRESH:
            continue
        # skip obvious non-paragraph fragments
        if len(lines) == 1 and len(text) < 25:
            continue
        print(f'p{pno:>2} lines={len(lines)} {100*w/COL_W:>3.0f}% sz={size} | {text}')
