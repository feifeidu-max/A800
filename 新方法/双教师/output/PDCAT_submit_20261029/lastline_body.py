import pymupdf
import sys

pdf = sys.argv[1] if len(sys.argv) > 1 else 'du_pdcat_v6.pdf'
doc = pymupdf.open(pdf)

COL_W = 345.9
THRESH = 0.70 * COL_W

for pno, page in enumerate(doc, 1):
    for b in page.get_text('dict')['blocks']:
        if b['type'] != 0:
            continue
        lines = [l for l in b['lines'] if ''.join(s['text'] for s in l['spans']).strip()]
        if len(lines) < 2:
            continue
        last = lines[-1]
        w = last['bbox'][2] - last['bbox'][0]
        size = round(last['spans'][0]['size'], 1)
        if size != 10.0 or w >= THRESH:
            continue
        text = ''.join(s['text'] for s in last['spans']).strip()
        first = ''.join(s['text'] for s in lines[0]['spans']).strip()
        print(f'p{pno:>2} {100*w/COL_W:>3.0f}% | LAST: {text}')
        print(f'      FIRST: {first[:90]}')
