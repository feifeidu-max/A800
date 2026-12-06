import pymupdf
import sys
from collections import Counter

pdf = sys.argv[1] if len(sys.argv) > 1 else 'du_pdcat_v9.pdf'
doc = pymupdf.open(pdf)
COL_W = 345.9
THRESH = 0.70 * COL_W

for pno, page in enumerate(doc, 1):
    d = page.get_text('dict')
    lines = []
    for b in d['blocks']:
        if b['type'] != 0:
            continue
        for l in b['lines']:
            txt = ''.join(s['text'] for s in l['spans']).strip()
            if not txt:
                continue
            size = round(l['spans'][0]['size'], 1)
            font = l['spans'][0]['font']
            lines.append({'text': txt, 'x0': l['bbox'][0], 'y0': l['bbox'][1],
                          'y1': l['bbox'][3], 'x1': l['bbox'][2], 'size': size,
                          'bold': 'Bold' in font or 'Medi' in font})
    if not lines:
        continue
    lines.sort(key=lambda z: (round(z['y0'], 1), z['x0']))
    left = Counter(round(l['x0']) for l in lines if l['size'] in (9.0, 10.0)).most_common(1)
    body_left = left[0][0] if left else 0

    paras, cur = [], []
    for ln in lines:
        if ln['y0'] < 55 or (ln['size'] == 9.0 and ln['text'].isdigit()):
            continue
        new = False
        if cur:
            prev = cur[-1]
            gap = ln['y0'] - prev['y1']
            if gap > 0.35 * ln['size']:
                new = True
            elif ln['x0'] > body_left + 6:
                new = True
            elif ln['size'] == 10.0 and ln['bold'] and not prev['bold']:
                new = True
        if new and cur:
            paras.append(cur)
            cur = []
        cur.append(ln)
    if cur:
        paras.append(cur)

    for para in paras:
        if len(para) < 2:
            continue
        last = para[-1]
        if last['size'] not in (9.0, 10.0):
            continue
        w = last['x1'] - last['x0']
        if w >= THRESH:
            continue
        print(f'p{pno:>2} {100*w/COL_W:>3.0f}% sz={last["size"]} lines={len(para)} | last="{last["text"][:60]}" | start="{para[0]["text"][:55]}"')
