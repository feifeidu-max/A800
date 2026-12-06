import pymupdf
import sys

pdf = sys.argv[1] if len(sys.argv) > 1 else 'du_pdcat_v6.pdf'
doc = pymupdf.open(pdf)

COL_W = 345.9  # 12.2 cm in pt
THRESH = 0.70 * COL_W

rows = []
for pno, page in enumerate(doc, 1):
    for b in page.get_text('dict')['blocks']:
        if b['type'] != 0:
            continue
        lines = [l for l in b['lines'] if ''.join(s['text'] for s in l['spans']).strip()]
        if len(lines) < 2:
            continue
        last = lines[-1]
        text = ''.join(s['text'] for s in last['spans']).strip()
        w = last['bbox'][2] - last['bbox'][0]
        size = round(last['spans'][0]['size'], 1)
        first = ''.join(s['text'] for s in lines[0]['spans']).strip()[:50]
        rows.append((pno, round(w, 1), round(100 * w / COL_W), size, text[:40], first))

short = [r for r in rows if r[1] < THRESH]
print(f'total blocks={len(rows)} short_last_lines={len(short)} threshold={THRESH:.1f}pt')
for r in short:
    print(f'p{r[0]:>2} w={r[1]:>6.1f} ({r[2]:>2}%) sz={r[3]:>4} last="{r[4]}" | first="{r[5]}"')
