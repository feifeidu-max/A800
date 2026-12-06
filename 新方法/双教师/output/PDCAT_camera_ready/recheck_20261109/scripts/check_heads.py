import pymupdf

d = pymupdf.open('C:/Ai/a800/新方法/双教师/output/PDCAT_camera_ready/recheck_20261109/du_pdcat_final.pdf')
MM = 72 / 25.4

for i in (1, 2, 5, 10, 13):
    pg = d[i - 1]
    lines = []
    for b in pg.get_text('dict')['blocks']:
        if b['type'] != 0:
            continue
        for ln in b.get('lines', []):
            lines.append(''.join(s['text'] for s in ln['spans']).strip())
    print(i, '|', ' / '.join([x for x in lines[:3] if x])[:160])

print('--- ink width per page (mm) ---')
for i, pg in enumerate(d, 1):
    xs = []
    for b in pg.get_text('dict')['blocks']:
        if b['type'] != 0:
            continue
        for ln in b.get('lines', []):
            for sp in ln['spans']:
                if sp['text'].strip():
                    xs.append(sp['bbox'])
    if xs:
        left = min(b[0] for b in xs) / MM
        right = max(b[2] for b in xs) / MM
        print(i, round(left, 2), round(right, 2), 'width', round(right - left, 2))
