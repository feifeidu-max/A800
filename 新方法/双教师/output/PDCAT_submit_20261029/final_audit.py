import pymupdf
import pikepdf
import re
import sys
import collections

pdf = sys.argv[1] if len(sys.argv) > 1 else 'du_pdcat_v15.pdf'
doc = pymupdf.open(pdf)
COL_W = 345.9
LEFT = 133.05
RIGHT = LEFT + COL_W

print('== basic ==')
print('pages', doc.page_count)
r = doc[0].rect
print('page_size_mm', round(r.width / 72 * 25.4, 1), round(r.height / 72 * 25.4, 1))

text = '\n'.join(p.get_text() for p in doc)

print('== structure ==')
for kw in ['Abstract', 'Keywords', 'Introduction', 'Problem Definition', 'Methodology',
           'Experiments', 'Conclusion', 'Acknowledgment', 'Disclosure of Interests',
           'References', 'Appendix']:
    print(f'{kw}:', text.count(kw))

print('== unresolved refs ==')
print('??', text.count('??'), '[?]', text.count('[?]'), 'undefined', text.count('undefined'))

print('== abstract words ==')
m = re.search(r'Abstract\.?\s*(.*?)\s*Keywords', text, re.S)
print(len(m.group(1).split()) if m else 'not parsed')

print('== margins / overflow ==')
maxx, minx = 0, 999
for p in doc:
    for b in p.get_text('dict')['blocks']:
        if b['type'] != 0:
            continue
        for l in b['lines']:
            if l['bbox'][1] < 55:
                continue
            maxx = max(maxx, l['bbox'][2])
            minx = min(minx, l['bbox'][0])
print('min_x0', round(minx, 1), 'max_x1', round(maxx, 1), 'right_limit', round(RIGHT, 1))
print('overflow_pt', round(max(0, maxx - RIGHT), 1))

print('== equations ==')
nums = re.findall(r'\((\d{1,2})\)\s*$', text, re.M)
print('eq_numbers_found', nums[:15])

print('== references ==')
i = text.rfind('References')
refs = text[i:]
items = re.findall(r'^\s*(\d{1,2})\.\s', refs, re.M)
print('ref_items', len(items), 'first', items[:3], 'last', items[-3:])
# citation numbers in body
body = text[:i]
cites = re.findall(r'\[(\d{1,2}(?:[,\-–]\d{1,2})*)\]', body)
nums = set()
for c in cites:
    for part in c.split(','):
        if '-' in part or '–' in part:
            a, b = re.split(r'[-–]', part)
            nums.update(range(int(a), int(b) + 1))
        else:
            nums.add(int(part))
print('max_cited', max(nums), 'count_cited', len(nums))

print('== fonts / colors ==')
pdfp = pikepdf.open(pdf)
missing = []
fonts = set()
for page in pdfp.pages:
    for k, v in page.get('/Resources', {}).get('/Font', {}).items():
        base = str(v.get('/BaseFont', '?'))
        fonts.add(base)
        desc = v.get('/FontDescriptor')
        emb = False
        if desc is not None:
            emb = any(f in desc for f in ('/FontFile', '/FontFile2', '/FontFile3'))
        elif v.get('/Subtype') == '/Type0':
            df = v.get('/DescendantFonts')
            if df:
                dd = df[0].get('/FontDescriptor')
                if dd is not None:
                    emb = any(f in dd for f in ('/FontFile', '/FontFile2', '/FontFile3'))
        if not emb:
            missing.append(base)
print('fonts', len(fonts), 'not_embedded', sorted(set(missing)))

ct = collections.Counter()
for pno, p in enumerate(doc, 1):
    for b in p.get_text('dict')['blocks']:
        if b['type'] != 0:
            continue
        for l in b['lines']:
            for s in l['spans']:
                if s['color'] != 0:
                    ct[(pno, hex(s['color']))] += 1
print('colored_text', dict(ct))

print('== images dpi ==')
for pno, p in enumerate(doc, 1):
    for img in p.get_images(full=True):
        for rect in p.get_image_rects(img[0]):
            dpi = img[2] / (rect.width / 72) if rect.width else 0
            print(f'p{pno} {img[2]}x{img[3]} {rect.width/28.35:.2f}cm {dpi:.0f}dpi')
