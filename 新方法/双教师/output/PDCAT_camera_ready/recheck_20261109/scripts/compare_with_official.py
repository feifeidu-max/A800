"""以官方 samplepaper.pdf 为基准，逐元素比对字号与版心。"""
from pathlib import Path
import json
import pymupdf

BASE = Path('C:/Ai/a800/新方法/双教师/output/PDCAT_camera_ready/recheck_20261109')
OFFICIAL = BASE / 'evidence/lncs_doc/samplepaper.pdf'
OURS = BASE / 'du_pdcat_final_v59.pdf'
MM = 72 / 25.4


def sizes_of(doc, page):
    out = []
    for b in doc[page].get_text('dict')['blocks']:
        if b['type'] != 0:
            continue
        for ln in b.get('lines', []):
            for sp in ln['spans']:
                if sp['text'].strip():
                    out.append((round(sp['size'], 1), sp['text'].strip(), sp['bbox'], sp['font']))
    return out


def probe(doc, label):
    res = {'file': label, 'pages': len(doc)}
    p0 = sizes_of(doc, 0)
    # 标题 = 首页最大字号
    maxs = max(s for s, _, _, _ in p0)
    res['title_size'] = maxs
    res['title_text'] = next(t for s, t, _, _ in p0 if s == maxs)[:45]
    # 其他元素按关键字定位
    def find_size(key):
        for pg in range(min(3, len(doc))):
            for s, t, _, _ in sizes_of(doc, pg):
                if t.startswith(key) or key in t:
                    return s
        return None
    res['author_size'] = find_size('Qifei') or find_size('Alfred')
    res['abstract_size'] = find_size('Abstract')
    res['keywords_size'] = find_size('Keywords')
    res['body_size'] = None
    for s, t, _, _ in p0:
        if len(t) > 60:
            res['body_size'] = s
            break
    # 版心
    xs = [b[0] for _, _, b, _ in p0] + [b[2] for _, _, b, _ in p0]
    res['left_mm'] = round(min(b[0] for _, _, b, _ in p0) / MM, 2)
    res['right_mm'] = round(max(b[2] for _, _, b, _ in p0) / MM, 2)
    res['width_mm'] = round((max(b[2] for _, _, b, _ in p0) - min(b[0] for _, _, b, _ in p0)) / MM, 2)
    res['page_pt'] = [round(doc[0].rect.width, 1), round(doc[0].rect.height, 1)]
    return res


off_doc = pymupdf.open(OFFICIAL)
our_doc = pymupdf.open(OURS)
off = probe(off_doc, 'official samplepaper.pdf')
our = probe(our_doc, 'ours v59')
print(json.dumps({'official': off, 'ours': our}, ensure_ascii=False, indent=1))

# 全页字号分布对照
def hist(doc):
    c = {}
    for pg in range(len(doc)):
        for s, t, _, _ in sizes_of(doc, pg):
            c[s] = c.get(s, 0) + 1
    return dict(sorted(c.items()))

h_o, h_u = hist(off_doc), hist(our_doc)
print('\nfont-size histogram')
print('official:', h_o)
print('ours    :', h_u)

# 章节标题字号
for name, doc in (('official', off_doc), ('ours', our_doc)):
    sec = None
    for pg in range(min(4, len(doc))):
        for s, t, _, _ in sizes_of(doc, pg):
            if t.strip() in ('1 Introduction', 'Introduction') and s > 10:
                sec = (s, t.strip())
                break
        if sec:
            break
    print(name, 'section heading:', sec)
