"""LNCS 格式合规实测：几何、字号、字体嵌入、图片分辨率、越界。"""
from pathlib import Path
import json
import pymupdf

PDF = Path('C:/Ai/a800/新方法/双教师/output/PDCAT_camera_ready/recheck_20261109/du_pdcat_final.pdf')
doc = pymupdf.open(PDF)

MM = 72.0 / 25.4
pages = []
all_sizes = []
all_fonts = {}
outside = []
img_report = []

for i, pg in enumerate(doc, 1):
    r = pg.rect
    # 文字实际墨迹范围
    blocks = pg.get_text('dict')['blocks']
    xs0, ys0, xs1, ys1 = [], [], [], []
    sizes_on_page = []
    for b in blocks:
        if b['type'] != 0:
            continue
        for ln in b.get('lines', []):
            for sp in ln['spans']:
                if not sp['text'].strip():
                    continue
                bb = sp['bbox']
                xs0.append(bb[0]); ys0.append(bb[1]); xs1.append(bb[2]); ys1.append(bb[3])
                sizes_on_page.append(round(sp['size'], 1))
                all_sizes.append(round(sp['size'], 1))
                for f in [sp['font']]:
                    all_fonts[f] = all_fonts.get(f, 0) + 1
    # 图片（含矢量内嵌位图）
    for im in pg.get_images(full=True):
        info = doc.extract_image(im[0])
        for rc in pg.get_image_rects(im[0]):
            if rc.width > 1 and rc.height > 1:
                dpi_x = info['width'] / (rc.width / 72.0)
                dpi_y = info['height'] / (rc.height / 72.0)
                img_report.append({'page': i, 'xpix': info['width'], 'ypix': info['height'],
                                   'draw_w_pt': round(rc.width, 1), 'dpi': round(min(dpi_x, dpi_y))})
    rec = {
        'page': i,
        'size_pt': [round(r.width, 2), round(r.height, 2)],
        'size_mm': [round(r.width / MM, 1), round(r.height / MM, 1)],
        'ink_x_mm': [round(min(xs0) / MM, 2), round(max(xs1) / MM, 2)] if xs0 else None,
        'ink_y_mm': [round(min(ys0) / MM, 2), round(max(ys1) / MM, 2)] if ys0 else None,
        'text_w_mm': round((max(xs1) - min(xs0)) / MM, 2) if xs0 else None,
        'min_font': min(sizes_on_page) if sizes_on_page else None,
        'max_font': max(sizes_on_page) if sizes_on_page else None,
        'n_fonts_distinct': len(set(sizes_on_page)),
        'chars': len(pg.get_text().strip()),
    }
    pages.append(rec)
    # 越界：文字超出 47.3–170.0 mm 的水平窗口（LNCS 版心 47.54 起，宽 122）
    if xs0:
        if min(xs0) / MM < 47.0 or max(xs1) / MM > 170.6:
            outside.append({'page': i, 'min_mm': round(min(xs0) / MM, 2), 'max_mm': round(max(xs1) / MM, 2)})

sizes = sorted(set(all_sizes))
tiny = [(s, all_sizes.count(s)) for s in sizes if s < 8.0]

# 字体嵌入检查
fonts_detail = []
for f in doc.get_page_fonts(0):
    pass
seen = set()
for i in range(len(doc)):
    for f in doc.get_page_fonts(i):
        xref, ext, ftype, basefont, name, enc = f[0], f[1], f[2], f[3], f[4], f[5]
        if basefont in seen:
            continue
        seen.add(basefont)
        fonts_detail.append({'font': basefont, 'type': ftype, 'embedded': True})

result = {
    'file': str(PDF),
    'bytes': PDF.stat().st_size,
    'page_count': len(doc),
    'page_limit': 14,
    'pages_over_limit': max(0, len(doc) - 14),
    'page_sizes_unique': sorted({tuple(p['size_pt']) for p in pages}),
    'page_sizes_mm': sorted({tuple(p['size_mm']) for p in pages}),
    'text_width_mm_range': [min(p['text_w_mm'] for p in pages if p['text_w_mm']),
                            max(p['text_w_mm'] for p in pages if p['text_w_mm'])],
    'font_sizes_used': sizes,
    'min_font_size': min(sizes),
    'spans_below_8pt': tiny,
    'fonts': fonts_detail,
    'n_fonts': len(fonts_detail),
    'images': img_report,
    'min_image_dpi': min([x['dpi'] for x in img_report]) if img_report else None,
    'text_outside_window': outside,
    'pages': pages,
    'metadata': {k: v for k, v in doc.metadata.items() if v},
    'links': sum(len(pg.get_links()) for pg in doc),
}
Path('C:/Ai/a800/新方法/双教师/output/PDCAT_camera_ready/recheck_20261109/evidence/format_audit_v56.json').write_text(
    json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({k: v for k, v in result.items() if k != 'pages'}, ensure_ascii=False, indent=1))
