import pymupdf, re

p = "D:/Users/feifei/Downloads/du (3).pdf"
doc = pymupdf.open(p)
print("=== 'GuangDong' 出现位置 ===")
for pno, page in enumerate(doc, 1):
    hits = page.search_for("GuangDong")
    print("  page %d: %d 处" % (pno, len(hits)))
    for r in hits:
        print("     rect x0=%.1f y0=%.1f x1=%.1f y1=%.1f" % (r.x0, r.y0, r.x1, r.y1))
    for blk in page.get_text("dict")["blocks"]:
        if blk.get("type") != 0:
            continue
        for line in blk["lines"]:
            for sp in line["spans"]:
                if "GuangDong" in sp["text"] or "GZC2025" in sp["text"] or "2026A1515" in sp["text"]:
                    b = sp["bbox"]
                    print("     span %.2fpt x=%.1f y=%.1f %r" % (sp["size"], b[0], b[1], sp["text"][:70]))

print("\n=== 第 1 页脚注区 ===")
for blk in doc[0].get_text("dict")["blocks"]:
    if blk.get("type") != 0:
        continue
    for line in blk["lines"]:
        for sp in line["spans"]:
            t = sp["text"].strip()
            if t and sp["size"] < 8.9 and sp["bbox"][1] > 600:
                print("   %5.2fpt y=%6.1f x=%6.1f %r" % (sp["size"], sp["bbox"][1], sp["bbox"][0], t[:80]))

print("\n=== 文本层是否重复（同页相同 span 计数）===")
import collections
for pno, page in enumerate(doc, 1):
    c = collections.Counter()
    for blk in page.get_text("dict")["blocks"]:
        if blk.get("type") != 0:
            continue
        for line in blk["lines"]:
            for sp in line["spans"]:
                if sp["text"].strip():
                    c[(round(sp["size"], 2), round(sp["bbox"][0], 1), round(sp["bbox"][1], 1), sp["text"])] += 1
    dup = {k: v for k, v in c.items() if v > 1}
    print("  page %d: 重复 span %d 组" % (pno, len(dup)))
    for k, v in list(dup.items())[:3]:
        print("     x%d  %r" % (v, k[3][:60]))
