import pymupdf, re, os, hashlib, difflib, collections, sys

A = ("v540  系统当前已提交", "output/audit_20260921/du_v542.pdf")
B = ("v542  最新 Overleaf",  "output/audit_20260921/du_v542.pdf")

da, db = pymupdf.open(A[1]), pymupdf.open(B[1])
print("=" * 78)
print("%s  ->  %s" % (A[0], B[0]))
print("  %d 页 / %d 字节   ->   %d 页 / %d 字节" % (
    da.page_count, os.path.getsize(A[1]), db.page_count, os.path.getsize(B[1])))

def imgs(doc):
    out = []
    for pno, page in enumerate(doc, 1):
        for im in page.get_images(full=True):
            info = doc.extract_image(im[0])
            out.append((pno, info["width"], info["height"], hashlib.md5(info["image"]).hexdigest()[:12]))
    return out
ia, ib = imgs(da), imgs(db)
print("\n【内嵌图像】%d 张 -> %d 张   内容哈希集合相同: %s" % (
    len(ia), len(ib), set(x[3] for x in ia) == set(x[3] for x in ib)))

def fonts(doc):
    s = set()
    for page in doc:
        for f in page.get_fonts(full=True):
            s.add((f[3], f[2]))
    return s
fa, fb = fonts(da), fonts(db)
print("【字体表】相同: %s  (%d -> %d 项)" % (fa == fb, len(fa), len(fb)))

def sizes(doc):
    c = collections.Counter()
    for pg in doc:
        for blk in pg.get_text("dict")["blocks"]:
            if blk.get("type") != 0: continue
            for line in blk["lines"]:
                for sp in line["spans"]:
                    if sp["text"].strip():
                        c[round(sp["size"], 2)] += len(sp["text"].strip())
    return c
ca, cb = sizes(da), sizes(db)
print("【字号分布】相同: %s" % (ca == cb))
for s in sorted(set(ca) | set(cb)):
    if ca.get(s, 0) != cb.get(s, 0):
        print("    %.2f pt : %d -> %d chars" % (s, ca.get(s, 0), cb.get(s, 0)))

print("\n【逐页文字差异】")
ta = [p.get_text() for p in da]; tb = [p.get_text() for p in db]
n = 0
for i in range(max(len(ta), len(tb))):
    x = ta[i] if i < len(ta) else ""; y = tb[i] if i < len(tb) else ""
    if x == y:
        print("  page %d: 相同" % (i + 1)); continue
    n += 1
    print("  --- page %d 差异 ---" % (i + 1))
    for line in list(difflib.unified_diff(x.splitlines(), y.splitlines(), "v540", "v542", lineterm="", n=2))[2:60]:
        print("     " + line)
if n == 0:
    print("  无差异")

print("\n【章节结构】")
for lbl, d in ((A[0], da), (B[0], db)):
    print("  %s:" % lbl)
    for pno, pg in enumerate(d, 1):
        h = re.findall(r"(?m)^(\d+\.\s+[A-Z][A-Z \-]{3,30})\s*$", pg.get_text())
        if h: print("     p%d %s" % (pno, h))
