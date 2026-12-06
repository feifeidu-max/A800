import pymupdf, re, os, hashlib, difflib, collections

A = ("系统当前已提交 (v546 产物)", "output/audit_20260921/submitted_v546.pdf")
B = ("Overleaf 最新 (v548 产物)",  "output/audit_20260921/du_v548.pdf")

da, db = pymupdf.open(A[1]), pymupdf.open(B[1])
ha = hashlib.sha256(open(A[1], 'rb').read()).hexdigest()
hb = hashlib.sha256(open(B[1], 'rb').read()).hexdigest()
print("=" * 78)
print("%s   vs   %s" % (A[0], B[0]))
print("=" * 78)
print("  %d 页 / %d 字节   |   %d 页 / %d 字节" % (
    da.page_count, os.path.getsize(A[1]), db.page_count, os.path.getsize(B[1])))
print("  sha256 A = %s" % ha)
print("  sha256 B = %s" % hb)
print("  >>> 文件字节完全相同: %s" % (ha == hb))

def imgs(doc):
    out = []
    for page in doc:
        for im in page.get_images(full=True):
            out.append(hashlib.md5(doc.extract_image(im[0])["image"]).hexdigest()[:12])
    return out
ia, ib = imgs(da), imgs(db)
print("\n【内嵌图像】%d -> %d 张   内容集合相同: %s" % (len(ia), len(ib), set(ia) == set(ib)))

def fonts(doc):
    s = set()
    for page in doc:
        for f in page.get_fonts(full=True):
            s.add((f[3], f[2]))
    return s
fa, fb = fonts(da), fonts(db)
print("【字体表】相同: %s  (%d vs %d 项)" % (fa == fb, len(fa), len(fb)))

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
nd = 0
for i in range(max(len(ta), len(tb))):
    x = ta[i] if i < len(ta) else ""; y = tb[i] if i < len(tb) else ""
    if x == y:
        print("  page %d: 完全相同" % (i + 1)); continue
    nd += 1
    print("  --- page %d 有差异 ---" % (i + 1))
    for line in list(difflib.unified_diff(x.splitlines(), y.splitlines(), "已提交", "最新", lineterm="", n=2))[2:60]:
        print("     " + line)
if nd == 0:
    print("  >>> 五页文字逐字相同")

print("\n【结构】")
for lbl, d in ((A[0], da), (B[0], db)):
    n = sorted(set(int(x) for x in re.findall(r"\[(\d+)\]", d[-1].get_text())))
    heads = [re.findall(r"(?m)^(\d+\.\s+[A-Z][A-Z \-]{3,30})\s*$", pg.get_text()) for pg in d]
    print("  %s: %d 页, 文献 %d 条 [%d]..[%d]" % (lbl, d.page_count, len(n), n[0], n[-1]))
    for i, h in enumerate(heads, 1):
        if h: print("      p%d %s" % (i, h))
