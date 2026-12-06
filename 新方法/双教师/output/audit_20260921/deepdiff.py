import pymupdf, re, os, hashlib, difflib, collections

A = ("v536  系统上一版 (du (3).pdf)", "output/audit_20260921/submitted_new.pdf")
B = ("v537  当前生效 (刚上传)",        "output/audit_20260921/du_v537.pdf")

def digest(path):
    doc = pymupdf.open(path)
    imgs = []
    for pno, page in enumerate(doc, 1):
        for im in page.get_images(full=True):
            xref = im[0]
            info = doc.extract_image(xref)
            imgs.append((pno, xref, info["width"], info["height"],
                         hashlib.md5(info["image"]).hexdigest()[:16]))
    fonts = set()
    for page in doc:
        for f in page.get_fonts(full=True):
            fonts.add((f[3], f[2]))
    return doc, sorted(imgs), sorted(fonts)

da, ia, fa = digest(A[1])
db, ib, fb = digest(B[1])

print("=" * 78)
print("%-32s | %-32s" % (A[0], B[0]))
print("=" * 78)
print("%-32s | %-32s" % ("%d 页, %d 字节" % (da.page_count, os.path.getsize(A[1])),
                         "%d 页, %d 字节" % (db.page_count, os.path.getsize(B[1]))))
print("sha256 %s | %s" % (hashlib.sha256(open(A[1], 'rb').read()).hexdigest()[:20],
                          hashlib.sha256(open(B[1], 'rb').read()).hexdigest()[:20]))

print("\n【内嵌图像】")
print("  %s: %d 张" % (A[0].split()[0], len(ia)))
print("  %s: %d 张" % (B[0].split()[0], len(ib)))
sa = set(x[4] for x in ia); sb = set(x[4] for x in ib)
print("  图像内容哈希完全相同: %s" % (sa == sb))
if sa != sb:
    print("   仅在 A: %s" % (sa - sb))
    print("   仅在 B: %s" % (sb - sa))

print("\n【字体表】")
print("  完全相同: %s  (A=%d 项, B=%d 项)" % (fa == fb, len(fa), len(fb)))
if fa != fb:
    print("   仅在 A: %s" % [x[0] for x in set(fa) - set(fb)])
    print("   仅在 B: %s" % [x[0] for x in set(fb) - set(fa)])

print("\n【字号分布】")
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
print("  完全相同: %s" % (ca == cb))
for s in sorted(set(ca) | set(cb)):
    if ca.get(s, 0) != cb.get(s, 0):
        print("    %.2f pt : v536=%d chars  ->  v537=%d chars" % (s, ca.get(s, 0), cb.get(s, 0)))

print("\n【逐页文字差异】")
ta = [p.get_text() for p in da]; tb = [p.get_text() for p in db]
ndiff = 0
for i in range(max(len(ta), len(tb))):
    x = ta[i] if i < len(ta) else ""; y = tb[i] if i < len(tb) else ""
    if x == y:
        continue
    ndiff += 1
    print("  --- page %d 有差异 ---" % (i + 1))
    for line in list(difflib.unified_diff(x.splitlines(), y.splitlines(), "v536", "v537", lineterm="", n=2))[2:30]:
        print("     " + line)
if ndiff == 0:
    print("  无差异")
