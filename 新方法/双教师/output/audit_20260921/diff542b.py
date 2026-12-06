import pymupdf, re, os, hashlib, difflib, collections

A = ("v540  系统当前已提交", "output/audit_20260921/du_v540.pdf")
B = ("v542  最新 Overleaf",  "output/audit_20260921/du_v542.pdf")

da, db = pymupdf.open(A[1]), pymupdf.open(B[1])
print("=" * 78)
print("%s  ->  %s" % (A[0], B[0]))
print("  %d 页 / %d 字节   ->   %d 页 / %d 字节" % (
    da.page_count, os.path.getsize(A[1]), db.page_count, os.path.getsize(B[1])))
print("  sha256 A=%s" % hashlib.sha256(open(A[1], 'rb').read()).hexdigest()[:24])
print("  sha256 B=%s" % hashlib.sha256(open(B[1], 'rb').read()).hexdigest()[:24])
print("  两份是否同一文件: %s" % (os.path.getsize(A[1]) == os.path.getsize(B[1]) and
      hashlib.sha256(open(A[1], 'rb').read()).digest() == hashlib.sha256(open(B[1], 'rb').read()).digest()))

def imgs(doc):
    out = []
    for pno, page in enumerate(doc, 1):
        for im in page.get_images(full=True):
            info = doc.extract_image(im[0])
            out.append(hashlib.md5(info["image"]).hexdigest()[:12])
    return out
print("\n【内嵌图像】%d -> %d 张   内容相同: %s" % (
    len(imgs(da)), len(imgs(db)), set(imgs(da)) == set(imgs(db))))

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
        print("  page %d: 相同" % (i + 1)); continue
    nd += 1
    print("  --- page %d 差异 ---" % (i + 1))
    for line in list(difflib.unified_diff(x.splitlines(), y.splitlines(), "v540", "v542", lineterm="", n=2))[2:70]:
        print("     " + line)
if nd == 0:
    print("  逐页文字无差异")

print("\n【最后一页文献编号】")
for lbl, d in ((A[0], da), (B[0], db)):
    n = sorted(set(int(x) for x in re.findall(r"\[(\d+)\]", d[-1].get_text())))
    print("  %s: %d 条 [%d]..[%d]" % (lbl, len(n), n[0], n[-1]))
