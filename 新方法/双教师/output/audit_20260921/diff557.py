import pymupdf, re, os, hashlib, difflib, collections, unicodedata

A = ("系统当前已提交 (v555)", "output/audit_20260921/du_v555.pdf")
B = ("Overleaf 最新 (v557)",  "output/audit_20260921/du_v557.pdf")

da, db = pymupdf.open(A[1]), pymupdf.open(B[1])
print("=" * 78)
print("%s  ->  %s" % (A[0], B[0]))
print("  %d 页 / %d 字节  ->  %d 页 / %d 字节" % (
    da.page_count, os.path.getsize(A[1]), db.page_count, os.path.getsize(B[1])))

# ---- 摘要专项 ----
def abstract_of(doc):
    m = re.search(r"ABSTRACT\s*(.*?)\s*Index Terms", doc[0].get_text(), re.S)
    return m.group(1).strip() if m else ""

def squash(s):
    s = unicodedata.normalize("NFKC", s or "")
    for a, c in [("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2013", "-"), ("\u2014", "-")]:
        s = s.replace(a, c)
    return re.sub(r"[\s\-\u00ad]", "", s)

aa, bb = abstract_of(da), abstract_of(db)
print("\n【摘要专项】")
print("  v555 %d 字符 / v557 %d 字符" % (len(aa), len(bb)))
print("  >>> 摘要完全未变: %s" % ("是 ✅" if squash(aa) == squash(bb) else "否 ❌"))
if squash(aa) != squash(bb):
    sm = difflib.SequenceMatcher(None, squash(aa), squash(bb))
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            print("      %-8s v555=%r v557=%r" % (tag, squash(aa)[i1:i2], squash(bb)[j1:j2]))

# ---- 全文差异 ----
print("\n【逐页文字差异】")
ta = [p.get_text() for p in da]; tb = [p.get_text() for p in db]
nd = 0
for i in range(max(len(ta), len(tb))):
    x = ta[i] if i < len(ta) else ""; y = tb[i] if i < len(tb) else ""
    if x == y:
        print("  page %d: 相同" % (i + 1)); continue
    nd += 1
    print("  --- page %d 差异 ---" % (i + 1))
    for line in list(difflib.unified_diff(x.splitlines(), y.splitlines(), "v555", "v557", lineterm="", n=2))[2:40]:
        print("     " + line)
if nd == 0:
    print("  无差异")

# ---- 其他 ----
def imgs(doc):
    return [hashlib.md5(doc.extract_image(im[0])["image"]).hexdigest()[:12]
            for page in doc for im in page.get_images(full=True)]
print("\n【内嵌图像】%d -> %d 张  内容相同: %s" % (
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
print("【字号分布】相同: %s" % (sizes(da) == sizes(db)))

print("\n【结构】")
for lbl, d in ((A[0], da), (B[0], db)):
    n = sorted(set(int(x) for x in re.findall(r"\[(\d+)\]", d[-1].get_text())))
    heads = [h for pg in d for h in re.findall(r"(?m)^(\d+\.\s+[A-Z][A-Z \-]{3,30})\s*$", pg.get_text())]
    print("  %s: %d 页 | 文献 %d 条 | %s" % (lbl, d.page_count, len(n), heads))
