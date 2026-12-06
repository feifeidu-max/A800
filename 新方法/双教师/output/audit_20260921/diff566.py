import pymupdf, re, os, hashlib, difflib, collections, unicodedata

A = ("系统当前已提交 (v559)", "output/audit_20260921/submitted_triple.pdf")
B = ("Overleaf 最新 (v566)",  "output/audit_20260921/du_v566.pdf")

da, db = pymupdf.open(A[1]), pymupdf.open(B[1])
print("=" * 78)
print("%s  ->  %s" % (A[0], B[0]))
print("  %d 页 / %d 字节  ->  %d 页 / %d 字节" % (
    da.page_count, os.path.getsize(A[1]), db.page_count, os.path.getsize(B[1])))

def title_of(doc):
    m = re.search(r"^(.*?)\n\s*(?:Qifei|South China)", doc[0].get_text(), re.S)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""

def abstract_of(doc):
    m = re.search(r"ABSTRACT\s*(.*?)\s*Index Terms", doc[0].get_text(), re.S)
    return m.group(1).strip() if m else ""

def squash(s):
    s = unicodedata.normalize("NFKC", s or "")
    for a, c in [("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2013", "-"), ("\u2014", "-")]:
        s = s.replace(a, c)
    return re.sub(r"[\s\-\u00ad]", "", s)

print("\n" + "=" * 78)
print("★ 标题专项")
print("=" * 78)
ta_, tb_ = title_of(da), title_of(db)
print("  已提交: %s" % ta_)
print("  最新  : %s" % tb_)
print("  >>> 标题是否变化: %s" % ("否（无需改系统标题）✅" if squash(ta_) == squash(tb_) else "是 ❌ 需要同步系统标题"))

print("\n" + "=" * 78)
print("★ 摘要专项")
print("=" * 78)
aa, bb = abstract_of(da), abstract_of(db)
print("  已提交 %d 字符 / %d 词" % (len(aa), len(aa.split())))
print("  最新   %d 字符 / %d 词" % (len(bb), len(bb.split())))
same_abs = squash(aa) == squash(bb)
print("  >>> 摘要是否变化: %s" % ("否（无需改系统摘要）✅" if same_abs else "是 ❌ 需要同步系统摘要"))
if not same_abs:
    sm = difflib.SequenceMatcher(None, squash(aa), squash(bb))
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            print("      %-8s 旧=%r  新=%r" % (tag, squash(aa)[i1:i2], squash(bb)[j1:j2]))

print("\n【逐页文字差异（摘要）】")
ta = [p.get_text() for p in da]; tb = [p.get_text() for p in db]
for i in range(max(len(ta), len(tb))):
    x = ta[i] if i < len(ta) else ""; y = tb[i] if i < len(tb) else ""
    if x == y:
        print("  page %d: 相同" % (i + 1)); continue
    dl = [l for l in difflib.unified_diff(x.splitlines(), y.splitlines(), lineterm="", n=0)
          if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    print("  page %d: %d 行不同" % (i + 1, len(dl)))

def imgs(doc):
    return [hashlib.md5(doc.extract_image(im[0])["image"]).hexdigest()[:12]
            for page in doc for im in page.get_images(full=True)]
print("\n【内嵌图像】%d -> %d 张  内容相同: %s" % (
    len(imgs(da)), len(imgs(db)), set(imgs(da)) == set(imgs(db))))

print("\n【结构】")
for lbl, d in ((A[0], da), (B[0], db)):
    n = sorted(set(int(x) for x in re.findall(r"\[(\d+)\]", d[-1].get_text())))
    heads = [h for pg in d for h in re.findall(r"(?m)^(\d+\.\s+[A-Z][A-Z \-]{3,30})\s*$", pg.get_text())]
    print("  %s: %d 页 | 文献 %d 条" % (lbl, d.page_count, len(n)))
    print("      %s" % heads)

print("\n【数值/关键词计数对比】")
fulla = "\n".join(ta); fullb = "\n".join(tb)
for kw in ["45.98", "44.47", "44.56", "0.55", "GZC20251043", "ScanNet200", "1-shot"]:
    x = len(re.findall(re.escape(kw), fulla)); y = len(re.findall(re.escape(kw), fullb))
    print("  %-14s %3d -> %3d%s" % (kw, x, y, "   <<< 变化" if x != y else ""))

print("\n  sha256 新文件: %s" % hashlib.sha256(open(B[1], 'rb').read()).hexdigest())
