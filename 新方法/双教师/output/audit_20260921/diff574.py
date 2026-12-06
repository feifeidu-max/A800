import pymupdf, re, os, hashlib, difflib, collections, unicodedata

A = ("系统当前已提交 (v571)", "output/audit_20260921/submitted_v571.pdf")
B = ("Overleaf 最新 (v574)",  "output/audit_20260921/du_v574.pdf")

da, db = pymupdf.open(A[1]), pymupdf.open(B[1])
print("=" * 78)
print("  %d 页 / %d 字节  ->  %d 页 / %d 字节" % (
    da.page_count, os.path.getsize(A[1]), db.page_count, os.path.getsize(B[1])))

def squash(s):
    s = unicodedata.normalize("NFKC", s or "")
    for a, c in [("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2013", "-"), ("\u2014", "-")]:
        s = s.replace(a, c)
    return re.sub(r"[\s\-\u00ad]", "", s)

def title_of(doc):
    m = re.search(r"^(.*?)\n\s*(?:Qifei|South China)", doc[0].get_text(), re.S)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""

def abstract_of(doc):
    m = re.search(r"ABSTRACT\s*(.*?)\s*Index Terms", doc[0].get_text(), re.S)
    return m.group(1).strip() if m else ""

print("\n★ 标题: %s" % ("未变 ✅" if squash(title_of(da)) == squash(title_of(db)) else "变了 ❌"))
print("★ 摘要: %s" % ("未变 ✅" if squash(abstract_of(da)) == squash(abstract_of(db)) else "变了 ❌"))

print("\n【第 1 页前 8 行】")
for lbl, d in ((A[0], da), (B[0], db)):
    print("  --- %s ---" % lbl)
    for line in d[0].get_text().split("\n")[:8]:
        if line.strip():
            print("     %s" % line.strip())

print("\n【逐页文字差异】")
ta = [p.get_text() for p in da]; tb = [p.get_text() for p in db]
for i in range(max(len(ta), len(tb))):
    x = ta[i] if i < len(ta) else ""; y = tb[i] if i < len(tb) else ""
    if x == y:
        print("  page %d: 相同" % (i + 1)); continue
    dl = [l for l in difflib.unified_diff(x.splitlines(), y.splitlines(), lineterm="", n=0)
          if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    print("  page %d: %d 行不同" % (i + 1, len(dl)))
    for l in dl[:14]:
        print("      %s" % l[:110])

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

fulla = "\n".join(ta); fullb = "\n".join(tb)
print("\n【关键项计数】")
for kw in ["Guangdong", "GZC20251043", "2026A1515010388", "Zhengzhou", "South China",
           "Xiaokang Wang", "ACKNOWLEDGMENT"]:
    x = len(re.findall(re.escape(kw), fulla)); y = len(re.findall(re.escape(kw), fullb))
    print("  %-20s %2d -> %2d%s" % (kw, x, y, "   <<< 变化" if x != y else ""))

print("\n【第 5 页致谢段】")
t5 = db[4].get_text()
i = t5.find("ACKNOWLEDGMENT"); j = t5.find("REFERENCES")
print("  %s" % re.sub(r"\s+", " ", t5[i:j]).strip()[:400] if i >= 0 else "  (未找到)")

print("\n  sha256 新文件: %s" % hashlib.sha256(open(B[1], 'rb').read()).hexdigest())
