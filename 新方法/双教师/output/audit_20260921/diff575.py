import pymupdf, re, os, hashlib, difflib, unicodedata

A = ("系统当前已提交 (v574)", "output/audit_20260921/submitted_v574.pdf")
B = ("本次修改后 (v575)",     "output/audit_20260921/du_v575.pdf")

da, db = pymupdf.open(A[1]), pymupdf.open(B[1])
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

print("\n★ 标题未变: %s" % ("✅" if squash(title_of(da)) == squash(title_of(db)) else "❌"))
print("★ 摘要未变: %s" % ("✅" if squash(abstract_of(da)) == squash(abstract_of(db)) else "❌"))

print("\n【第 5 页 ACKNOWLEDGMENT 全文】")
t5 = db[4].get_text()
i = t5.find("ACKNOWLEDGMENT"); j = t5.find("7. REFERENCES")
seg = re.sub(r"\s+", " ", t5[i + len("ACKNOWLEDGMENT"):j]).strip() if i >= 0 else "(未找到)"
print("  %s" % seg)
print("\n  字数: %d 词" % len(seg.split()))

print("\n【逐页文字差异】")
ta = [p.get_text() for p in da]; tb = [p.get_text() for p in db]
for i in range(max(len(ta), len(tb))):
    x = ta[i] if i < len(ta) else ""; y = tb[i] if i < len(tb) else ""
    if x == y:
        print("  page %d: 相同" % (i + 1)); continue
    dl = [l for l in difflib.unified_diff(x.splitlines(), y.splitlines(), lineterm="", n=0)
          if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    print("  page %d: %d 行不同" % (i + 1, len(dl)))
    for l in dl[:10]:
        print("      %s" % l[:105])

print("\n【第 5 页两栏填充】")
PT2MM = 25.4 / 72
for lbl, d in ((A[0], da), (B[0], db)):
    pg = d[4]; mid = pg.rect.width / 2
    cols = {"left": [], "right": []}
    for blk in pg.get_text("dict")["blocks"]:
        if blk.get("type") != 0: continue
        for line in blk["lines"]:
            for sp in line["spans"]:
                if sp["text"].strip():
                    b = sp["bbox"]
                    cols["left" if b[0] < mid else "right"].append(b[3])
    print("  %s:" % lbl)
    for k in ("left", "right"):
        if cols[k]:
            bot = max(cols[k]); free = (254 / PT2MM) - bot
            print("     %s 栏底 %.1fmm  剩余 %.2fmm (~%.1f 行)" % (k, bot * PT2MM, free * PT2MM, free * PT2MM / 3.67))

print("\n【结构】")
for lbl, d in ((A[0], da), (B[0], db)):
    n = sorted(set(int(x) for x in re.findall(r"\[(\d+)\]", d[-1].get_text())))
    heads = [h for pg in d for h in re.findall(r"(?m)^(\d+\.\s+[A-Z][A-Z \-]{3,30})\s*$", pg.get_text())]
    print("  %s: %d 页 | 文献 %d 条 | %s" % (lbl, d.page_count, len(n), heads))

print("\n  sha256: %s" % hashlib.sha256(open(B[1], 'rb').read()).hexdigest())
