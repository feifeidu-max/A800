import pymupdf, re, os, hashlib, difflib, collections

A = ("系统当前已提交 (v546)", "output/audit_20260921/submitted_v546.pdf")
B = ("Overleaf 最新 (v555)",  "output/audit_20260921/du_v555.pdf")

da, db = pymupdf.open(A[1]), pymupdf.open(B[1])
print("=" * 78)
print("%s  ->  %s" % (A[0], B[0]))
print("  %d 页 / %d 字节  ->  %d 页 / %d 字节" % (
    da.page_count, os.path.getsize(A[1]), db.page_count, os.path.getsize(B[1])))

print("\n【章节结构】")
for lbl, d in ((A[0], da), (B[0], db)):
    print("  %s:" % lbl)
    for pno, pg in enumerate(d, 1):
        h = re.findall(r"(?m)^(\d+\.\s+[A-Z][A-Z \-]{3,30})\s*$", pg.get_text())
        if h: print("     p%d %s" % (pno, h))

print("\n【最后一页文献数】")
for lbl, d in ((A[0], da), (B[0], db)):
    n = sorted(set(int(x) for x in re.findall(r"\[(\d+)\]", d[-1].get_text())))
    print("  %s: %d 条 [%d]..[%d]" % (lbl, len(n), n[0], n[-1]))

print("\n【内嵌图像】%d -> %d 张" % (
    sum(len(p.get_images(full=True)) for p in da),
    sum(len(p.get_images(full=True)) for p in db)))

print("\n【第5页两栏填充】")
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

print("\n【逐页文字差异（仅显示差异块摘要）】")
ta = [p.get_text() for p in da]; tb = [p.get_text() for p in db]
for i in range(max(len(ta), len(tb))):
    x = ta[i] if i < len(ta) else ""; y = tb[i] if i < len(tb) else ""
    if x == y:
        print("  page %d: 完全相同" % (i + 1)); continue
    dl = [l for l in difflib.unified_diff(x.splitlines(), y.splitlines(), lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    print("  page %d: %d 行不同" % (i + 1, len(dl)))

print("\n【全文数值关键词检查】")
for kw in ["44.47", "43.12", "45.98", "44.56", "5-shot", "1-shot", "ScanNet200", "ScanNet++"]:
    a = len(re.findall(re.escape(kw), "\n".join(ta)))
    b = len(re.findall(re.escape(kw), "\n".join(tb)))
    flag = "  <<< 变化" if a != b else ""
    print("  %-12s v546=%3d  ->  v555=%3d%s" % (kw, a, b, flag))
