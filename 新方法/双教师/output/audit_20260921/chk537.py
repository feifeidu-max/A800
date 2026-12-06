import pymupdf, re, os, hashlib, collections

p = "output/audit_20260921/du_v537.pdf"
doc = pymupdf.open(p)
full = "\n".join(pg.get_text() for pg in doc)
PT2MM = 25.4 / 72.0
print("文件: %s" % p)
print("  %d 页   %d 字节 (%.2f MiB)   sha256=%s" % (
    doc.page_count, os.path.getsize(p), os.path.getsize(p) / 1048576,
    hashlib.sha256(open(p, "rb").read()).hexdigest()[:32]))

print("\n每页章节标题:")
for pno, page in enumerate(doc, 1):
    print("  page %d: %s" % (pno, re.findall(r"(?m)^(\d+\.\s+[A-Z][A-Z \-]{3,30})\s*$", page.get_text()) or "-"))

print("\n参考文献:")
nums = sorted(set(int(x) for x in re.findall(r"\[(\d+)\]", doc[-1].get_text())))
print("  第 5 页 %d 条 [%d]..[%d]" % (len(nums), nums[0], nums[-1]))

print("\n资助声明出现位置（检查是否仍重复）:")
n = 0
for pno, page in enumerate(doc, 1):
    for blk in page.get_text("dict")["blocks"]:
        if blk.get("type") != 0:
            continue
        for line in blk["lines"]:
            for sp in line["spans"]:
                if "GuangDong" in sp["text"] or "GZC2025" in sp["text"]:
                    n += 1
                    print("  page %d  %.2fpt  y=%.1f  %r" % (pno, sp["size"], sp["bbox"][1], sp["text"][:66]))
print("  合计 %d 处（2 = 仍重复，1 = 已合并）" % n)

print("\n第 1 页脚注区:")
for blk in doc[0].get_text("dict")["blocks"]:
    if blk.get("type") != 0:
        continue
    for line in blk["lines"]:
        for sp in line["spans"]:
            t = sp["text"].strip()
            if t and sp["size"] < 8.9 and sp["bbox"][1] > 600:
                print("   %5.2fpt y=%6.1f %r" % (sp["size"], sp["bbox"][1], t[:82]))

print("\n边距/版心:")
for pno in range(1, doc.page_count + 1):
    page = doc[pno - 1]
    xs0, ys0, xs1, ys1 = [], [], [], []
    for blk in page.get_text("dict")["blocks"]:
        if blk.get("type") == 0:
            for line in blk["lines"]:
                for sp in line["spans"]:
                    if sp["text"].strip():
                        b = sp["bbox"]
                        xs0.append(b[0]); ys0.append(b[1]); xs1.append(b[2]); ys1.append(b[3])
        else:
            b = blk["bbox"]
            xs0.append(b[0]); ys0.append(b[1]); xs1.append(b[2]); ys1.append(b[3])
    print("  p%d 左%.2f 版心宽%.2f 顶%.2f 底%.2f (mm)" % (
        pno, min(xs0) * PT2MM, (max(xs1) - min(xs0)) * PT2MM, min(ys0) * PT2MM, max(ys1) * PT2MM))

print("\n正文字号:")
c = collections.Counter()
for pg in doc:
    for blk in pg.get_text("dict")["blocks"]:
        if blk.get("type") != 0:
            continue
        for line in blk["lines"]:
            for sp in line["spans"]:
                if sp["text"].strip():
                    c[round(sp["size"], 2)] += len(sp["text"].strip())
for s, k in c.most_common(3):
    print("  %.2f pt = %.2f TeX pt : %d chars" % (s, s * 72.27 / 72, k))
