import pymupdf, re, os, collections

p = "output/audit_20260921/du_v3.pdf"
doc = pymupdf.open(p)
PT2MM = 25.4 / 72.0
print("pages=%d  bytes=%d (%.2f MiB)" % (doc.page_count, os.path.getsize(p), os.path.getsize(p) / 1048576))

print("\n=== 每页出现的章节标题 ===")
for pno, page in enumerate(doc, 1):
    txt = page.get_text()
    heads = re.findall(r"(?m)^(\d+\.\s+[A-Z][A-Z \-]{3,30})\s*$", txt)
    print("  page %d: %s" % (pno, heads if heads else "(no numbered section head)"))

print("\n=== 第 4 页末尾 3 行（确认是技术内容）===")
v4 = []
for blk in doc[3].get_text("dict")["blocks"]:
    if blk.get("type") != 0:
        continue
    for line in blk["lines"]:
        for sp in line["spans"]:
            if sp["text"].strip():
                v4.append((sp["bbox"][1], sp["text"].strip()))
v4.sort()
for t in v4[-3:]:
    print("   y=%.1f %r" % (t[0], t[1][:78]))

print("\n=== 第 5 页结构与剩余空间 ===")
page = doc[4]
mid = page.rect.width / 2
cols = {"left": [], "right": []}
for blk in page.get_text("dict")["blocks"]:
    if blk.get("type") != 0:
        continue
    for line in blk["lines"]:
        for sp in line["spans"]:
            if sp["text"].strip():
                b = sp["bbox"]
                cols["left" if b[0] < mid else "right"].append((b[1], b[3], sp["text"].strip()))
for k in ("left", "right"):
    if not cols[k]:
        print("   %s: EMPTY" % k)
        continue
    cols[k].sort()
    bot = max(x[1] for x in cols[k])
    free = (254 / PT2MM) - bot
    print("   %s col: 顶 y=%.1f  底 %.1fpt=%.1fmm  剩余 %.2fmm (~%.1f 行)" % (
        k, cols[k][0][0], bot, bot * PT2MM, free * PT2MM, free * PT2MM / 3.67))
    print("        首行 %r" % cols[k][0][2][:60])
    print("        末行 %r" % cols[k][-1][2][:60])

t5 = page.get_text()
print("\n   致谢文字出现: %d 处" % len(re.findall(r"GuangDong", t5)))
i = t5.find("ACKNOWLEDGMENT")
print("   致谢段: %r" % re.sub(r"\s+", " ", t5[max(0, i - 8):i + 200]) if i >= 0 else "   NOT FOUND")
nums = sorted(set(int(x) for x in re.findall(r"\[(\d+)\]", t5)))
print("   文献编号: %d 条, [%d]..[%d]" % (len(nums), nums[0], nums[-1]) if nums else "   none")

print("\n=== 第 1 页脚注 ===")
for blk in doc[0].get_text("dict")["blocks"]:
    if blk.get("type") != 0:
        continue
    for line in blk["lines"]:
        for sp in line["spans"]:
            t = sp["text"].strip()
            if t and sp["size"] < 8.9 and sp["bbox"][1] > 600:
                print("   %5.2fpt y=%6.1f %r" % (sp["size"], sp["bbox"][1], t[:88]))
