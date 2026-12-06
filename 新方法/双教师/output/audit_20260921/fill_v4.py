import pymupdf, re, os

p = "output/audit_20260921/du_v6.pdf"
doc = pymupdf.open(p)
PT2MM = 25.4 / 72.0
LIMIT = 254.0  # kit image area bottom
print("pages=%d bytes=%d (%.2f MiB)" % (doc.page_count, os.path.getsize(p), os.path.getsize(p) / 1048576))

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
    cols[k].sort()
    bot = max(x[1] for x in cols[k])
    gap = LIMIT - bot * PT2MM
    print("%s col: 底 %.1fpt = %.2fmm | 距版心下界(254mm) 还差 %.2f mm (~%.1f 行)" % (
        k, bot, bot * PT2MM, gap, gap / 3.67))
    print("        首行 %r" % cols[k][0][2][:58])
    print("        末行 %r" % cols[k][-1][2][:58])

t5 = page.get_text()
nums = sorted(set(int(x) for x in re.findall(r"\[(\d+)\]", t5)))
print("\n文献 %d 条 [%d]..[%d]" % (len(nums), nums[0], nums[-1]))
i = t5.find("ACKNOWLEDGMENT")
print("致谢段:\n%s" % re.sub(r"\s+", " ", t5[i:i + 700]))

print("\n=== 每页章节标题 ===")
for pno, pg in enumerate(doc, 1):
    print("  page %d: %s" % (pno, re.findall(r"(?m)^(\d+\.\s+[A-Z][A-Z \-]{3,30})\s*$", pg.get_text())))
