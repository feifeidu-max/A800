import pymupdf, re, os, collections

p = "output/audit_20260921/du_v8.pdf"
doc = pymupdf.open(p)
PT2MM = 25.4 / 72.0
print("页数 = %d   体积 = %d 字节 (%.2f MiB, 上限 5 MB)" % (
    doc.page_count, os.path.getsize(p), os.path.getsize(p) / 1048576))

print("\n[边距/版心]")
for pno in range(1, 6):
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
    print("  p%d 左 %.2fmm 版心宽 %.2fmm 顶 %.2fmm 底 %.2fmm" % (
        pno, min(xs0) * PT2MM, (max(xs1) - min(xs0)) * PT2MM, min(ys0) * PT2MM, max(ys1) * PT2MM))

print("\n[字号分布（全文）]")
allc = collections.Counter()
for pg in doc:
    for blk in pg.get_text("dict")["blocks"]:
        if blk.get("type") != 0:
            continue
        for line in blk["lines"]:
            for sp in line["spans"]:
                if sp["text"].strip():
                    allc[round(sp["size"], 2)] += len(sp["text"].strip())
for s, n in allc.most_common(6):
    print("  %6.2f pt = %6.2f TeX pt : %d chars" % (s, s * 72.27 / 72, n))

print("\n[结构]")
full = "\n".join(pg.get_text() for pg in doc)
for kw in ["ABSTRACT", "Index Terms", "1. INTRODUCTION", "5. CONCLUSION",
           "6. ACKNOWLEDGMENT", "7. REFERENCES", "GuangDong", "GZC20251043"]:
    print("  %-18s : %d" % (kw, len(re.findall(re.escape(kw), full))))
nums = sorted(set(int(x) for x in re.findall(r"\[(\d+)\]", doc[4].get_text())))
print("  参考文献: %d 条 [%d]..[%d]" % (len(nums), nums[0], nums[-1]))
print("  剩余引用残留(应为0): %d" % len(re.findall(r"\[3[1-5]\]", doc[4].get_text())))
