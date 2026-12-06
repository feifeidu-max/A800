import pymupdf, re, collections, os

p = "output/audit_20260921/du_v2.pdf"
doc = pymupdf.open(p)
PT2MM = 25.4 / 72.0
print("pages: %d   bytes: %d (%.2f MiB)" % (doc.page_count, os.path.getsize(p),
                                            os.path.getsize(p) / 1048576))

print("\n=== 第 1 页脚注 ===")
d = doc[0].get_text("dict")
for blk in d["blocks"]:
    if blk.get("type") != 0:
        continue
    for line in blk["lines"]:
        for sp in line["spans"]:
            t = sp["text"].strip()
            if t and sp["size"] < 8.9 and sp["bbox"][1] > 600:
                print("   %5.2fpt y=%6.1f %r" % (sp["size"], sp["bbox"][1], t[:95]))

print("\n=== 第 5 页内容与剩余空间 ===")
page = doc[4]
mid = page.rect.width / 2
v = []
for blk in page.get_text("dict")["blocks"]:
    if blk.get("type") != 0:
        continue
    for line in blk["lines"]:
        for sp in line["spans"]:
            if sp["text"].strip():
                v.append((sp["bbox"][1], sp["bbox"][3], sp["bbox"][0], sp["text"].strip()))
v.sort()
print("   first: %r" % v[0][3])
print("   last : %r  (bottom %.1fpt = %.1fmm)" % (v[-1][3], max(x[1] for x in v), max(x[1] for x in v) * PT2MM))
full5 = page.get_text()
nums = re.findall(r"\[(\d+)\]", full5)
print("   参考文献编号: [%s] ... [%s]   共 %d 个" % (nums[0], nums[-1], len(set(nums))))
free_pt = (254 / PT2MM) - max(x[1] for x in v)
print("   版心下界 254mm 之下可用: %.1f pt = %.2f mm (约 %.1f 行)" % (free_pt, free_pt * PT2MM, free_pt * PT2MM / 3.67))
for kw in ["ACKNOWLEDG", "Acknowledg", "Ethical", "REFERENCES"]:
    print("   第5页出现 %-12s: %d" % (kw, len(re.findall(kw, full5, re.I))))

print("\n=== 第 4 页末尾（技术内容边界）===")
v4 = []
for blk in doc[3].get_text("dict")["blocks"]:
    if blk.get("type") != 0:
        continue
    for line in blk["lines"]:
        for sp in line["spans"]:
            if sp["text"].strip():
                v4.append((sp["bbox"][1], sp["text"].strip()))
v4.sort()
for t in v4[-4:]:
    print("   y=%.1f %r" % (t[0], t[1][:75]))

print("\n=== 全文字号分布 ===")
allc = collections.Counter()
for pg in doc:
    for blk in pg.get_text("dict")["blocks"]:
        if blk.get("type") != 0:
            continue
        for line in blk["lines"]:
            for sp in line["spans"]:
                if sp["text"].strip():
                    allc[round(sp["size"], 2)] += len(sp["text"].strip())
for s, n in allc.most_common(8):
    print("   %6.2f pt = %6.2f TeX pt : %d chars" % (s, s * 72.27 / 72, n))

full = "\n".join(pg.get_text() for pg in doc)
print("\n=== 关键词 ===")
for kw in ["GuangDong", "CPSF", "GZC20251043", "2026A1515010388", "E-mail", "1312943093", "chenyaofo", "calibration [31]", "class balancing"]:
    print("   %-18s: %d" % (kw, len(re.findall(re.escape(kw), full))))
