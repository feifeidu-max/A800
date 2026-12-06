import pymupdf, re

def find(path, pat, label):
    doc = pymupdf.open(path)
    print("--- %s : /%s/ ---" % (label, pat))
    hits = 0
    for pno, page in enumerate(doc, 1):
        for blk in page.get_text("dict")["blocks"]:
            if blk.get("type") != 0:
                continue
            for line in blk["lines"]:
                for sp in line["spans"]:
                    t = sp["text"].strip()
                    if t and re.search(pat, t):
                        print("   p%d %6.2fpt (%.2f TeX) y=%6.1f  %r" % (
                            pno, sp["size"], sp["size"] * 72.27 / 72, sp["bbox"][1], t[:72]))
                        hits += 1
                        if hits > 14:
                            return
    if not hits:
        print("   （无匹配）")

print("=" * 80)
print("一、图注 / 表注")
print("=" * 80)
find("output/audit_20260921/kit/Template.pdf", r"^Fig\.|^Table", "官方 2027 示例")
print()
find("output/audit_20260921/du_v537.pdf", r"^Fig\.|^Table", "我们的论文 v537")

print()
print("=" * 80)
print("二、表格内容文字（我们：Table 1-3 内部）")
print("=" * 80)
doc = pymupdf.open("output/audit_20260921/du_v537.pdf")
for pno, page in enumerate(doc, 1):
    tbls = page.find_tables()
    if not tbls.tables:
        continue
    for ti, tb in enumerate(tbls.tables, 1):
        r = tb.bbox
        sizes = []
        for blk in page.get_text("dict")["blocks"]:
            if blk.get("type") != 0:
                continue
            for line in blk["lines"]:
                for sp in line["spans"]:
                    b = sp["bbox"]
                    if b[0] >= r[0] - 2 and b[2] <= r[2] + 2 and b[1] >= r[1] - 2 and b[3] <= r[3] + 2:
                        if sp["text"].strip():
                            sizes.append(round(sp["size"], 2))
        if sizes:
            import collections
            c = collections.Counter(sizes)
            print("  page %d 表 %d: 单元格文字字号 %s" % (
                pno, ti, [(s, "%.2f TeX pt" % (s * 72.27 / 72), n) for s, n in c.most_common(3)]))

print()
print("=" * 80)
print("三、我们正文中 < 9pt 的文字究竟在哪里")
print("=" * 80)
for pno, page in enumerate(doc, 1):
    kinds = {"图1区(y<270)": 0, "正文区": 0, "其他": 0}
    for blk in page.get_text("dict")["blocks"]:
        if blk.get("type") != 0:
            continue
        for line in blk["lines"]:
            for sp in line["spans"]:
                t = sp["text"].strip()
                if not t or sp["size"] >= 8.9:
                    continue
                if re.match(r"^[\u0021-\u007e]$", t) or len(t) <= 2:
                    continue  # 上下标符号
                if pno == 2 and sp["bbox"][1] < 270:
                    kinds["图1区(y<270)"] += len(t)
                else:
                    kinds["正文区"] += len(t)
    if sum(kinds.values()):
        print("  page %d: %s" % (pno, {k: v for k, v in kinds.items() if v}))
