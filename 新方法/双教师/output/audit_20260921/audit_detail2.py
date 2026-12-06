import pikepdf, pymupdf, re

P = "output/audit_20260921/du_v575.pdf"
PT2MM = 25.4 / 72

print("=" * 88)
print("一、递归查找所有字体对象（含 Form XObject 内部）")
print("=" * 88)
pdf = pikepdf.open(P)
found = {}

def walk_res(res, where):
    if res is None:
        return
    fonts = res.get("/Font", None)
    if fonts is not None:
        for k, v in fonts.items():
            bf = str(v.get("/BaseFont", "?"))
            df = v.get("/DescendantFonts", None)
            fd = None
            if df is not None and len(df) > 0:
                fd = df[0].get("/FontDescriptor", None)
            else:
                fd = v.get("/FontDescriptor", None)
            emb = []
            if fd is not None:
                for key in ("/FontFile", "/FontFile2", "/FontFile3"):
                    if key in fd:
                        emb.append(key)
            found.setdefault(bf, {"emb": emb, "where": set(), "subtype": str(v.get("/Subtype"))})
            found[bf]["where"].add(where)
    xo = res.get("/XObject", None)
    if xo is not None:
        for k, v in xo.items():
            if str(v.get("/Subtype")) == "/Form":
                walk_res(v.get("/Resources", None), where + "/" + str(k))

for i, page in enumerate(pdf.pages, 1):
    walk_res(page.get("/Resources", None), "page%d" % i)

for bf, v in sorted(found.items()):
    st = "✅ 嵌入" if v["emb"] else "❌ 未嵌入"
    print("  %-46s %-9s %s" % (bf, st, sorted(v["where"])[:3]))
pdf.close()

print()
print("=" * 88)
print("二、摘要高度精确测量")
print("=" * 88)
doc = pymupdf.open(P)
page = doc[0]
y_head = y_kw = y_title_top = None
for blk in page.get_text("dict")["blocks"]:
    if blk.get("type") != 0: continue
    for line in blk["lines"]:
        for sp in line["spans"]:
            t = sp["text"].strip()
            if sp["bbox"][1] < 400:
                y_title_top = sp["bbox"][1] if y_title_top is None else min(y_title_top, sp["bbox"][1])
            if t.upper() == "ABSTRACT" and y_head is None and sp["bbox"][1] < 400:
                y_head = sp["bbox"][1]
            if t.startswith("Index Terms") and y_kw is None:
                y_kw = sp["bbox"][3]
print("  标题最上墨迹 y        = %.1f mm  (Kit: 首页标题起于 35mm)" % (y_title_top * PT2MM))
print("  ABSTRACT 标题 top y   = %.1f mm" % (y_head * PT2MM))
print("  Index Terms 行底 y    = %.1f mm" % (y_kw * PT2MM))
print("  → 摘要块高度          = %.1f mm  (Kit 限 80mm)" % ((y_kw - y_head) * PT2MM))
print("  → 标题区底到摘要距离  = %.1f mm  (Kit: about 12mm)" % ((y_head - y_title_top) * PT2MM))

print()
print("=" * 88)
print("三、图/表编号与题注")
print("=" * 88)
for pno, pg in enumerate(doc, 1):
    for blk in pg.get_text("dict")["blocks"]:
        if blk.get("type") != 0: continue
        for line in blk["lines"]:
            for sp in line["spans"]:
                t = sp["text"].strip()
                if re.match(r"^(Fig\.|Table)\s*\d+", t):
                    print("  p%d  %.2f TeX pt  %s" % (pno, sp["size"] * 72.27 / 72, t[:70]))
