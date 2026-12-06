import pymupdf, re, collections

P = "output/audit_20260921/du_v575.pdf"
doc = pymupdf.open(P)
PT2MM = 25.4 / 72

print("=" * 88)
print("一、字体详查")
print("=" * 88)
seen = {}
for pno, page in enumerate(doc, 1):
    for f in page.get_fonts(full=True):
        xref, ext, typ, basefont, name, enc = f[0], f[1], f[2], f[3], f[4], f[5]
        if basefont not in seen:
            seen[basefont] = {"ext": ext, "type": typ, "xref": xref, "pages": [pno], "enc": enc}
        else:
            seen[basefont]["pages"].append(pno)

for bf, v in sorted(seen.items()):
    # 检查该 xref 是否真有嵌入字体文件
    emb = "(?)"
    try:
        info = doc.extract_font(v["xref"])
        emb = "embedded(%s, %d bytes)" % (info[1], len(info[3]) if info[3] else 0) if info and info[3] else "NOT embedded"
    except Exception as e:
        emb = "extract_fail: %s" % str(e)[:40]
    subset = "subset" if re.match(r"^[A-Z]{6}\+", bf) else "NO-SUBSET-PREFIX"
    print("  %-42s type=%-7s %-22s %s" % (bf, v["type"], subset, emb))

print("\n=== 用 pikepdf/pymupdf 检查所有字体是否嵌入 ===")
try:
    import pikepdf
    pdf = pikepdf.open(P)
    bad = []
    for name, obj in pdf.objects_of_type(pikepdf.Dictionary):
        pass
    # 遍历所有页面资源的 Font
    fonts_seen = set()
    for page in pdf.pages:
        res = page.get("/Resources", None)
        if res is None: continue
        fonts = res.get("/Font", None)
        if fonts is None: continue
        for k, v in fonts.items():
            bf = str(v.get("/BaseFont", "?"))
            if bf in fonts_seen: continue
            fonts_seen.add(bf)
            df = v.get("/DescendantFonts", None)
            fd = None
            if df is not None and len(df) > 0:
                fd = df[0].get("/FontDescriptor", None)
            else:
                fd = v.get("/FontDescriptor", None)
            embedded = False
            if fd is not None:
                for key in ("/FontFile", "/FontFile2", "/FontFile3"):
                    if key in fd:
                        embedded = True
            bad.append((bf, embedded, str(v.get("/Subtype"))))
    print("  共 %d 个字体对象：" % len(bad))
    for bf, emb, st in sorted(bad):
        print("    %-46s subtype=%-12s embedded=%s %s" % (bf, st, emb, "✅" if emb else "❌"))
except ImportError:
    print("  (pikepdf 未安装，跳过)")

print()
print("=" * 88)
print("二、摘要高度精确测量")
print("=" * 88)
page = doc[0]
# 找 ABSTRACT 标题 与 Index Terms 行的 y
y_abs_head = y_kw = None
for blk in page.get_text("dict")["blocks"]:
    if blk.get("type") != 0: continue
    for line in blk["lines"]:
        for sp in line["spans"]:
            t = sp["text"].strip()
            if t.upper() == "ABSTRACT" and y_abs_head is None and sp["bbox"][1] < 400:
                y_abs_head = sp["bbox"][1]
            if t.startswith("Index Terms") and y_kw is None:
                y_kw = sp["bbox"][3]
print("  ABSTRACT 标题 top y = %.1f pt (%.1f mm)" % (y_abs_head, y_abs_head * PT2MM))
print("  Index Terms 行 bottom y = %.1f pt (%.1f mm)" % (y_kw, y_kw * PT2MM))
print("  → 摘要块高度 = %.1f mm  (Kit 限 80mm)" % ((y_kw - y_abs_head) * PT2MM))

# 标题区（首页顶部）到摘要的距离
y_title_top = min(sp["bbox"][1] for blk in page.get_text("dict")["blocks"] if blk.get("type") == 0
                  for line in blk["lines"] for sp in line["spans"] if sp["text"].strip())
print("  标题最上墨迹 y = %.1f mm（Kit 要求首页标题起于 35mm）" % (y_title_top * PT2MM))
