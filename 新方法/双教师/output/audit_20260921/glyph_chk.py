import pymupdf, re, pikepdf

P = "output/audit_20260921/du_v575.pdf"

need = set("noise overrides weights (Eq. 7)0.4 for VLM-filled labels in H")
print("需要的字符集（%d 个）: %s" % (len(need), "".join(sorted(need))))

pdf = pikepdf.open(P)
# 收集每个字体的 ToUnicode / 编码字符集
for page in pdf.pages:
    res = page.get("/Resources", None)
    if res is None: continue
    fonts = res.get("/Font", None)
    if fonts is None: continue
    for k, v in fonts.items():
        bf = str(v.get("/BaseFont", "?"))
        if "Times" not in bf: continue
        # 子集前缀里的 glyph 数
        tu = v.get("/ToUnicode", None)
        chars = set()
        if tu is not None:
            try:
                data = tu.read_bytes().decode("latin-1", "ignore")
                chars = set(re.findall(r"<([0-9A-Fa-f]{2,4})>", data))
            except Exception:
                pass
        print("\n  %-46s  ToUnicode 条目=%d" % (bf, len(chars)))
        # 检查是否嵌入
        df = v.get("/DescendantFonts", None)
        fd = None
        if df is not None and len(df) > 0:
            fd = df[0].get("/FontDescriptor", None)
        else:
            fd = v.get("/FontDescriptor", None)
        emb = []
        if fd is not None:
            for key in ("/FontFile", "/FontFile2", "/FontFile3"):
                if key in fd: emb.append(key)
        print("     嵌入: %s   subtype=%s  encoding=%s" % (emb or "无", v.get("/Subtype"), v.get("/Encoding")))
pdf.close()
