import re, pymupdf

src = open("ICASSP2027投稿/ICASSP2027_DualTeacher/main.tex", encoding="utf-8", errors="ignore").read()
doc = pymupdf.open("output/audit_20260921/du_v566.pdf")
full = "\n".join(p.get_text() for p in doc)

print("=== 上传前自检 ===")
nums = sorted(set(int(x) for x in re.findall(r"\[(\d+)\]", doc[-1].get_text())))
print("  页数 %d | 文献 %d 条 [%d]..[%d]" % (doc.page_count, len(nums), nums[0], nums[-1]))
print("  第5页小节 %s" % re.findall(r"(?m)^(\d+\.\s+[A-Z][A-Z \-]{3,30})\s*$", doc[4].get_text()))
print("  XXX/TODO/DRAFT 残留: %d" % sum(len(re.findall(k, full)) for k in ("XXX", "TODO", "DRAFT")))
print("  页码残留: %d" % sum(
    len([1 for blk in pg.get_text("dict")["blocks"] if blk.get("type") == 0
         for ln in blk["lines"] for sp in ln["spans"] if sp["text"].strip() and sp["bbox"][1] > 755])
    for pg in doc))

print("\n=== 本次新增符号的定义核对 ===")
checks = [
    ("D_c",       r"D_c",              r"let \$D_c\$ contain support-scene points"),
    ("P̂_c(t)",    r"\\widehat P_c",    r"\\widehat P_c\(t\).{0,40}leave-one-scene-out precision"),
    ("n_c(t)",    r"n_c\(t\)",         r"n_c\(t\).{0,40}count above"),
    ("G (grid)",  r"\\mathcal\{G\}",   r"\\mathcal\{G\}=\\\{0\.05"),
    ("m_p",       r"m_p",              r"Let \$m_p=1\$"),
    ("u_p",       r"u_p",              r"u_p="),
    ("ū",         r"\\bar u",          r"\\bar u=\|\\mathcal B\|"),
    ("H (high-noise set)", r"\\mathcal\{H\}", r"\\mathcal\{H\}"),
    ("theta_c",   r"\\theta_c",        r"\\theta_c=\\min"),
]
for name, used_pat, def_pat in checks:
    used = len(re.findall(used_pat, src))
    defined = len(re.findall(def_pat, src))
    print("  %-22s 出现 %2d 次 | 定义匹配 %d 处 %s" % (
        name, used, defined, "✅" if defined else "⚠️ 未匹配到定义"))

print("\n=== 引用完整性 ===")
body = src.split("\\begin{thebibliography}")[0]
order = []
for m in re.finditer(r"\\cite\{([^}]*)\}", body):
    for k in m.group(1).split(","):
        k = k.strip()
        if k and k not in order:
            order.append(k)
bib = re.findall(r"\\bibitem\{([^}]*)\}", src.split("\\begin{thebibliography}")[1])
print("  正文首次引用顺序 %d 个 | bibitem %d 个 | 顺序一致: %s" % (
    len(order), len(bib), order == bib))
print("  文献表里有但未被引: %s" % ([b for b in bib if b not in order] or "无"))
print("  被引但文献表没有: %s" % ([c for c in order if c not in bib] or "无"))
