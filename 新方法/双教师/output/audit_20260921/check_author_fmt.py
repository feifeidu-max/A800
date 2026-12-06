import re, pymupdf

print("=== 源码 name / address（逐字）===")
s = open("ICASSP2027投稿/ICASSP2027_DualTeacher/main.tex", encoding="utf-8", errors="ignore").read()
for pat in [r"\\name\{", r"\\address\{"]:
    i = s.find(pat.replace("\\", "\\"))
    j = s.find("\n", i)
    print("  %s" % s[i:j].strip()[:400])
    print()

print("=== spconf.sty 里 \\name / \\address 的定义 ===")
sty = open("ICASSP2027投稿/ICASSP2027_DualTeacher/spconf.sty", encoding="utf-8", errors="ignore").read()
for pat in [r"\\def\\name", r"\\def\\address", r"\\def\\maketitle", r"\\def\\@maketitle"]:
    for m in re.finditer(pat, sty):
        seg = sty[m.start():m.start() + 400]
        print("  %s" % re.sub(r"\s+", " ", seg)[:380])
        print()

print("=== 各版本第1页作者区字号对比 ===")
PT2MM = 25.4 / 72
for lbl, p in [("v571 (单行地址)", "output/audit_20260921/du_v571.pdf"),
               ("v574 (双单位)", "output/audit_20260921/du_v574.pdf"),
               ("v575 (当前)", "output/audit_20260921/du_v575.pdf")]:
    d = pymupdf.open(p)
    pg = d[0]
    print("  --- %s ---" % lbl)
    for blk in pg.get_text("dict")["blocks"]:
        if blk.get("type") != 0:
            continue
        b = blk["bbox"]
        if 120 < b[1] < 210:
            txt = " ".join(sp["text"] for line in blk["lines"] for sp in line["spans"]).strip()
            szs = sorted(set(round(sp["size"], 2) for line in blk["lines"] for sp in line["spans"]))
            print("     y=%.1f  sizes=%s  x=%.1f..%.1fmm  %r" % (
                b[1], szs, b[0] * PT2MM, b[2] * PT2MM, txt[:75]))
