import pymupdf, re, collections

def spans(path):
    doc = pymupdf.open(path)
    out = []
    for pno, page in enumerate(doc, 1):
        for blk in page.get_text("dict")["blocks"]:
            if blk.get("type") != 0:
                continue
            for line in blk["lines"]:
                for sp in line["spans"]:
                    t = sp["text"].strip()
                    if t:
                        out.append({"p": pno, "size": round(sp["size"], 2),
                                    "x": sp["bbox"][0], "y": sp["bbox"][1],
                                    "text": t, "font": sp["font"]})
    return doc, out

def report(label, path):
    doc, sp = spans(path)
    print("=" * 80)
    print("%s   (%s, %d 页)" % (label, path, doc.page_count))
    print("=" * 80)
    c = collections.Counter()
    for s in sp:
        c[s["size"]] += len(s["text"])
    print("  字号分布（按字符数）:")
    for size, n in c.most_common(10):
        ex = [s["text"] for s in sp if s["size"] == size][:2]
        print("    %6.2f PDF pt = %6.2f TeX pt : %6d chars   e.g. %r" % (
            size, size * 72.27 / 72, n, ex))
    return doc, sp

docA, spA = report("官方 ICASSP 2027 示例 (Template.pdf)", "output/audit_20260921/kit/Template.pdf")
print()
docB, spB = report("我们的论文 (v537, 已提交)", "output/audit_20260921/du_v537.pdf")

def pick(sp, pred):
    v = [s for s in sp if pred(s)]
    if not v:
        return None, 0
    c = collections.Counter(s["size"] for s in v)
    return c.most_common(1)[0][0], len(v)

print()
print("=" * 80)
print("逐元素比对")
print("=" * 80)
rows = [
    ("标题 Title",        lambda s: s["p"] == 1 and s["size"] > 11 and s["text"].isupper()),
    ("作者名 Name",        lambda s: s["p"] == 1 and s["text"] in
                          ("Name Surname", "First A. Author", "Author Name") or
                          (s["p"] == 1 and re.match(r"^[A-Z][a-z]+ [A-Z]\.? ?[A-Za-z]+$", s["text"]) and 9 < s["size"] < 12)),
    ("单位 Address",       lambda s: s["p"] == 1 and ("University" in s["text"] or "Affiliation" in s["text"]
                          or "Department" in s["text"] or "South China" in s["text"])),
    ("ABSTRACT 标题",      lambda s: s["text"].upper().startswith("ABSTRACT")),
    ("章节标题 (1. INTRO)", lambda s: bool(re.match(r"^\d+\.\s+[A-Z]", s["text"]))),
    ("图注 (Fig./Table)",  lambda s: s["text"].startswith("Fig.") or s["text"].startswith("Table")),
    ("页脚脚注",           lambda s: s["p"] == 1 and s["y"] > 600 and s["size"] < 9),
]
for name, pred in rows:
    sa, na = pick(spA, pred)
    sb, nb = pick(spB, pred)
    fa = "%.2f PDF pt = %.2f TeX pt" % (sa, sa * 72.27 / 72) if sa else "未找到"
    fb = "%.2f PDF pt = %.2f TeX pt" % (sb, sb * 72.27 / 72) if sb else "未找到"
    print("  %-20s 官方: %-28s 我们: %s" % (name, fa, fb))
