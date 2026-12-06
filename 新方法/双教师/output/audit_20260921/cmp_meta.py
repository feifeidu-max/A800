import pymupdf, re, json, unicodedata

SYS = json.load(open("output/audit_20260921/kit/system_meta.json", encoding="utf-8"))
AUT = json.load(open("output/audit_20260921/kit/system_authors.json", encoding="utf-8"))
doc = pymupdf.open("output/audit_20260921/du_v537.pdf")
p1 = doc[0].get_text()


def norm(s):
    s = unicodedata.normalize("NFKC", s or "")
    s = s.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    return re.sub(r"\s+", " ", s).strip()


def same(a, b):
    return "✅ 一致" if norm(a) == norm(b) else "❌ 不一致"


print("=" * 78)
print("一、题名")
print("=" * 78)
sys_t = SYS["title"]
lines = p1.split("\n")
pdf_t = " ".join(l.strip() for l in lines[:4] if l.strip().isupper() or l.strip())
# 更稳：取 ABSTRACT 之前的大写块
m = re.search(r"^(.*?)\n\s*(?:Qifei|South China)", p1, re.S)
pdf_title = norm(m.group(1)) if m else ""
print("系统: %s" % sys_t)
print("PDF : %s" % pdf_title)
print("结论: %s" % same(sys_t, pdf_title))
if norm(sys_t) != norm(pdf_title):
    import difflib
    for l in difflib.ndiff(norm(sys_t).split(), norm(pdf_title).split()):
        if l[0] in "+-":
            print("   %s" % l)

print()
print("=" * 78)
print("二、摘要（逐字符）")
print("=" * 78)
m = re.search(r"ABSTRACT\s*(.*?)\s*Index Terms", p1, re.S)
pdf_abs = norm(m.group(1)) if m else ""
sys_abs = norm(SYS["abstract"])
print("系统长度 %d 字符 / PDF 长度 %d 字符" % (len(sys_abs), len(pdf_abs)))
print("结论: %s" % same(sys_abs, pdf_abs))
if sys_abs != pdf_abs:
    import difflib
    for l in list(difflib.unified_diff(sys_abs.split(), pdf_abs.split(), "系统", "PDF", lineterm="", n=2))[2:30]:
        print("   " + l)

print()
print("=" * 78)
print("三、作者（姓名/顺序/单位/邮箱/ORCID）")
print("=" * 78)
for i, a in enumerate(AUT, 1):
    full = "%s %s" % (a.get("NameFirst", ""), a.get("NameLast", ""))
    in_pdf = full in p1 or ("%s %s" % (a.get("NameLast", ""), a.get("NameFirst", ""))) in p1
    print("  [%d] 系统: %s | %s | %s | ORCID %s" % (
        i, full, a.get("Affiliation"), a.get("Email"), a.get("ORCid")))
    print("      PDF 中出现该姓名: %s" % ("✅" if in_pdf else "❌"))
    orc = a.get("ORCid", "")
    print("      PDF 中出现该 ORCID: %s" % ("✅" if orc and orc in p1 else "❌"))
    if a.get("Email"):
        print("      PDF 中出现该邮箱: %s" % ("✅" if a["Email"] in p1 else "❌ (PDF 未印)"))
print("\n  PDF 第 1 页作者行原文:")
for l in p1.split("\n"):
    if re.match(r"^(Qifei|Yaofo|Cen)\b", l.strip()) or "South China" in l:
        print("     %r" % l.strip())

print()
print("=" * 78)
print("四、关键词 / Index Terms")
print("=" * 78)
m = re.search(r"Index Terms[—\-–:]*\s*(.*?)\s*1\.\s*INTRODUCTION", p1, re.S)
pdf_kw = norm(m.group(1)) if m else ""
sys_kw = norm(SYS["keywords"])
print("系统: %s" % sys_kw)
print("PDF : %s" % pdf_kw)
print("结论: %s" % same(sys_kw, pdf_kw))
print("系统 %d 项 / PDF %d 项（规定至多 5 项）" % (
    len([x for x in sys_kw.split(",") if x.strip()]), len([x for x in pdf_kw.split(",") if x.strip()])))

print()
print("=" * 78)
print("五、主题分类（系统独有，PDF 无对应）")
print("=" * 78)
print("  Primary  : %s" % SYS["topic1"].strip())
print("  Secondary: %s" % SYS["topic2"].strip())
print("  作者来源 : %s" % SYS["author_source"])
