import pymupdf, re, json, unicodedata

SYS = json.load(open("output/audit_20260921/kit/system_meta.json", encoding="utf-8"))
doc = pymupdf.open("output/audit_20260921/du_v537.pdf")
p1 = doc[0].get_text()


def squash(s):
    """去掉全部连字符与空白，消除 PDF 断词影响，只留下实际字符序列。"""
    s = unicodedata.normalize("NFKC", s or "")
    for a, b in [("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'),
                 ("\u2013", "-"), ("\u2014", "-"), ("\u2212", "-")]:
        s = s.replace(a, b)
    return re.sub(r"[\s\-\u00ad]", "", s)


m = re.search(r"ABSTRACT\s*(.*?)\s*Index Terms", p1, re.S)
pdf_abs = m.group(1).strip() if m else ""
sys_abs = SYS["abstract"]

a, b = squash(sys_abs), squash(pdf_abs)
print("系统摘要: %d 字符（含空白） / squash 后 %d" % (len(sys_abs), len(a)))
print("PDF 摘要: %d 字符（含空白） / squash 后 %d" % (len(pdf_abs), len(b)))
print("去连字符去空白后完全相同: %s" % ("✅ 是" if a == b else "❌ 否"))

if a != b:
    import difflib
    sm = difflib.SequenceMatcher(None, a, b)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            print("  %-8s 系统[%d:%d]=%r  PDF[%d:%d]=%r" % (tag, i1, i2, a[i1:i2], j1, j2, b[j1:j2]))
else:
    print("\n→ 摘要逐字符一致（PDF 中的差异仅为排版断词）")

# 再按词核对
def words(s):
    s = unicodedata.normalize("NFKC", s or "").replace("\u2019", "'")
    return [w for w in re.split(r"\s+", re.sub(r"-\s*\n\s*", "", s)) if w]
ws, wp = words(sys_abs), words(pdf_abs)
print("\n按空白分词: 系统 %d 词 / PDF %d 词" % (len(ws), len(wp)))
print("词序列（忽略断词后）一致: %s" % ("✅ 是" if [re.sub(r'[^a-z0-9]', '', w.lower()) for w in ws] ==
      [re.sub(r'[^a-z0-9]', '', w.lower()) for w in wp] else "❌ 否"))
