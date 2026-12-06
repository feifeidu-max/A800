import pymupdf, collections, re
doc = pymupdf.open("样板文字icassp.pdf")
full = "\n".join(p.get_text() for p in doc)
print("=== conference identification ===")
for kw in ["ICASSP","ICASSP 20","IEEE","978-","©","Copyright","arXiv","Acknowl","ACKNOWL","Ethic","ethic","Conflict","conflict","Compliance"]:
    n = len(re.findall(re.escape(kw), full))
    if n: print("  %-12s: %d" % (kw, n))
print("\n=== page 1 last 400 chars (footer area) ===")
print(doc[0].get_text()[-400:])
print("\n=== page 5 full ===")
print(doc[4].get_text()[:1500])
