import pymupdf, re
doc = pymupdf.open("output/audit_20260921/du_now.pdf")
p1 = doc[0].get_text()
# abstract block
m = re.search(r"ABSTRACT\s*(.*?)\s*(Index Terms|1\. INTRODUCTION)", p1, re.S|re.I)
if m:
    ab = m.group(1).strip()
    words = ab.split()
    print("ABSTRACT words (whitespace) =", len(words))
    print("ABSTRACT first 120 chars:", ab[:120].replace("\n"," "))
it = re.search(r"(Index Terms[^\n]*)", p1, re.I)
print("Index Terms line:", it.group(1) if it else "NOT FOUND")
