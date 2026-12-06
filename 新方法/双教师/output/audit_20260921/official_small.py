import pymupdf, re
doc = pymupdf.open("output/audit_20260921/kit/Template.pdf")
for pno, page in enumerate(doc, 1):
    print("===== official sample page %d =====" % pno)
    d = page.get_text("dict")
    for blk in d["blocks"]:
        if blk.get("type") != 0: continue
        for line in blk["lines"]:
            for sp in line["spans"]:
                t = sp["text"].strip()
                if t and sp["size"] < 8.9:
                    b = sp["bbox"]
                    print("   %5.2fpt x=%6.1f y=%6.1f %r" % (sp["size"], b[0], b[1], t[:80]))
full = "\n".join(p.get_text() for p in doc)
print("\n=== ethics/COI keywords in official 2027 sample ===")
for kw in ["Ethic","ethic","Conflict","conflict","Compliance","Acknowledg","acknowledg","funding"]:
    print("  %-12s: %d" % (kw, len(re.findall(re.escape(kw), full))))
print("\n=== page 3 text ===")
print(doc[2].get_text()[:900])
