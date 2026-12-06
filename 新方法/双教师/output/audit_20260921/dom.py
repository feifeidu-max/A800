import pymupdf, collections
doc = pymupdf.open("output/audit_20260921/du_now.pdf")
for pno, page in enumerate(doc, 1):
    c = collections.Counter()
    d = page.get_text("dict")
    for blk in d["blocks"]:
        if blk.get("type")!=0: continue
        for line in blk["lines"]:
            for sp in line["spans"]:
                if sp["text"].strip():
                    c[round(sp["size"],3)] += len(sp["text"].strip())
    top = c.most_common(3)
    print("page %d dominant sizes (PDF pt):" % pno)
    for s, n in top:
        print("    %.3f pt  = %.3f TeX pt   chars=%d" % (s, s*72.27/72, n))
