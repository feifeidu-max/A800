import pymupdf
doc = pymupdf.open("output/audit_20260921/du_now.pdf")
for pno in (3,4):
    page = doc[pno-1]
    mid = page.rect.width/2
    v=[]
    d=page.get_text("dict")
    for blk in d["blocks"]:
        if blk.get("type")!=0: continue
        for line in blk["lines"]:
            for sp in line["spans"]:
                if sp["text"].strip():
                    b=sp["bbox"]; v.append((b[1], b[3], sp["text"].strip()))
    v.sort()
    print("--- page %d, last 6 text items:" % pno)
    for t in v[-6:]:
        print("    y=%.1f  %r" % (t[0], t[2][:70]))
