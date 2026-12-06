import pymupdf
doc = pymupdf.open("样板文字icassp.pdf")
for pno in (1, 2, 3):
    page = doc[pno-1]
    print("===== UPL page %d =====" % pno)
    d = page.get_text("dict")
    n = 0
    for blk in d["blocks"]:
        if blk.get("type") != 0: continue
        for line in blk["lines"]:
            for sp in line["spans"]:
                t = sp["text"].strip()
                if t and sp["size"] < 8.9:
                    b = sp["bbox"]
                    print("   %5.2fpt x=%6.1f y=%6.1f %r" % (sp["size"], b[0], b[1], t[:65]))
                    n += 1
                    if n > 22:
                        print("   ... (truncated)")
                        break
            if n > 22: break
        if n > 22: break
