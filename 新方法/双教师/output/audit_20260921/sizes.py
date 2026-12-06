import pymupdf, collections, sys
def report(path, label):
    doc = pymupdf.open(path)
    print("=" * 70)
    print("%s  (%s, %d pages)" % (label, path, doc.page_count))
    print("=" * 70)
    allc = collections.Counter()
    for pno, page in enumerate(doc, 1):
        c = collections.Counter()
        d = page.get_text("dict")
        for blk in d["blocks"]:
            if blk.get("type") != 0: continue
            for line in blk["lines"]:
                for sp in line["spans"]:
                    if sp["text"].strip():
                        c[round(sp["size"], 2)] += len(sp["text"].strip())
        allc.update(c)
        small = {s: n for s, n in sorted(c.items()) if s < 8.9}
        tot = sum(c.values())
        print("  page %d: %d chars | <8.9pt: %s" % (pno, tot, small if small else "none"))
    print("  --- whole doc <8.9pt ---")
    for s, n in sorted(allc.items()):
        if s < 8.9:
            print("      %6.2f pt = %6.2f TeX pt : %d chars" % (s, s*72.27/72, n))
    print("  dominant:", [(round(s,2), n) for s, n in allc.most_common(4)])
for path, label in [("output/audit_20260921/kit/Template.pdf", "OFFICIAL ICASSP 2027 SAMPLE"),
                    ("样板文字icassp.pdf", "UPL sample (arXiv preprint)")]:
    report(path, label)
