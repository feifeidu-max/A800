import pymupdf, re

for label, p in [("v8", "output/audit_20260921/du_v8.pdf"),
                 ("v8b", "output/audit_20260921/du_v8.pdf")]:
    doc = pymupdf.open(p)
    page = doc[4]
    PT2MM = 25.4 / 72.0
    mid = page.rect.width / 2
    left = []
    for blk in page.get_text("dict")["blocks"]:
        if blk.get("type") != 0:
            continue
        for line in blk["lines"]:
            txt = "".join(sp["text"] for sp in line["spans"]).strip()
            if txt and line["bbox"][0] < mid:
                left.append((line["bbox"][1], txt))
    left.sort()
    # acknowledgement = from ACKNOWLEDGMENT heading until the REFERENCES heading
    start = None
    for i, (y, t) in enumerate(left):
        if re.search(r"ACKNOWLEDGMENT", t, re.I):
            start = i
        if start is not None and re.search(r"REFERENCES", t):
            end = i
            break
    ack = left[start + 1:end]
    print("=== %s ===" % label)
    print("  致谢正文 %d 行  (y %.1f -> %.1f, 高 %.2f mm)" % (
        len(ack), ack[0][0], ack[-1][0], (ack[-1][0] - ack[0][0]) * PT2MM))
    for y, t in ack:
        print("     y=%6.1f %r" % (y, t[:72]))
    right = []
    for blk in page.get_text("dict")["blocks"]:
        if blk.get("type") != 0:
            continue
        for line in blk["lines"]:
            txt = "".join(sp["text"] for sp in line["spans"]).strip()
            if txt and line["bbox"][0] >= mid:
                right.append((line["bbox"][1], line["bbox"][3], txt))
    rb = max(x[1] for x in right)
    print("  右栏末行底 y=%.1f = %.2f mm  (左栏底 %.2f mm)  差 %.2f mm" % (
        rb, rb * PT2MM, 723.3 * PT2MM, 723.3 - rb))
