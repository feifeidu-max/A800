import pymupdf, re

for label, p in [("v5", "output/audit_20260921/du_v5.pdf"),
                 ("v6", "output/audit_20260921/du_v6.pdf")]:
    doc = pymupdf.open(p)
    page = doc[4]
    PT2MM = 25.4 / 72.0
    mid = page.rect.width / 2
    lines = []
    for blk in page.get_text("dict")["blocks"]:
        if blk.get("type") != 0:
            continue
        for line in blk["lines"]:
            txt = "".join(sp["text"] for sp in line["spans"]).strip()
            if txt:
                lines.append((line["bbox"][1], line["bbox"][0], txt))
    lines.sort()
    print("=== %s ===" % label)
    # acknowledgement region: from ACKNOWLEDGMENT heading to REFERENCES heading
    ack, inack = [], False
    for y, x, t in lines:
        if re.search(r"ACKNOWLEDGMENT", t, re.I):
            inack = True
        if re.search(r"^\s*7\.\s*REFERENCES", t) or t.strip().startswith("REFERENCES"):
            inack = False
        if inack:
            ack.append((y, x, t))
    if ack:
        top = min(a[0] for a in ack)
        bot = max(a[0] for a in ack)
        print("  致谢块: %d 行, y %.1f -> %.1f, 高 %.2f mm" % (len(ack), top, bot, (bot - top) * PT2MM))
        for y, x, t in ack:
            print("     y=%6.1f x=%6.1f %r" % (y, x, t[:64]))
    r = [l for l in lines if l[1] >= mid]
    print("  右栏末行 y=%.1f (%.2f mm)" % (max(l[0] for l in r), max(l[0] for l in r) * PT2MM))
