import pymupdf, re

for label, p in [("v1 (35 refs)", "output/audit_20260921/du_now.pdf"),
                 ("v2 (30 refs)", "output/audit_20260921/du_v2.pdf")]:
    doc = pymupdf.open(p)
    page = doc[4]
    PT2MM = 25.4 / 72.0
    mid = page.rect.width / 2
    cols = {"left": [], "right": []}
    for blk in page.get_text("dict")["blocks"]:
        if blk.get("type") != 0:
            continue
        for line in blk["lines"]:
            for sp in line["spans"]:
                if sp["text"].strip():
                    b = sp["bbox"]
                    cols["left" if b[0] < mid else "right"].append((b[3], sp["text"].strip()))
    print("=== %s ===" % label)
    for k in ("left", "right"):
        if not cols[k]:
            print("   %s column: EMPTY" % k)
            continue
        bot = max(x[0] for x in cols[k])
        last = [t for y, t in cols[k] if y == bot][0]
        free = (254 / PT2MM) - bot
        print("   %s col: bottom %.1fpt = %.1fmm | 剩余 %.2f mm (约 %.1f 行) | 末行 %r"
              % (k, bot, bot * PT2MM, free * PT2MM, free * PT2MM / 3.67, last[:52]))
