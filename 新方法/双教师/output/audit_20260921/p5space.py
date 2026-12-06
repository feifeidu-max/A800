import pymupdf
doc = pymupdf.open("output/audit_20260921/du_now.pdf")
PT2MM = 25.4 / 72.0
page = doc[4]
print("page5 size: %.1f x %.1f pt = %.1f x %.1f mm" % (page.rect.width, page.rect.height,
      page.rect.width * PT2MM, page.rect.height * PT2MM))
print("image area (kit): top 25mm .. 254mm  -> y in pt: %.1f .. %.1f" % (25 / PT2MM, 254 / PT2MM))
mid = page.rect.width / 2
cols = {"left": [], "right": []}
d = page.get_text("dict")
for blk in d["blocks"]:
    if blk.get("type") != 0:
        continue
    for line in blk["lines"]:
        for sp in line["spans"]:
            if sp["text"].strip():
                b = sp["bbox"]
                key = "left" if b[0] < mid else "right"
                cols[key].append((b[1], b[3], sp["text"].strip()))
for k, v in cols.items():
    if not v:
        print("%s column: EMPTY" % k)
        continue
    v.sort()
    top = v[0][0]
    bot = max(x[1] for x in v)
    print("%s column: first y=%.1fpt (%.1fmm)  last bottom=%.1fpt (%.1fmm)  lines=%d" %
          (k, top, top * PT2MM, bot, bot * PT2MM, len(v)))
    print("    first text: %r" % v[0][2][:60])
    print("    last  text: %r" % v[-1][2][:60])
free_pt = (254 / PT2MM) - max(x[1] for x in cols["left"] + cols["right"])
print("\nfree space below last ink inside image area: %.1f pt = %.2f mm (about %.1f lines at 3.67mm pitch)"
      % (free_pt, free_pt * PT2MM, free_pt * PT2MM / 3.67))
