import pymupdf, re

P = "output/audit_20260921/du_v575.pdf"
doc = pymupdf.open(P)

print("=== Times-Roman 出现在哪些页 ===")
for pno, page in enumerate(doc, 1):
    for f in page.get_fonts(full=True):
        if f[3] == "Times-Roman":
            print("  page %d  xref=%d  refname=%s" % (pno, f[0], f[4]))

print("\n=== 哪些文本用 Times-Roman 渲染 ===")
for pno, page in enumerate(doc, 1):
    for blk in page.get_text("dict")["blocks"]:
        if blk.get("type") != 0: continue
        for line in blk["lines"]:
            for sp in line["spans"]:
                if "Times-Roman" in sp["font"] or sp["font"] == "Times-Roman":
                    print("  p%d  %.2fpt  x=%.1f y=%.1f  %r" % (
                        pno, sp["size"], sp["bbox"][0], sp["bbox"][1], sp["text"][:80]))

print("\n=== 所有 span 用到的字体名（按字符数）===")
import collections
c = collections.Counter()
for page in doc:
    for blk in page.get_text("dict")["blocks"]:
        if blk.get("type") != 0: continue
        for line in blk["lines"]:
            for sp in line["spans"]:
                if sp["text"].strip():
                    c[sp["font"]] += len(sp["text"].strip())
for f, n in c.most_common():
    print("  %-46s %6d chars" % (f, n))

print("\n=== 图像块（可能内含字体引用）===")
for pno, page in enumerate(doc, 1):
    for im in page.get_images(full=True):
        info = doc.extract_image(im[0])
        print("  p%d xref=%d %dx%d %s" % (pno, im[0], info["width"], info["height"], info["ext"]))
