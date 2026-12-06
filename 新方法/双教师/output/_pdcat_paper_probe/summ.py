# -*- coding: utf-8 -*-
"""Quick summary: page count, page sizes, per-page body text extent (mm)."""
import sys, os, glob
import pymupdf as fitz

PT2MM = 25.4 / 72.0


def summ(path):
    doc = fitz.open(path)
    sizes = {}
    per = []
    for i, page in enumerate(doc):
        mb = page.mediabox
        key = (round(mb.width, 2), round(mb.height, 2))
        sizes.setdefault(key, []).append(i + 1)
        lines = []
        for blk in page.get_text("dict")["blocks"]:
            if blk["type"] != 0:
                continue
            for ln in blk["lines"]:
                lines.append(ln["bbox"])
        if lines:
            x0 = min(b[0] for b in lines); x1 = max(b[2] for b in lines)
            y0 = min(b[1] for b in lines); y1 = max(b[3] for b in lines)
            per.append((i + 1, x0, x1, y0, y1))
    print("-" * 96)
    print(os.path.basename(path), "| bytes=%d | pages=%d | producer=%s" % (
        os.path.getsize(path), doc.page_count, doc.metadata.get("producer")))
    for k, v in sorted(sizes.items()):
        print("   pagesize %8.2f x %8.2f pt = %6.2f x %6.2f mm   pages=%s" % (
            k[0], k[1], k[0] * PT2MM, k[1] * PT2MM, v))
    # representative page 2 (or 1) extents
    for (n, x0, x1, y0, y1) in per[:3]:
        print("   p%-3d text L=%6.2f R=%6.2f T=%6.2f B=%6.2f  w=%6.2f h=%6.2f mm" % (
            n, x0 * PT2MM, (doc[n - 1].mediabox.width - x1) * PT2MM,
            y0 * PT2MM, (doc[n - 1].mediabox.height - y1) * PT2MM,
            (x1 - x0) * PT2MM, (y1 - y0) * PT2MM))
    doc.close()


if __name__ == "__main__":
    for p in sys.argv[1:]:
        summ(p)
