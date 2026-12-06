# -*- coding: utf-8 -*-
"""Measure page size / text block for PDFs. Read-only."""
import sys, os
import pymupdf as fitz

PT2MM = 25.4 / 72.0


def fmt(v):
    return "%.2f" % (v * PT2MM)


def measure(path, pages=None):
    doc = fitz.open(path)
    print("=" * 100)
    print("FILE:", path)
    print("size bytes:", os.path.getsize(path))
    print("pages:", doc.page_count)
    print("metadata:", {k: v for k, v in doc.metadata.items() if v})
    print("pdf version / is_repaired:", getattr(doc, "is_pdf", None))
    sizes = {}
    for i, page in enumerate(doc):
        r = page.rect
        mb = page.mediabox
        cb = page.cropbox
        rot = page.rotation
        key = (round(mb.width, 2), round(mb.height, 2), rot)
        sizes.setdefault(key, []).append(i + 1)
        # text extent (all text, drawing text included)
        blocks = [b for b in page.get_text("blocks") if b[6] == 0]
        if blocks:
            x0 = min(b[0] for b in blocks); x1 = max(b[2] for b in blocks)
            y0 = min(b[1] for b in blocks); y1 = max(b[3] for b in blocks)
        else:
            x0 = x1 = y0 = y1 = float("nan")
        # also compute per-line extent excluding page number footer (y > 0.9h)
        lines = []
        d = page.get_text("dict")
        for blk in d["blocks"]:
            if blk["type"] != 0:
                continue
            for ln in blk["lines"]:
                bb = ln["bbox"]
                lines.append(bb)
        body = [b for b in lines if b[1] < r.height * 0.90]
        if body:
            bx0 = min(b[0] for b in body); bx1 = max(b[2] for b in body)
            by0 = min(b[1] for b in body); by1 = max(b[3] for b in body)
        else:
            bx0 = bx1 = by0 = by1 = float("nan")
        if pages is None or (i + 1) in pages:
            print("p%-3d mediabox=%7.2fx%7.2f pt (%sx%s mm) crop=%sx%s rot=%d" % (
                i + 1, mb.width, mb.height, fmt(mb.width), fmt(mb.height),
                fmt(cb.width), fmt(cb.height), rot))
            print("     alltext  x0=%s x1=%s y0=%s y1=%s  w=%s h=%s (mm)" % (
                fmt(x0), fmt(x1), fmt(y0), fmt(y1), fmt(x1 - x0), fmt(y1 - y0)))
            print("     bodytext x0=%s x1=%s y0=%s y1=%s  w=%s h=%s (mm)" % (
                fmt(bx0), fmt(bx1), fmt(by0), fmt(by1), fmt(bx1 - bx0), fmt(by1 - by0)))
            print("     margins L=%s R=%s T=%s B=%s (mm) [to mediabox]" % (
                fmt(bx0), fmt(mb.width - bx1), fmt(by0), fmt(mb.height - by1)))
    print("PAGE-SIZE GROUPS:")
    for k, v in sorted(sizes.items()):
        print("   %s x %s pt  rot=%s  (%s x %s mm)  pages=%s" % (
            k[0], k[1], k[2], fmt(k[0]), fmt(k[1]), v))
    doc.close()


if __name__ == "__main__":
    for p in sys.argv[1:]:
        measure(p, pages=None if len(sys.argv) <= 2 else None)
