# -*- coding: utf-8 -*-
"""Precise body-text-block metrics per page (mm), excluding running head and folio."""
import sys
import pymupdf as fitz

MM = 25.4 / 72.0


def page_metrics(page):
    h = page.rect.height
    w = page.rect.width
    lines = []
    for blk in page.get_text("dict")["blocks"]:
        if blk["type"] != 0:
            continue
        for ln in blk["lines"]:
            lines.append((ln["bbox"], "".join(s["text"] for s in ln["spans"]).strip()))
    body = [(b, t) for b, t in lines if b[1] > 105 and b[3] < h - 90]
    if not body:
        return None
    x0 = min(b[0] for b, _ in body); x1 = max(b[2] for b, _ in body)
    y0 = min(b[1] for b, _ in body); y1 = max(b[3] for b, _ in body)
    # baselines: use spans origin y
    return dict(n=len(body), x0=x0 * MM, x1=x1 * MM, y0=y0 * MM, y1=y1 * MM,
                w=(x1 - x0) * MM, h=(y1 - y0) * MM,
                right=w * MM - x1 * MM, bottom=h * MM - y1 * MM)


def run(path):
    doc = fitz.open(path)
    print("=" * 92)
    print(path, "| pages", doc.page_count)
    print("pg   nlines   left    rightEdge   rightMargin   top     bot     blockW  blockH (mm)")
    for i, p in enumerate(doc):
        m = page_metrics(p)
        if not m:
            print("p%-3d (no body text)" % (i + 1))
            continue
        print("p%-3d %5d  %7.2f  %8.2f  %11.2f  %7.2f %7.2f  %6.2f  %6.2f" % (
            i + 1, m["n"], m["x0"], m["x1"], m["right"], m["y0"], m["y1"], m["w"], m["h"]))
    doc.close()


if __name__ == "__main__":
    for p in sys.argv[1:]:
        run(p)
