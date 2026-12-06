# -*- coding: utf-8 -*-
"""Dump first/last text lines of given pages with bbox in pt and mm."""
import sys
import pymupdf as fitz

PT2MM = 25.4 / 72.0

def dump(path, pages):
    doc = fitz.open(path)
    print("=" * 90)
    print(path)
    for pno in pages:
        page = doc[pno - 1]
        print("-- page", pno, "mediabox", page.mediabox)
        d = page.get_text("dict")
        rows = []
        for blk in d["blocks"]:
            if blk["type"] != 0:
                continue
            for ln in blk["lines"]:
                txt = "".join(s["text"] for s in ln["spans"])
                rows.append((ln["bbox"], txt))
        rows.sort(key=lambda r: (round(r[0][1], 1), r[0][0]))
        print("   FIRST 4 lines:")
        for bb, t in rows[:4]:
            print("     y0=%7.2f y1=%7.2f x0=%7.2f  (%s mm)  |%s|" % (
                bb[1], bb[3], bb[0], "%.2f" % (bb[1] * PT2MM), t[:70]))
        print("   LAST 4 lines:")
        for bb, t in rows[-4:]:
            print("     y0=%7.2f y1=%7.2f x0=%7.2f  (%s mm)  |%s|" % (
                bb[1], bb[3], bb[0], "%.2f" % (bb[1] * PT2MM), t[:70]))
        # drawings extent (e.g. landscape figure)
        dr = page.get_drawings()
        if dr:
            xs0 = min(x["rect"].x0 for x in dr); xs1 = max(x["rect"].x1 for x in dr)
            ys0 = min(x["rect"].y0 for x in dr); ys1 = max(x["rect"].y1 for x in dr)
            print("   drawings extent x=[%.2f,%.2f] y=[%.2f,%.2f] pt" % (xs0, xs1, ys0, ys1))
        imgs = page.get_image_info()
        if imgs:
            for im in imgs[:3]:
                print("   image bbox", [round(v, 1) for v in im["bbox"]])
    doc.close()

if __name__ == "__main__":
    dump(sys.argv[1], [int(x) for x in sys.argv[2:]])
