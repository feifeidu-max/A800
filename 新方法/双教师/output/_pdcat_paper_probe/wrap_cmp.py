# -*- coding: utf-8 -*-
"""Compare rendered line wrapping of one identical paragraph across two PDFs."""
import sys
import pymupdf as fitz

MM = 25.4 / 72.0

MARK = "Per-Class Attribution"
END = "across the five support-set splits"


def collect(path, mark, end):
    doc = fitz.open(path)
    out = []
    started = False
    for pno in range(doc.page_count):
        page = doc[pno]
        lines = []
        for blk in page.get_text("dict")["blocks"]:
            if blk["type"] != 0:
                continue
            for ln in blk["lines"]:
                txt = "".join(s["text"] for s in ln["spans"])
                lines.append((ln["bbox"], txt))
        lines.sort(key=lambda r: (round(r[0][1], 0), r[0][0]))
        for bb, txt in lines:
            if not started and mark in txt:
                started = True
            if started:
                out.append((pno + 1, bb, txt))
            if started and end in txt:
                return out, doc.page_count
    return out, doc.page_count


def main(p1, p2):
    a, na = collect(p1, MARK, END)
    b, nb = collect(p2, MARK, END)
    print("A:", p1, "pages", na, "lines", len(a))
    print("B:", p2, "pages", nb, "lines", len(b))
    print("-" * 100)
    for i in range(max(len(a), len(b))):
        ta = a[i][2] if i < len(a) else "<missing>"
        tb = b[i][2] if i < len(b) else "<missing>"
        wa = round(a[i][1][2] - a[i][1][0], 2) if i < len(a) else 0
        wb = round(b[i][1][2] - b[i][1][0], 2) if i < len(b) else 0
        flag = "SAME" if ta == tb else "DIFF"
        print("%s %2d  A[w=%6.2f] %s" % (flag, i + 1, wa, ta[:78]))
        if ta != tb:
            print("          B[w=%6.2f] %s" % (wb, tb[:78]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
