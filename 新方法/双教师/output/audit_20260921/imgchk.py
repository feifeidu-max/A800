import pymupdf
doc = pymupdf.open("output/audit_20260921/du_now.pdf")
for pno, page in enumerate(doc, 1):
    imgs = page.get_images(full=True)
    if not imgs: continue
    print("=== page %d: %d image(s)" % (pno, len(imgs)))
    for im in imgs:
        xref = im[0]
        info = doc.extract_image(xref)
        # find placement rect
        rects = page.get_image_rects(xref)
        for r in rects:
            w_pt, h_pt = r.width, r.height
            dpi_x = info["width"] / (w_pt/72.0) if w_pt else 0
            dpi_y = info["height"] / (h_pt/72.0) if h_pt else 0
            print("   xref %d  px=%dx%d  placed=%.1fx%.1fpt (%.1fx%.1fmm)  eff dpi=%.0f x %.0f"
                  % (xref, info["width"], info["height"], w_pt, h_pt, w_pt*25.4/72, h_pt*25.4/72, dpi_x, dpi_y))
