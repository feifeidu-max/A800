import pymupdf
doc = pymupdf.open("output/audit_20260921/du_now.pdf")
page = doc[1]
# Fig 1 region: y 60..265 pt, full width
clip = pymupdf.Rect(45, 58, 570, 268)
pix = page.get_pixmap(matrix=pymupdf.Matrix(4, 4), clip=clip)
pix.save("output/audit_20260921/fig1_zoom.png")
print("saved fig1_zoom.png", pix.width, pix.height)
