import pymupdf
doc = pymupdf.open("output/audit_20260921/du_now.pdf")
PT2MM = 25.4/72.0
for pno in (1,2,3,4,5):
    page = doc[pno-1]
    xs0=[]; ys0=[]; xs1=[]; ys1=[]
    d = page.get_text("dict")
    for blk in d["blocks"]:
        if blk.get("type")==0:
            for line in blk["lines"]:
                for sp in line["spans"]:
                    if sp["text"].strip():
                        b=sp["bbox"]; xs0.append(b[0]); ys0.append(b[1]); xs1.append(b[2]); ys1.append(b[3])
        else:
            b=blk["bbox"]; xs0.append(b[0]); ys0.append(b[1]); xs1.append(b[2]); ys1.append(b[3])
    print("page %d: left=%.2fmm right_edge=%.2fmm (from left) top=%.2fmm bottom=%.2fmm  [ink bbox]" %
          (pno, min(xs0)*PT2MM, max(xs1)*PT2MM, min(ys0)*PT2MM, max(ys1)*PT2MM))
