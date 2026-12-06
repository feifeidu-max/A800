import pymupdf, re
p = "D:/Users/feifei/Downloads/ICASSP2027_DualTeacher (6).pdf"
doc = pymupdf.open(p)
print("pages:", doc.page_count)
full = "\n".join(pg.get_text() for pg in doc)
print("bytes:", __import__("os").path.getsize(p), "= %.2f MiB" % (__import__("os").path.getsize(p)/1048576))
for kw in ["Ethic","Conflict","funding","Acknowledg","ScanNet200","Rozenberszki"]:
    print("  %-14s: %d" % (kw, len(re.findall(re.escape(kw), full))))
# dominant sizes page1
import collections
c = collections.Counter()
d = doc[0].get_text("dict")
for blk in d["blocks"]:
    if blk.get("type")!=0: continue
    for line in blk["lines"]:
        for sp in line["spans"]:
            if sp["text"].strip(): c[round(sp["size"],2)] += len(sp["text"].strip())
print("page1 sizes:", c.most_common(4))
