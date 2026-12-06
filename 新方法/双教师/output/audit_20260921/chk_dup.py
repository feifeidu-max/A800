import pymupdf, re, os

p = "output/audit_20260921/submitted_new.pdf"
doc = pymupdf.open(p)
print("已提交版本: %d 页, %d 字节 (%.2f MiB)" % (doc.page_count, os.path.getsize(p),
                                                os.path.getsize(p) / 1048576))
print("\n每页章节标题:")
for pno, page in enumerate(doc, 1):
    heads = re.findall(r"(?m)^(\d+\.\s+[A-Z][A-Z \-]{3,30})\s*$", page.get_text())
    print("  page %d: %s" % (pno, heads if heads else "-"))

print("\n第 5 页是否只含允许内容:")
t5 = doc[4].get_text()
allowed = bool(re.match(r"^\s*6\.\s*ACKNOWLEDGMENT", t5)) and "7. REFERENCES" in t5
print("  开头是 6. ACKNOWLEDGMENT 且含 7. REFERENCES : %s" % allowed)
print("  第 5 页其他小节标题: %s" % (re.findall(r"(?m)^(\d+\.\s+[A-Z][A-Z \-]{3,30})\s*$", t5) or "-"))

print("\n资助声明出现位置:")
for pno, page in enumerate(doc, 1):
    for blk in page.get_text("dict")["blocks"]:
        if blk.get("type") != 0:
            continue
        for line in blk["lines"]:
            for sp in line["spans"]:
                if "GuangDong" in sp["text"]:
                    print("  page %d  %.2fpt  y=%.1f  %r" % (pno, sp["size"], sp["bbox"][1], sp["text"][:72]))
