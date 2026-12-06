import pymupdf, re, os, hashlib

p = "D:/Users/feifei/Downloads/du (3).pdf"
doc = pymupdf.open(p)
full = "\n".join(pg.get_text() for pg in doc)
nums = sorted(set(int(x) for x in re.findall(r"\[(\d+)\]", doc[-1].get_text())))
print("文件: %s" % p)
print("  字节 %d (%.2f MiB)   页数 %d" % (os.path.getsize(p), os.path.getsize(p) / 1048576, doc.page_count))
print("  sha256 %s" % hashlib.sha256(open(p, "rb").read()).hexdigest())
print("  最后一页编号 %d 条  [%s]..[%s]" % (len(nums), nums[0] if nums else "-", nums[-1] if nums else "-"))
for kw, note in [("6. ACKNOWLEDGMENT", "6.致谢节"), ("GuangDong", "资助声明"),
                 ("2026A1515010388", "基金号1"), ("GZC20251043", "基金号2"),
                 ("E-mail", "E-mail行"), ("1312943093", "Q.Du邮箱"),
                 ("class balancing", "待删句子"), ("7. REFERENCES", "7.文献")]:
    print("  %-20s %-10s: %d" % (kw, note, len(re.findall(re.escape(kw), full))))
print("\n  每页章节标题:")
for pno, page in enumerate(doc, 1):
    heads = re.findall(r"(?m)^(\d+\.\s+[A-Z][A-Z \-]{3,30})\s*$", page.get_text())
    print("    page %d: %s" % (pno, heads if heads else "-"))
print("\n  与已备好的 du.pdf 是否字节相同: %s" % (
    hashlib.sha256(open(p, "rb").read()).hexdigest() ==
    hashlib.sha256(open("output/audit_20260921/du.pdf", "rb").read()).hexdigest()))
