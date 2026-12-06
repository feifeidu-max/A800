import pymupdf, re, os, hashlib

files = [
    ("系统当前生效 (2026-09-20 08:20)", "output/audit_20260921/submitted_current.pdf"),
    ("今天的版本 (du_v3, 最新)",        "output/audit_20260921/du_v3.pdf"),
]
for label, p in files:
    doc = pymupdf.open(p)
    full = "\n".join(pg.get_text() for pg in doc)
    nums = sorted(set(int(x) for x in re.findall(r"\[(\d+)\]", doc[-1].get_text())))
    print("=" * 74)
    print("%s" % label)
    print("  %s" % p)
    print("  字节 %d (%.2f MiB)   页数 %d" % (os.path.getsize(p), os.path.getsize(p) / 1048576, doc.page_count))
    print("  sha256 %s" % hashlib.sha256(open(p, "rb").read()).hexdigest()[:32])
    print("  最后一页编号: %d 条  [%s]..[%s]" % (len(nums), nums[0] if nums else "-", nums[-1] if nums else "-"))
    for kw, note in [("ACKNOWLEDGMENT", "致谢节"), ("GuangDong", "资助声明"),
                     ("GZC20251043", "基金号"), ("E-mail", "E-mail 行"),
                     ("1312943093", "Q.Du 邮箱"), ("class balancing", "待删句子"),
                     ("6. ACKNOWLEDGMENT", "6.致谢"), ("7. REFERENCES", "7.文献")]:
        n = len(re.findall(re.escape(kw), full))
        print("    %-18s %-8s: %d" % (kw, note, n))
