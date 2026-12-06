import pymupdf, re, os, hashlib, difflib, collections

A = ("今早审核版 (35 条文献, v529)", "output/audit_20260921/du_now.pdf")
B = ("当前生效 (v537)",             "output/audit_20260921/du_v537.pdf")

da, db = pymupdf.open(A[1]), pymupdf.open(B[1])
print("=" * 78)
print("%s  ->  %s" % (A[0], B[0]))
print("  %d 页 / %d 字节   ->   %d 页 / %d 字节" % (
    da.page_count, os.path.getsize(A[1]), db.page_count, os.path.getsize(B[1])))

def imgs(doc):
    out = []
    for pno, page in enumerate(doc, 1):
        for im in page.get_images(full=True):
            info = doc.extract_image(im[0])
            out.append((pno, info["width"], info["height"], hashlib.md5(info["image"]).hexdigest()[:12]))
    return out
ia, ib = imgs(da), imgs(db)
print("\n【内嵌图像】%d 张 -> %d 张   内容哈希集合相同: %s" % (
    len(ia), len(ib), set(x[3] for x in ia) == set(x[3] for x in ib)))

print("\n【逐页文字差异】")
ta = [p.get_text() for p in da]; tb = [p.get_text() for p in db]
for i in range(max(len(ta), len(tb))):
    x = ta[i] if i < len(ta) else ""; y = tb[i] if i < len(tb) else ""
    if x == y:
        print("  page %d: 相同" % (i + 1)); continue
    print("  --- page %d 差异 ---" % (i + 1))
    for line in list(difflib.unified_diff(x.splitlines(), y.splitlines(), "旧", "新", lineterm="", n=1))[2:44]:
        print("     " + line)
