import pymupdf, difflib

a = pymupdf.open("output/audit_20260921/submitted_new.pdf")   # 系统当前 = du (3).pdf = v536
b = pymupdf.open("output/audit_20260921/du_v537.pdf")          # 最新 v537
ta = [p.get_text() for p in a]
tb = [p.get_text() for p in b]
same = True
for i in range(max(len(ta), len(tb))):
    x = ta[i] if i < len(ta) else ""
    y = tb[i] if i < len(tb) else ""
    if x == y:
        print("page %d: 文本相同" % (i + 1))
    else:
        same = False
        print("page %d: 有差异" % (i + 1))
        for line in list(difflib.unified_diff(x.splitlines(), y.splitlines(),
                                              "v536(系统当前)", "v537(最新)", lineterm="", n=1))[:40]:
            print("   " + line)
print("\n全部页面文本一致: %s" % same)
