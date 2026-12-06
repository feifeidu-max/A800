import json, re, os

files = ["output/audit_20260921/harvest_31.json",
         "output/audit_20260921/harvest_missing.json",
         "ICASSP2027投稿/ICASSP2027_DualTeacher/harvest_35.json"]

merged = {}
for f in files:
    if not os.path.exists(f):
        continue
    d = json.load(open(f, encoding="utf-8"))
    for k, v in d.items():
        if k not in merged or (merged[k].get("status") != "OK" and v.get("status") == "OK"):
            merged[k] = v
    print("%-60s +%d 条" % (os.path.basename(f), len(d)))

src = open("ICASSP2027投稿/ICASSP2027_DualTeacher/main.tex", encoding="utf-8", errors="ignore").read()
bib = src.split("\\begin{thebibliography}")[1]
keys = re.findall(r"\\bibitem\{([^}]*)\}", bib)

print("\n=== 31 条文献的抓取状态 ===")
ok = zero = other = 0
for i, k in enumerate(keys, 1):
    v = merged.get(k)
    if not v:
        print("  [%2d] %-20s  (未抓取)" % (i, k)); other += 1; continue
    st = v.get("status")
    if st == "OK":
        ok += 1
        print("  [%2d] %-20s OK   docid=%s" % (i, k, v.get("docid", "")))
    elif st == "ZERO_RESULTS":
        zero += 1
        print("  [%2d] %-20s ZERO_RESULTS (非 IEEE)" % (i, k))
    else:
        other += 1
        print("  [%2d] %-20s %s" % (i, k, st))

print("\n汇总: OK=%d  ZERO=%d  其他/未抓=%d  共 %d" % (ok, zero, other, len(keys)))

json.dump(merged, open("output/audit_20260921/harvest_merged.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\n已保存 harvest_merged.json")
