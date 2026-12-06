import json, re

h = json.load(open("output/audit_20260921/harvest_31.json", encoding="utf-8"))
got = {k: v.get("status") for k, v in h.items()} if isinstance(h, dict) else None
print("harvest 条目数: %d" % len(h))
for k, v in (h.items() if isinstance(h, dict) else []):
    print("  %-20s %-16s docid=%s" % (k, v.get("status"), v.get("docid", "")))

# 从 tex 里提取全部 bibitem key
src = open("ICASSP2027投稿/ICASSP2027_DualTeacher/main.tex", encoding="utf-8", errors="ignore").read()
bib = src.split("\\begin{thebibliography}")[1]
keys = re.findall(r"\\bibitem\{([^}]*)\}", bib)
print("\ntex 里的 bibitem: %d 条" % len(keys))
print("  %s" % keys)

if isinstance(h, dict):
    missing = [k for k in keys if k not in h]
    print("\n未被 harvest 的 key: %d 条" % len(missing))
    for k in missing:
        print("  - %s" % k)
