import json, re

h = json.load(open("output/audit_20260921/harvest_merged.json", encoding="utf-8"))
src = open("ICASSP2027投稿/ICASSP2027_DualTeacher/main.tex", encoding="utf-8", errors="ignore").read()
bib = src.split("\\begin{thebibliography}")[1]

MISSING = ["mib2020", "plop2021", "openscene2023", "pla2023", "openmask3d2023", "scannet200"]

def tex_entry(key):
    m = re.search(r"\\bibitem\{" + re.escape(key) + r"\}(.*?)(?=\n\s*(?:%[^\n]*\n\s*)*\\bibitem|\n\\end\{thebibliography\})", bib, re.S)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else "(未找到)"

for k in MISSING:
    print("=" * 84)
    print("【%s】" % k)
    print("  .tex  : %s" % tex_entry(k)[:300])
    v = h.get(k)
    if not v:
        print("  OFFICIAL: (无记录)")
        continue
    st = v.get("status")
    print("  status: %s   docid=%s" % (st, v.get("docid", "")))
    cr = v.get("cite_raw", "")
    if cr:
        # 剥掉弹窗标签
        c = re.sub(r"^.*?Copy\s*", "", cr, flags=re.S)
        c = re.sub(r"\nkeywords:.*$", "", c, flags=re.S)
        print("  OFFICIAL: %s" % re.sub(r"\s+", " ", c).strip()[:320])
    print("  published_in: %s" % v.get("published_in", ""))
    print("  doi: %s" % v.get("doi", ""))
