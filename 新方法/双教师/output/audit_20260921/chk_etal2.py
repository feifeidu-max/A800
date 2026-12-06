import json, re

h = json.load(open("output/audit_20260921/harvest_merged.json", encoding="utf-8"))
src = open("ICASSP2027投稿/ICASSP2027_DualTeacher/main.tex", encoding="utf-8", errors="ignore").read()
bib = src.split("\\begin{thebibliography}")[1]
keys = re.findall(r"\\bibitem\{([^}]*)\}", bib)

# 权威作者数（来自本次各渠道核实）
OFFICIAL_AUTHORS = {
    "guo2021survey": 6, "lu2020survey": 2, "pointnetpp": 4, "kpconv": 6, "ptv3": 9,
    "mask3d": 6, "oneformer3d": 4, "scannet": 6, "scannetpp": 4, "gfsvl": 7,
    "hop3d": 6, "kirkpatrick2017": 14, "mib2020": 5, "plop2021": 4, "snell2017": 3,
    "attmpti": 3, "coseg": 8, "gw": 4, "pifs": 5, "he2023tip": 4, "clip": 12,
    "regionplc": 5, "open3dis": 7, "groundedsam": 17, "sam": 12, "isbnet": 3,
    "openscene2023": 6, "pla2023": 6, "openmask3d2023": 6, "an2025multimodal": 8,
    "scannet200": 3,
}

def tex_entry(key):
    m = re.search(r"\\bibitem\{" + re.escape(key) + r"\}(.*?)(?=\n\s*(?:%[^\n]*\n\s*)*\\bibitem|\n\\end\{thebibliography\})", bib, re.S)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""

print("%-4s %-20s %-6s %-8s %-6s %s" % ("#", "key", "官方人数", "本稿用法", "应然", "判定"))
print("-" * 78)
bad = []
for i, k in enumerate(keys, 1):
    n = OFFICIAL_AUTHORS.get(k)
    e = tex_entry(k)
    uses_etal = " et al." in e or " et al.," in e
    if n is None:
        print("%-4d %-20s %-6s %-8s %-6s %s" % (i, k, "?", "et al." if uses_etal else "全列", "?", "需人工"))
        continue
    should_etal = n > 6
    ok = (uses_etal == should_etal)
    if not ok:
        bad.append(k)
    print("%-4d %-20s %-6d %-8s %-6s %s" % (
        i, k, n, "et al." if uses_etal else "全列",
        "et al." if should_etal else "全列", "✅" if ok else "❌ 不符"))

print("\n不符条目: %s" % (bad if bad else "无"))
