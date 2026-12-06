import json, re

g = json.load(open("output/audit_20260921/gs_harvest.json", encoding="utf-8"))
print("GS 条目数: %d" % len(g))
for k in ["lu2020survey", "kirkpatrick2017", "mib2020"]:
    v = g.get(k)
    print("=" * 84)
    print("【%s】" % k)
    if not v:
        print("  (无数据)"); continue
    for kk in ("status", "match", "gs_title", "gs_venue", "gs_year"):
        if kk in v:
            print("  %-10s %s" % (kk, v[kk]))
    c = v.get("cite_text") or v.get("cite") or ""
    print("  cite_text: %s" % re.sub(r"\s+", " ", str(c))[:600])
    print("  全部字段: %s" % list(v.keys()))
