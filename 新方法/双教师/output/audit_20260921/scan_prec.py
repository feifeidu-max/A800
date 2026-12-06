import pymupdf, re, json, os

cands = json.load(open("output/audit_20260921/prec/cands.json", encoding="utf-8"))
print("%-14s %-4s %-9s %-9s %-9s %-9s %s" % (
    "arXiv id", "pg", "Ethical", "ethic*", "conflict", "ACK", "comment"))
print("-" * 118)
rows = []
for c in cands:
    p = c["pdf"]
    if not os.path.exists(p) or os.path.getsize(p) < 1000:
        print("%-14s  DOWNLOAD FAILED" % c["id"].rsplit("/", 1)[-1])
        continue
    try:
        doc = pymupdf.open(p)
    except Exception as e:
        print("%-14s  OPEN FAIL %s" % (c["id"].rsplit("/", 1)[-1], e))
        continue
    full = "\n".join(pg.get_text() for pg in doc)
    flat = re.sub(r"\s+", " ", full)
    a = len(re.findall(r"Compliance with Ethical Standards", flat, re.I))
    b = len(re.findall(r"ethic", flat, re.I))
    d = len(re.findall(r"conflict", flat, re.I))
    e = len(re.findall(r"[Aa]cknowledg", flat))
    aid = c["id"].rsplit("/", 1)[-1]
    rows.append({"id": aid, "pages": doc.page_count, "ethics_section": a,
                 "ethic": b, "conflict": d, "ack": e, "comment": c["comment"]})
    print("%-14s %-4d %-9d %-9d %-9d %-9d %s" % (aid, doc.page_count, a, b, d, e, c["comment"][:46]))

print("\n=== 汇总 ===")
n = len(rows)
print("样本数: %d" % n)
print("含 'Compliance with Ethical Standards' 一节: %d / %d" % (sum(1 for r in rows if r["ethics_section"]), n))
print("全文出现 ethic* 字样:            %d / %d" % (sum(1 for r in rows if r["ethic"]), n))
print("全文出现 conflict 字样:          %d / %d" % (sum(1 for r in rows if r["conflict"]), n))
print("含致谢(Acknowledg*):             %d / %d" % (sum(1 for r in rows if r["ack"]), n))
json.dump(rows, open("output/audit_20260921/prec/scan.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
