import pymupdf, re, json, os

cands = json.load(open("output/audit_20260921/prec/cands.json", encoding="utf-8"))
print("%-14s %-4s %-8s %-8s %-8s %-8s %s" % ("arXiv id", "pg", "EthSec", "ethic*", "COI", "ACK", "comment"))
print("-" * 116)
rows = []
for c in cands:
    p = c["pdf"]
    if not os.path.exists(p) or os.path.getsize(p) < 1000:
        continue
    doc = pymupdf.open(p)
    flat = re.sub(r"\s+", " ", "\n".join(pg.get_text() for pg in doc))
    aid = c["id"].rsplit("/", 1)[-1]
    ethics_sec = len(re.findall(r"compliance\s+with\s+ethical\s+standards", flat, re.I))
    ethic = len(re.findall(r"ethic", flat, re.I))
    # COI: 只在声明语境里算
    coi = len(re.findall(r"conflict[s]? of interest|interests? to disclose|no (?:relevant )?(?:financial|nonfinancial)", flat, re.I))
    ack = len(re.findall(r"acknowledg", flat, re.I))
    rows.append({"id": aid, "pages": doc.page_count, "ethics_section": ethics_sec,
                 "ethic": ethic, "coi_stmt": coi, "ack": ack, "comment": c["comment"]})
    print("%-14s %-4d %-8d %-8d %-8d %-8d %s" % (aid, doc.page_count, ethics_sec, ethic, coi, ack, c["comment"][:40]))

n = len(rows)
print("\n=== 汇总 (n=%d 篇声称 ICASSP 2026 录用) ===" % n)
print("  有 'Compliance with Ethical Standards' 节 : %d / %d" % (sum(1 for r in rows if r["ethics_section"]), n))
print("  全文出现 ethic* 字样                       : %d / %d" % (sum(1 for r in rows if r["ethic"]), n))
print("  有利益冲突/无利益声明                      : %d / %d" % (sum(1 for r in rows if r["coi_stmt"]), n))
print("  有致谢节(Acknowledg*)                      : %d / %d" % (sum(1 for r in rows if r["ack"]), n))
json.dump(rows, open("output/audit_20260921/prec/scan2.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
