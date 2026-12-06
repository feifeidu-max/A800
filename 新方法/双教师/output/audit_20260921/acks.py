import pymupdf, re, json, os

cands = {c["id"].rsplit("/", 1)[-1]: c["pdf"] for c in
         json.load(open("output/audit_20260921/prec/cands.json", encoding="utf-8"))}
rows = json.load(open("output/audit_20260921/prec/scan2.json", encoding="utf-8"))
have = [r["id"] for r in rows if r["ack"]]

for aid in have:
    doc = pymupdf.open(cands[aid])
    flat = re.sub(r"\s+", " ", "\n".join(p.get_text() for p in doc))
    m = re.search(r"(A\s?C\s?K\s?N\s?O\s?W\s?L\s?E\s?D\s?G\s?E?\s?M\s?E\s?N\s?T\s?S?)\s*(.{40,700}?)(?=\s*\d+\.\s+REFERENCES|\s*REFERENCES|\Z)",
                  flat, re.I)
    print("=" * 100)
    print("%s   (pages=%d)" % (aid, doc.page_count))
    print("-" * 100)
    print(m.group(0)[:760] if m else "(regex miss)")
print("=" * 100)
print("\n=== 这 10 篇里，有没有任何一篇写了 'no competing interests' 之类 ===")
for aid, pdf in cands.items():
    if not os.path.exists(pdf) or os.path.getsize(pdf) < 1000:
        continue
    doc = pymupdf.open(pdf)
    flat = re.sub(r"\s+", " ", "\n".join(p.get_text() for p in doc))
    hits = re.findall(r"[^.]{0,80}(?:competing interest|no interests|nothing to disclose|declare no|no conflict)[^.]{0,80}", flat, re.I)
    if hits:
        print("  %s -> %s" % (aid, hits[:2]))
