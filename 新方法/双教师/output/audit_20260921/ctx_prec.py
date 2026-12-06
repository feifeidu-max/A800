import pymupdf, re, json, os

cands = {c["id"].rsplit("/", 1)[-1]: c["pdf"] for c in
         json.load(open("output/audit_20260921/prec/cands.json", encoding="utf-8"))}

print("=== 'conflict' 出现的上下文（判断是不是利益冲突声明）===")
for aid in ["2609.02277v1", "2608.23974v1", "2606.20156v1"]:
    doc = pymupdf.open(cands[aid])
    flat = re.sub(r"\s+", " ", "\n".join(p.get_text() for p in doc))
    hits = [flat[max(0, m.start() - 60):m.start() + 60] for m in re.finditer(r"conflict", flat, re.I)]
    print("--- %s (%d hits)" % (aid, len(hits)))
    for h in hits[:4]:
        print("     ...%s..." % h)

print("\n=== 最后一页结构抽样（看有没有声明类小节）===")
for aid in ["2609.00951v1", "2608.25794v1", "2607.04826v1", "2606.27543v1", "2606.20156v1"]:
    doc = pymupdf.open(cands[aid])
    last = doc[doc.page_count - 1].get_text()
    heads = re.findall(r"(?m)^\s*(\d+\.\s+[A-Z][A-Z \-]{3,40})$", last)
    print("  %s  last-page section heads: %s" % (aid, heads if heads else "(none matched)"))
    print("        first 90 chars: %r" % re.sub(r"\s+", " ", last)[:90])
