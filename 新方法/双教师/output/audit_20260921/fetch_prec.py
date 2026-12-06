import re, json, os, time, subprocess, sys

xml = open("output/audit_20260921/prec/arx.xml", encoding="utf-8", errors="ignore").read()
entries = re.findall(r"<entry>(.*?)</entry>", xml, re.S)
rows = []
for e in entries:
    idm = re.search(r"<id>(.*?)</id>", e)
    ti = re.search(r"<title>(.*?)</title>", e, re.S)
    cm = re.search(r'<arxiv:comment[^>]*>(.*?)</arxiv:comment>', e, re.S)
    if not idm:
        continue
    comment = re.sub(r"\s+", " ", cm.group(1)).strip() if cm else ""
    if "ICASSP 2026" not in comment:
        continue
    rows.append({
        "id": idm.group(1).strip(),
        "title": re.sub(r"\s+", " ", ti.group(1)).strip() if ti else "",
        "comment": comment,
    })

print("ICASSP 2026 candidates:", len(rows))
os.makedirs("output/audit_20260921/prec", exist_ok=True)
results = []
for i, r in enumerate(rows[:10], 1):
    aid = r["id"].rsplit("/", 1)[-1]
    pdf = "output/audit_20260921/prec/%s.pdf" % aid
    if not os.path.exists(pdf):
        subprocess.run(["curl", "-sL", "--noproxy", "*", "-A", "Mozilla/5.0",
                        "https://arxiv.org/pdf/%s" % aid, "-o", pdf], check=False)
        time.sleep(2)
    size = os.path.getsize(pdf) if os.path.exists(pdf) else 0
    r["pdf"] = pdf
    r["bytes"] = size
    results.append(r)
    print("  [%d] %s  %s bytes  %s" % (i, aid, size, r["comment"][:70]))

json.dump(results, open("output/audit_20260921/prec/cands.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
