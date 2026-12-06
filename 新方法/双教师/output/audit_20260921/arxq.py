import urllib.request, urllib.parse, re, json
q = urllib.parse.quote('co:"ICASSP 2026"')
url = "http://export.arxiv.org/api/query?search_query=%s&start=0&max_results=40&sortBy=submittedDate&sortOrder=descending" % q
raw = urllib.request.urlopen(url, timeout=60).read().decode("utf-8", "ignore")
entries = re.findall(r"<entry>(.*?)</entry>", raw, re.S)
out = []
for e in entries:
    idm = re.search(r"<id>(.*?)</id>", e)
    ti = re.search(r"<title>(.*?)</title>", e, re.S)
    cm = re.search(r'<arxiv:comment[^>]*>(.*?)</arxiv:comment>', e, re.S)
    if not idm: continue
    out.append({"id": idm.group(1).strip(),
                "title": re.sub(r"\s+", " ", ti.group(1)).strip() if ti else "",
                "comment": re.sub(r"\s+", " ", cm.group(1)).strip() if cm else ""})
print(json.dumps(out, ensure_ascii=False, indent=1)[:3000])
print("\ncount:", len(out))
