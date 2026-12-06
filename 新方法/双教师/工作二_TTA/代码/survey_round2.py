# -*- coding: utf-8 -*-
"""第二轮：补充检索 + Semantic Scholar 批量元数据（venue / 引用数）。"""
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

NS = {"a": "http://www.w3.org/2005/Atom"}

QUERIES = [
    ('TTA-imbalance', 'all:"test-time adaptation" AND all:"class imbalance"'),
    ('TTA-longtail', 'all:"test-time adaptation" AND all:"long-tailed"'),
    ('TTA-prototype-3D', 'all:"test-time" AND all:"prototype" AND all:"point cloud"'),
    ('GFS-TTA', 'all:"generalized few-shot" AND all:"test-time"'),
    ('transductive-3D', 'all:"transductive" AND all:"point cloud"'),
    ('OV3D-seg', 'all:"open-vocabulary" AND all:"3D point cloud" AND all:"segmentation"'),
    ('TTA-cache', 'all:"test-time adaptation" AND all:"cache"'),
    ('TTA-when', 'all:"when to adapt" OR all:"adaptation cost"'),
]

IDS = [
    "2610.26909", "2607.15331", "2603.19788", "2503.16282", "2603.06572",
    "2601.01456", "2512.08253", "2509.13907", "2611.01682", "2610.21367",
    "2606.12939", "2604.21360", "2603.22070", "2511.15311", "2608.18479",
    "2609.02507", "2608.29923", "2606.30937", "2604.01589", "2605.17743",
    "2609.37602", "2604.10950", "2106.07971", "2208.05117", "2306.03536",
    "2402.02412", "2309.06419", "2203.13591",
]


def arxiv_fetch(q, n=10):
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode({
        "search_query": q, "start": 0, "max_results": n,
        "sortBy": "submittedDate", "sortOrder": "descending"})
    req = urllib.request.Request(url, headers={"User-Agent": "lit-survey/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def parse(xb):
    root = ET.fromstring(xb)
    out = []
    for e in root.findall("a:entry", NS):
        aid = e.findtext("a:id", "", NS).split("/abs/")[-1]
        title = " ".join(e.findtext("a:title", "", NS).split())
        pub = e.findtext("a:published", "", NS)[:10]
        summ = " ".join(e.findtext("a:summary", "", NS).split())
        out.append((aid, pub, title, summ))
    return out


for tag, q in QUERIES:
    print("=" * 100)
    print("[%s] %s" % (tag, q))
    try:
        items = parse(arxiv_fetch(q))
    except Exception as exc:
        print("  !! 失败:", exc)
        time.sleep(5)
        continue
    for aid, pub, title, summ in items:
        print("- %s | %s | arXiv:%s" % (pub, title[:115], aid))
        print("   %s" % summ[:360])
    time.sleep(3)

print("=" * 100)
print("[S2] 批量元数据（venue / 引用数）")
body = json.dumps({"ids": ["ARXIV:%s" % i for i in IDS]}).encode()
req = urllib.request.Request(
    "https://api.semanticscholar.org/graph/v1/paper/batch"
    "?fields=title,venue,year,citationCount,externalIds",
    data=body, headers={"Content-Type": "application/json",
                        "User-Agent": "lit-survey/1.0"})
for attempt in range(4):
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            rows = json.load(r)
        break
    except Exception as exc:
        print("  retry %d: %s" % (attempt + 1, exc))
        time.sleep(15)
else:
    rows = []

for i, row in zip(IDS, rows or []):
    if not row:
        print("arXiv:%-12s (无 S2 记录)" % i)
        continue
    print("arXiv:%-12s | %-4s | cites=%-5s | %-45s | %s" % (
        i, row.get("year"), row.get("citationCount"),
        (row.get("venue") or "")[:45], (row.get("title") or "")[:80]))
