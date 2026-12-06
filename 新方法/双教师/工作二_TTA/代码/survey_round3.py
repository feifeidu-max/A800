# -*- coding: utf-8 -*-
"""第三轮：经典 TTA 基线（正确 arXiv ID）+ SFDA / 综述 / 少样本测试时文献。"""
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

NS = {"a": "http://www.w3.org/2005/Atom"}

QUERIES = [
    ('SFDA-3D', 'all:"source-free" AND all:"point cloud" AND all:"segmentation"'),
    ('TTA-survey', 'all:"test-time adaptation" AND all:"survey"'),
    ('TTA-prototype-seg', 'all:"test-time adaptation" AND all:"prototype" AND all:"semantic segmentation"'),
    ('FS-TTA', 'all:"few-shot" AND all:"test-time adaptation"'),
    ('active-TTA', 'all:"active test-time adaptation"'),
    ('GFS-3D-2026', 'all:"generalized few-shot" AND all:"3D"'),
]

CLASSICS = {
    "2006.10726": "TENT: Fully Test-Time Adaptation by Entropy Minimization (ICLR 2021)",
    "1909.13231": "Test-Time Training with Self-Supervision (ICML 2020)",
    "2107.09293": "TTT++: When Does Self-Supervised Test-Time Training Fail or Thrive? (NeurIPS 2021)",
    "2203.13591": "CoTTA: Continual Test-Time Domain Adaptation (CVPR 2022)",
    "2208.05117": "NOTE: Robust Continual Test-time Adaptation Against Temporal Correlation (NeurIPS 2022)",
    "2204.02610": "DUA: Efficient Test-Time Model Adaptation without Forgetting (ICML 2022)",
    "2302.12400": "SAR: Towards Stable Test-Time Adaptation in Dynamic Wild World (ICLR 2023)",
    "2303.13899": "RoTTA: Robust Test-Time Adaptation in Dynamic Scenarios (CVPR 2023)",
    "2306.03536": "On Pitfalls of Test-Time Adaptation (ICML 2023)",
    "2403.07366": "DeYO: Entropy is Not Enough for Test-Time Adaptation (ICLR 2025)",
    "2503.12297": "Test-Time Adaptation: A Survey (2025)",
}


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
        print("   %s" % summ[:340])
    time.sleep(3)

print("=" * 100)
print("[S2] 经典 TTA 元数据")
ids = list(CLASSICS)
body = json.dumps({"ids": ["ARXIV:%s" % i for i in ids]}).encode()
req = urllib.request.Request(
    "https://api.semanticscholar.org/graph/v1/paper/batch"
    "?fields=title,venue,year,citationCount",
    data=body, headers={"Content-Type": "application/json",
                        "User-Agent": "lit-survey/1.0"})
rows = []
for attempt in range(4):
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            rows = json.load(r)
        break
    except Exception as exc:
        print("  retry %d: %s" % (attempt + 1, exc))
        time.sleep(15)

for i, row in zip(ids, rows or []):
    if not row:
        print("arXiv:%-12s | (S2 无记录) | %s" % (i, CLASSICS[i]))
        continue
    print("arXiv:%-12s | %-4s | cites=%-5s | %-38s | %s" % (
        i, row.get("year"), row.get("citationCount"),
        (row.get("venue") or "")[:38], (row.get("title") or "")[:75]))
