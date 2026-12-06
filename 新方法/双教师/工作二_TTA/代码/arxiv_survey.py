# -*- coding: utf-8 -*-
"""arXiv 批量检索：为第二工作（GFS-PCS 测试时自适应）做文献调研。
输出：标题 / 日期 / arXiv ID / 摘要前 500 字。
"""
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

NS = {"a": "http://www.w3.org/2005/Atom"}

QUERIES = [
    ('TTA-3D', 'all:"test-time adaptation" AND all:"point cloud"'),
    ('TTA-seg', 'all:"test-time adaptation" AND all:"semantic segmentation"'),
    ('TTT-seg', 'all:"test-time training" AND all:"segmentation"'),
    ('GFS-PCS', 'all:"generalized few-shot" AND all:"point cloud"'),
    ('FS-3D', 'all:"few-shot" AND all:"3D point cloud" AND all:"segmentation"'),
    ('transductive-FSS', 'all:"transductive" AND all:"few-shot" AND all:"segmentation"'),
    ('proto-3D', 'all:"prototype" AND all:"few-shot" AND all:"point cloud"'),
    ('OV-3D-TTA', 'all:"open-vocabulary" AND all:"3D" AND all:"test-time"'),
]

MAX = 12


def fetch(q, max_results=MAX):
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode({
        "search_query": q,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    })
    req = urllib.request.Request(url, headers={"User-Agent": "lit-survey/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def parse(xml_bytes):
    root = ET.fromstring(xml_bytes)
    out = []
    for e in root.findall("a:entry", NS):
        aid = e.findtext("a:id", default="", namespaces=NS).split("/abs/")[-1]
        title = " ".join(e.findtext("a:title", default="", namespaces=NS).split())
        pub = e.findtext("a:published", default="", namespaces=NS)[:10]
        summ = " ".join(e.findtext("a:summary", default="", namespaces=NS).split())
        cats = [c.get("term") for c in e.findall("a:category", NS)]
        out.append((aid, pub, title, summ, cats))
    return out


seen = set()
for tag, q in QUERIES:
    print("=" * 100)
    print("[%s] %s" % (tag, q))
    try:
        items = parse(fetch(q))
    except Exception as exc:
        print("  !! 查询失败:", exc)
        time.sleep(4)
        continue
    for aid, pub, title, summ, cats in items:
        if aid in seen:
            continue
        seen.add(aid)
        print("- %s | %s | arXiv:%s" % (pub, title[:120], aid))
        print("   %s" % summ[:420])
    time.sleep(3)
print("\n总计去重后条目:", len(seen))
