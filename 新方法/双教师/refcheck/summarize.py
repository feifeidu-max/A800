# -*- coding: utf-8 -*-
import json, re, sys

def norm(s):
    s = (s or "").lower()
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())

def sim(a, b):
    A, B = set(norm(a).split()), set(norm(b).split())
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)

with open(r"C:\Ai\a800\新方法\双教师\refcheck\refs_raw.json", encoding="utf-8") as f:
    data = json.load(f)

for key, e in data.items():
    qt = e["query_title"]
    print("=" * 100)
    print("REF", key)
    cr = e["crossref"]
    cr = [c for c in cr if "error" not in c]
    cr.sort(key=lambda c: -sim(qt, c.get("title", "")))
    for c in cr[:2]:
        if sim(qt, c.get("title", "")) < 0.3:
            continue
        print("  [CR] %.2f | %s" % (sim(qt, c.get("title", "")), c.get("title")))
        print("       %s | %s | vol %s no %s pp %s | %s | doi:%s | %s" % (
            c.get("authors"), c.get("venue"), c.get("vol"), c.get("issue"),
            c.get("page"), c.get("year"), c.get("doi"), c.get("type")))
    db = e["dblp"]
    db = [d for d in db if "error" not in d]
    db.sort(key=lambda d: -sim(qt, d.get("title", "")))
    for d in db[:2]:
        if sim(qt, d.get("title", "")) < 0.3:
            continue
        print("  [DB] %.2f | %s" % (sim(qt, d.get("title", "")), d.get("title")))
        print("       %s | %s | %s | vol %s | pp %s | doi:%s | %s" % (
            d.get("authors"), d.get("venue"), d.get("year"), d.get("vol"),
            d.get("pages"), d.get("doi"), d.get("ee")))
