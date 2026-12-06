# -*- coding: utf-8 -*-
"""Query OpenAlex for the 25 references (covers IEEE, NeurIPS, PMLR, ICLR, BMVC, arXiv)."""
import json, re, time, urllib.parse, urllib.request

UA = "Mozilla/5.0 (compatible; ref-checker/1.0)"


def get(url, timeout=40):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "identity"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def norm(s):
    s = (s or "").lower().replace("&", " and ")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s).split())


def sim(a, b):
    A, B = set(norm(a).split()), set(norm(b).split())
    return len(A & B) / len(A | B) if A and B else 0.0


def openalex(title):
    url = ("https://api.openalex.org/works?per-page=6&filter=title.search:%s"
           "&select=id,doi,title,display_name,publication_year,biblio,authorships,"
           "primary_location,type" % urllib.parse.quote(title))
    try:
        d = get(url)
    except Exception as e:
        return [{"error": str(e)}]
    out = []
    for w in d.get("results", []):
        au = [a.get("author", {}).get("display_name", "") for a in w.get("authorships", [])]
        b = w.get("biblio", {}) or {}
        pl = w.get("primary_location", {}) or {}
        src = (pl.get("source") or {}).get("display_name")
        out.append({
            "title": w.get("title"),
            "authors": ", ".join(au[:4]) + (" et al." if len(au) > 4 else ""),
            "n_authors": len(au),
            "venue": src,
            "year": w.get("publication_year"),
            "vol": b.get("volume"), "issue": b.get("issue"),
            "first": b.get("first_page"), "last": b.get("last_page"),
            "doi": w.get("doi"), "type": w.get("type"),
            "sim": round(sim(title, w.get("title") or ""), 3),
        })
    out.sort(key=lambda x: -x["sim"])
    return out


REFS = json.load(open(r"C:\Ai\a800\新方法\双教师\refcheck\refs_query.json", encoding="utf-8"))

res = {}
for key, title in REFS:
    res[key] = openalex(title)
    print("done:", key, flush=True)
    time.sleep(0.3)

json.dump(res, open(r"C:\Ai\a800\新方法\双教师\refcheck\openalex_raw.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("ALL DONE")
