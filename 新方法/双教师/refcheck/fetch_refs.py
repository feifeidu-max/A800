# -*- coding: utf-8 -*-
"""Batch-verify the 25 references of the ICASSP paper.
Sources: Crossref (IEEE's official deposit registry), DBLP, arXiv, PMLR, NeurIPS.
"""
import json
import time
import urllib.parse
import urllib.request

UA = "Mozilla/5.0 (compatible; ref-checker/1.0)"


def get(url, timeout=30):
    req = urllib.request.Request(url, headers={
        "User-Agent": UA, "Accept-Encoding": "identity", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return json.loads(raw.decode("utf-8", "replace"))


def crossref(title, author=None, rows=3):
    q = title + (" " + author if author else "")
    url = ("https://api.crossref.org/works?rows=%d"
           "&query.bibliographic=%s" % (rows, urllib.parse.quote(q)))
    try:
        d = get(url)
    except Exception as e:
        return [{"error": str(e)}]
    out = []
    for it in d.get("message", {}).get("items", []):
        au = it.get("author", [])
        names = ", ".join(
            (a.get("given", "") + " " + a.get("family", "")).strip() for a in au[:4]
        )
        date = it.get("published", {}).get("date-parts", [[None]])[0]
        out.append({
            "title": (it.get("title") or [""])[0],
            "authors": names + (" et al." if len(au) > 4 else ""),
            "venue": (it.get("container-title") or it.get("proceedings-title") or [""])[0],
            "vol": it.get("volume"), "issue": it.get("issue"), "page": it.get("page"),
            "year": date[0] if date else None,
            "doi": it.get("DOI"), "type": it.get("type"),
        })
    return out


def dblp(title, rows=6):
    url = "https://dblp.org/search/publ/api?format=json&h=%d&q=%s" % (
        rows, urllib.parse.quote(title))
    try:
        d = get(url)
    except Exception as e:
        return [{"error": str(e)}]
    hits = d.get("result", {}).get("hits", {}).get("hit", [])
    out = []
    for h in hits:
        info = h.get("info", {})
        au = info.get("authors", {}).get("author", [])
        if isinstance(au, dict):
            au = [au]
        names = ", ".join(
            (a.get("text", "") if isinstance(a, dict) else str(a)) for a in au)
        out.append({
            "title": info.get("title"),
            "authors": names,
            "venue": info.get("venue"), "year": info.get("year"),
            "vol": info.get("volume"), "pages": info.get("pages"),
            "doi": info.get("doi"), "type": info.get("type"),
            "ee": info.get("ee"),
        })
    return out


REFS = [
    ("1 guo2021survey", "Deep learning for 3D point clouds: A survey", "Guo"),
    ("2 lu2020survey", "Deep learning for 3D point cloud understanding: A survey", "Lu"),
    ("3 pointnetpp", "PointNet++: Deep hierarchical feature learning on point sets in a metric space", "Qi"),
    ("4 kpconv", "KPConv: Flexible and deformable convolution for point clouds", "Thomas"),
    ("5 ptv3", "Point Transformer V3: Simpler, faster, stronger", "Wu"),
    ("6 mask3d", "Mask3D: Mask transformer for 3D semantic instance segmentation", "Schult"),
    ("7 oneformer3d", "OneFormer3D: One transformer for unified point cloud segmentation", "Kolodiazhnyi"),
    ("8 scannet", "ScanNet: Richly-annotated 3D reconstructions of indoor scenes", "Dai"),
    ("9 scannetpp", "ScanNet++: A high-fidelity dataset of 3D indoor scenes", "Yeshwanth"),
    ("10 gfsvl", "Generalized few-shot 3D point cloud segmentation with vision-language model", "An"),
    ("11 hop3d", "Learning hierarchical orthogonal prototypes for generalized few-shot 3D point cloud segmentation", "Zhao"),
    ("12 kirkpatrick2017", "Overcoming catastrophic forgetting in neural networks", "Kirkpatrick"),
    ("13 attmpti", "Few-shot 3D point cloud semantic segmentation", "Zhao"),
    ("14 snell2017", "Prototypical networks for few-shot learning", "Snell"),
    ("15 coseg", "Rethinking few-shot 3D point cloud semantic segmentation", "An"),
    ("16 gw", "Generalized few-shot point cloud segmentation via geometric words", "Xu"),
    ("17 pifs", "Prototype-based incremental few-shot segmentation", "Cermelli"),
    ("18 he2023tip", "Prototype adaption and projection for few- and zero-shot 3D point cloud semantic segmentation", "He"),
    ("19 clip", "Learning transferable visual models from natural language supervision", "Radford"),
    ("20 regionplc", "RegionPLC: Regional point-language contrastive learning for open-world 3D scene understanding", "Yang"),
    ("21 open3dis", "Open3DIS: Open-vocabulary 3D instance segmentation with 2D mask guidance", "Nguyen"),
    ("22 an2025multimodal", "Multimodality helps few-shot 3D point cloud semantic segmentation", "An"),
    ("23 groundedsam", "Grounded SAM: Assembling open-world models for diverse visual tasks", "Ren"),
    ("24 sam", "Segment Anything", "Kirillov"),
    ("25 isbnet", "ISBNet: A 3D point cloud instance segmentation network with instance-aware sampling and box-aware dynamic convolution", "Ngo"),
]

result = {}
for key, title, author in REFS:
    entry = {"query_title": title}
    entry["crossref"] = crossref(title, author)
    time.sleep(0.4)
    entry["dblp"] = dblp(title)
    time.sleep(0.4)
    result[key] = entry
    print("done:", key, flush=True)

with open(r"C:\Ai\a800\新方法\双教师\refcheck\refs_raw.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=1)
print("ALL DONE")
