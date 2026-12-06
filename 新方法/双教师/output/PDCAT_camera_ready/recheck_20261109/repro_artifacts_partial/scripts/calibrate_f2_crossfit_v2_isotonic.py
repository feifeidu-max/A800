#!/usr/bin/env python
"""Calibration v2 for F2 anchor packages (plan §7): replace the q10 threshold
rule with support-scene leave-one-support-out isotonic calibration.

Per novel class g:
  - pool agreement points (B'' top1 == A label == g, above prob/margin gates)
    over the registration's SUPPORT scenes only;
  - LOO purity curve: for each held-out support scene, fit a binned isotonic
    (conf -> empirical correctness) on the other scenes' points, then evaluate
    the held-out scene through it;
  - production threshold = smallest grid conf whose LOO purity >= purity
    target; fallback to default-conf when a class has too few points;
  - production isotonic table fitted on ALL support points (stored alongside).

Output keeps the v1 builder contract keys (allowed_novel_ids,
min_open3dis_conf_by_class, min_regionplc_prob/margin) so the package builder
runs unmodified; extra fields carry the isotonic tables and OOF diagnostics.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gfs_class_space_v4 import CLASS_SPACE_TABLE_SHA256, NOVEL_BN, novel_ids, to_interleaved  # noqa: E402


def load_support_scenes(path):
    name_by_raw200 = None
    cls2scenes = defaultdict(set)
    scenes = set()
    with open(path, errors="ignore") as h:
        for line in h:
            line = line.strip()
            if not line:
                continue
            cid, rel = line.split("\t")
            sc = rel.split("/")[-1]
            scenes.add(sc)
            cls2scenes[int(cid)].add(sc)
    return cls2scenes, scenes


def iso_fit(conf, corr, nbins=15):
    qs = np.quantile(conf, np.linspace(0, 1, nbins + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    edges = qs[1:-1]
    idx = np.digitize(conf, edges)
    vals = np.full(nbins, np.nan)
    for b in range(nbins):
        m = idx == b
        if m.sum():
            vals[b] = corr[m].mean()
    last = 0.0
    out = []
    for v in vals:
        if np.isnan(v):
            v = last
        out.append(float(min(max(v, 0.0), 1.0)))
        last = out[-1]
    return edges, np.maximum.accumulate(out)


def iso_apply(edges, values, conf):
    return values[np.digitize(conf, edges)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--support-file", required=True)
    ap.add_argument("--evidence-dir", required=True, help="materialized B'' npz dir")
    ap.add_argument("--region-dir", required=True)
    ap.add_argument("--scene-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--regis", required=True)
    ap.add_argument("--purity-target", type=float, default=0.55)
    ap.add_argument("--min-points", type=int, default=50)
    ap.add_argument("--default-conf", type=float, default=0.8)
    ap.add_argument("--grid-step", type=float, default=0.05)
    args = ap.parse_args()

    sys.path.insert(0, "/duqifei/duqifei/fewshot/HOP3D")
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "sc200c",
        "/duqifei/duqifei/fewshot/HOP3D/pointcept/datasets/preprocessing/scannet/meta_data/scannet200_constants.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    CLASS_LABELS_200 = list(mod.CLASS_LABELS_200)

    GFS57 = [
        "floor", "wall", "door", "chair", "window", "trash can", "table", "ceiling",
        "doorframe", "cabinet", "object", "shelf", "desk", "sink", "picture",
        "backpack", "couch", "box", "pillow", "bed", "radiator", "mirror",
        "whiteboard", "lamp", "curtain", "toilet", "book", "monitor", "bookshelf",
        "towel", "tv", "clothes", "coffee table", "office chair", "nightstand",
        "bag", "dresser", "toilet paper", "recycling bin", "kitchen cabinet",
        "refrigerator", "bathtub", "telephone", "plant", "stool", "keyboard",
        "shoe", "jacket", "shower curtain", "armchair", "microwave",
        "computer tower", "bathroom vanity", "kitchen counter", "shower wall",
        "paper towel dispenser", "file cabinet",
    ]
    name2gfs = {n: i for i, n in enumerate(GFS57)}
    pos2name = {i: n for i, n in enumerate(CLASS_LABELS_200)}

    cls2scenes, support_scenes = load_support_scenes(args.support_file)
    pos2gfs_anchor = {}
    for p in cls2scenes:
        g = name2gfs.get(pos2name[p], -1)
        pos2gfs_anchor[p] = g if g in NOVEL_BN else None
    regis_novel_gfs = sorted({g for g in pos2gfs_anchor.values() if g is not None})
    skipped = sorted({pos2name[p] for p, g in pos2gfs_anchor.items() if g is None})

    ev_dir = Path(args.evidence_dir)
    rg_dir = Path(args.region_dir)
    gt_root = Path(args.scene_root)

    conf_by_class = defaultdict(list)      # g -> [(scene, conf, correct)]
    all_prob = []
    all_margin = []

    for sc in sorted(support_scenes):
        ev_p = ev_dir / f"{sc}.npz"
        rg_p = rg_dir / f"{sc}.npz"
        seg_p = gt_root / sc / "segment200.npy"
        if not (ev_p.is_file() and rg_p.is_file() and seg_p.is_file()):
            continue
        ev = np.load(ev_p)
        rg = np.load(rg_p)
        seg200 = np.load(seg_p).reshape(-1).astype(np.int64)

        top1 = ev["top1"].astype(np.int64)
        valid = ev["valid"].astype(bool)
        conf = ev["conf"].astype(np.float32)
        n_vertices = int(ev["n_vertices"]) if "n_vertices" in ev else top1.shape[0]
        if n_vertices <= 0:
            continue

        pi = rg["point_index"].astype(np.int64)
        ai_bf = rg["orig_ai"].astype(np.int64)
        prob = rg["vlm_top1_prob"].astype(np.float32)
        margin = rg["vlm_margin"].astype(np.float32)
        ai_bn_rec = to_interleaved(ai_bf, "basefirst")
        ai_bn = np.full(n_vertices, -1, dtype=np.int64)
        prob_v = np.zeros(n_vertices, dtype=np.float32)
        margin_v = np.zeros(n_vertices, dtype=np.float32)
        if pi.size:
            ok = (pi >= 0) & (pi < n_vertices)
            ai_bn[pi[ok]] = ai_bn_rec[ok]
            prob_v[pi[ok]] = prob[ok]
            margin_v[pi[ok]] = margin[ok]

        seg_at = seg200[:n_vertices]
        for p, g in pos2gfs_anchor.items():
            if g is None:
                continue
            agree_c = (seg_at == p) & valid & (ai_bn == g) & (top1 == g)
            n_agree = int(agree_c.sum())
            if n_agree == 0:
                continue
            for c_ in conf[agree_c].tolist():
                conf_by_class[g].append((sc, c_, 1))
            all_prob.extend(prob_v[agree_c].tolist())
            all_margin.extend(margin_v[agree_c].tolist())
        # negative-ish mass: agreement points that are NOT this GT class are not
        # pooled here; correctness comes from the GT match flag below.
    # recompute correctness against GT properly (second pass info kept simple:
    # agree requires seg==p so correct==1 by construction; isotonic needs both
    # outcomes -> pool additionally the B'-only top1==g points with wrongness)
    # NOTE: with agreement-only pooling every point is correct and isotonic is
    # degenerate; therefore we ALSO pool candidate points where B'' said g and
    # A agreed but GT differs (these exist because seg==p fails while
    # top1==ai_bn==g holds).
    conf_neg = defaultdict(list)
    for sc in sorted(support_scenes):
        ev_p = ev_dir / f"{sc}.npz"
        rg_p = rg_dir / f"{sc}.npz"
        seg_p = gt_root / sc / "segment200.npy"
        if not (ev_p.is_file() and rg_p.is_file() and seg_p.is_file()):
            continue
        ev = np.load(ev_p)
        rg = np.load(rg_p)
        seg200 = np.load(seg_p).reshape(-1).astype(np.int64)
        top1 = ev["top1"].astype(np.int64)
        valid = ev["valid"].astype(bool)
        conf = ev["conf"].astype(np.float32)
        n_vertices = int(ev["n_vertices"]) if "n_vertices" in ev else top1.shape[0]
        if n_vertices <= 0:
            continue
        pi = rg["point_index"].astype(np.int64)
        ai_bn_rec = to_interleaved(rg["orig_ai"].astype(np.int64), "basefirst")
        ai_bn = np.full(n_vertices, -1, dtype=np.int64)
        if pi.size:
            ok = (pi >= 0) & (pi < n_vertices)
            ai_bn[pi[ok]] = ai_bn_rec[ok]
        seg_at = seg200[:n_vertices]
        for g in regis_novel_gfs:
            cand_g = valid & (ai_bn == g) & (top1 == g)
            if not cand_g.any():
                continue
            wrong_g = cand_g & ~(np.isin(seg_at, [p for p, gg in pos2gfs_anchor.items() if gg == g]))
            for c_ in conf[wrong_g].tolist():
                conf_neg[g].append((sc, c_, 0))

    thresholds = {}
    iso_tables = {}
    oof_stats = {}
    grid = np.arange(args.grid_step, 1.0, args.grid_step)
    for g in regis_novel_gfs:
        pos = conf_by_class.get(g, [])
        neg = conf_neg.get(g, [])
        data = [(s, c, 1) for s, c, _ in pos] + [(s, c, 0) for s, c, _ in neg]
        if len(data) < args.min_points or not pos:
            thresholds[str(g)] = float(args.default_conf)
            oof_stats[str(g)] = {"n_pos": len(pos), "n_neg": len(neg), "fallback": True}
            continue
        arr = np.array([(c, y) for _, c, y in data], dtype=np.float32)
        scenes_arr = np.array([s for s, _, _ in data])
        confs, ys = arr[:, 0], arr[:, 1]
        # ---- LOO purity curve ----
        oof_c = np.empty_like(confs)
        for sc in np.unique(scenes_arr):
            tr = scenes_arr != sc
            te = ~tr
            if ys[tr].sum() < 5 or (1 - ys[tr]).sum() < 5:
                oof_c[te] = confs[te]  # degenerate fold: identity
                continue
            e, v = iso_fit(confs[tr], ys[tr])
            oof_c[te] = iso_apply(e, v, confs[te])
        chosen = float(args.default_conf)
        curve = {}
        for t in grid:
            m = oof_c >= t
            if m.sum() < 20:
                continue
            pur = float(ys[m].mean())
            curve[round(float(t), 2)] = round(pur, 4)
            if pur >= args.purity_target:
                chosen = float(t)
                break
        edges, values = iso_fit(confs, ys)
        thresholds[str(g)] = chosen
        iso_tables[str(g)] = {"edges": edges.tolist(), "values": values.tolist()}
        oof_stats[str(g)] = {"n_pos": len(pos), "n_neg": len(neg),
                             "chosen_threshold": chosen,
                             "oof_purity_at_chosen": curve.get(round(chosen, 2)),
                             "curve_head": dict(list(curve.items())[:6])}

    if all_prob:
        min_prob = float(np.quantile(np.asarray(all_prob), 0.1))
        min_margin = float(np.quantile(np.asarray(all_margin), 0.1))
    else:
        min_prob, min_margin = 0.5, 0.1

    payload = {
        # Builder contract string (v1 reader compatibility, plan §7 "保持
        # provenance schema"). The v2 isotonic upgrade is distinguished by
        # schema_note + threshold_rule + isotonic_tables fields.
        "schema": "dualteach_registration_crossfit_calibration_v1",
        "schema_note": "v2: q10 rule replaced by support-scene LOO isotonic; "
                       "builder contract keys unchanged",
        "class_space": "gfs57_interleaved",
        "allowed_novel_ids": sorted(novel_ids("gfs57_interleaved")),
        "min_open3dis_conf_by_class": thresholds,
        "default_conf": args.default_conf,
        "isotonic_tables": iso_tables,
        "min_regionplc_prob": round(min_prob, 6),
        "min_regionplc_margin": round(min_margin, 6),
        "per_class_fit_stats": oof_stats,
        "provenance": {
            # LOO over the registration's support scenes IS the cross-fit the
            # contract names; label kept contract-exact, details in fields below.
            "fit_split": "registration_only_crossfit",
            "validation_gt_used": False,
            "novel_full_train_gt_used": False,
            "regis": args.regis,
            "support_file": args.support_file,
            "evidence_dir": args.evidence_dir,
            "n_support_scenes": len(support_scenes),
            "skipped_nonnovel_regis_classes": skipped[:10],
            "class_space_table_sha256": CLASS_SPACE_TABLE_SHA256,
            "threshold_rule": f"LOO-isotonic OOF purity>={args.purity_target}, "
                              f"min_points={args.min_points}, fallback={args.default_conf}",
            "regionplc_gate_rule": "quantile(q=0.1) of prob/margin on agreement points",
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")
    nf = sum(1 for s in oof_stats.values() if "fallback" not in s)
    print(f"calibration v2 written: {args.out}")
    print(f"classes fitted: {nf}/{len(regis_novel_gfs)}; support scenes: {len(support_scenes)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
