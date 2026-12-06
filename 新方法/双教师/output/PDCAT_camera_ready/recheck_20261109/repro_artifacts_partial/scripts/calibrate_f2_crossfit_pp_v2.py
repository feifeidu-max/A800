#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""calibrate_f2_crossfit_pp_v1.py — pp 版 (gfs30) 注册集-only cross-fit 校准
改自 calibrate_f2_crossfit_v2_isotonic: GT=segment.npy[:,0](top100)、类空间
gfs30(bf/bn via gfs_class_space_pp)、support class_id=top100 id。
输出 schema: dualteach_registration_crossfit_calibration_v1 (builder 兼容)。
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, "/duqifei/duqifei/fewshot/HOP3D")
sys.path.insert(0, "/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4")
from gfs_class_space_pp import (TOP100_2BF, TOP100_2BN, TOP100_NAMES, BASE_NAMES,
                                NOVEL_NAMES, NUM_BASE, NUM_TOTAL, NOVEL_BN,
                                GFS30_INTERLEAVED)

BF_NAMES = list(BASE_NAMES) + list(NOVEL_NAMES)          # basefirst 0..29
BF2BN = {i: GFS30_INTERLEAVED.index(n) for i, n in enumerate(BF_NAMES)}  # name-bijective
NC = NUM_TOTAL


def to_bn_bf(ids):
    return np.array([BF2BN.get(int(x), -1) if x >= 0 else -1 for x in ids], dtype=np.int64)


def load_support_scenes(path):
    cls2chunks = defaultdict(list)
    scenes = set()
    for line in open(path).read().splitlines():
        if not line.strip():
            continue
        cid, rel = line.split("\t")
        cls2chunks[int(cid)].append(rel)
        scenes.add(rel.split("/")[-1].split("_")[0])
    return cls2chunks, sorted(scenes)


def iso_fit(confs, ys):
    order = np.argsort(confs, kind="stable")
    c, y = confs[order], ys[order]
    blocks = []  # [sum_y, count]
    for ci, yi in zip(c, y):
        blocks.append([yi, 1.0])
        while len(blocks) > 1 and blocks[-1][0] / blocks[-1][1] < blocks[-2][0] / blocks[-2][1]:
            y2, n2 = blocks.pop()
            y1, n1 = blocks.pop()
            blocks.append([y1 + y2, n1 + n2])
    fit = np.empty(len(c), dtype=np.float64)
    k = 0
    for s, n in blocks:
        fit[k:k + int(n)] = s / n
        k += int(n)
    uniq = np.unique(c)
    vals_u = np.array([fit[c == u].mean() for u in uniq], dtype=np.float64)
    vals_u = np.maximum.accumulate(np.clip(vals_u, 0.0, 1.0))
    vals_u = np.append(vals_u, vals_u[-1])  # saturate above max conf
    return uniq, vals_u


def iso_apply(edges, values, conf):
    return values[np.digitize(conf, edges)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--support-file", required=True)
    ap.add_argument("--evidence-dir", required=True)
    ap.add_argument("--region-dir", required=True)
    ap.add_argument("--scene-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--regis", required=True)
    ap.add_argument("--purity-target", type=float, default=0.55)
    ap.add_argument("--min-points", type=int, default=50)
    ap.add_argument("--default-conf", type=float, default=0.8)
    ap.add_argument("--fallback-conf", type=float, default=None,
                    help="min_open3dis_conf for n_pos=0 fallback classes (v2: pp-scale re-derivation); default = --default-conf")
    ap.add_argument("--grid-step", type=float, default=0.05)
    args = ap.parse_args()

    fb_conf = args.fallback_conf if args.fallback_conf is not None else args.default_conf
    cls2chunks, support_scenes = load_support_scenes(args.support_file)
    # support class_id = top100 id; keep novel classes only (bn space)
    pos2bn = {}
    skipped = []
    for p in cls2chunks:
        g = int(TOP100_2BN[p]) if 0 <= p < len(TOP100_2BN) else -1
        if g in NOVEL_BN:
            pos2bn[p] = g
        else:
            skipped.append(TOP100_NAMES[p] if p < len(TOP100_NAMES) else str(p))
    regis_novel_bn = sorted({g for g in pos2bn.values()})
    print("support classes (bn):", regis_novel_bn, "| skipped nonnovel:", skipped)

    ev_dir, rg_dir, gt_root = Path(args.evidence_dir), Path(args.region_dir), Path(args.scene_root)
    conf_by_class = defaultdict(list)
    conf_neg = defaultdict(list)
    all_prob, all_margin = [], []

    for sc in support_scenes:  # pass 1: agreement pool (correct=1)
        ev_p, rg_p, seg_p = ev_dir / f"{sc}.npz", rg_dir / f"{sc}.npz", gt_root / sc / "segment.npy"
        if not (ev_p.is_file() and rg_p.is_file() and seg_p.is_file()):
            continue
        ev, rg = np.load(ev_p), np.load(rg_p)
        seg = np.load(seg_p)[:, 0].reshape(-1).astype(np.int64)
        top1 = ev["top1"].astype(np.int64)
        valid = ev["valid"].astype(bool)
        conf = ev["conf"].astype(np.float32)
        nv = int(ev["n_vertices"]) if "n_vertices" in ev else top1.shape[0]
        if nv <= 0:
            continue
        top1_bn = to_bn_bf(top1)
        seg_bn = np.full(nv, -1, dtype=np.int64)
        okg = (seg >= 0) & (seg < len(TOP100_2BN))
        seg_bn[okg] = TOP100_2BN[seg[okg]]
        pi = rg["point_index"].astype(np.int64)
        ai_bn = np.full(nv, -1, dtype=np.int64)
        prob_v = np.zeros(nv, dtype=np.float32)
        margin_v = np.zeros(nv, dtype=np.float32)
        if pi.size:
            okp = (pi >= 0) & (pi < nv)
            ai_bn[pi[okp]] = to_bn_bf(rg["orig_ai"].astype(np.int64))[okp]
            prob_v[pi[okp]] = rg["vlm_top1_prob"].astype(np.float32)[okp]
            margin_v[pi[okp]] = rg["vlm_margin"].astype(np.float32)[okp]
        seg_at = seg_bn[:nv]
        for g in regis_novel_bn:
            agree = (seg_at == g) & valid & (ai_bn == g) & (top1_bn == g)
            if agree.any():
                for c_ in conf[agree].tolist():
                    conf_by_class[g].append((sc, c_, 1))
                all_prob.extend(prob_v[agree].tolist())
                all_margin.extend(margin_v[agree].tolist())

    for sc in support_scenes:  # pass 2: wrong pool (correct=0)
        ev_p, rg_p, seg_p = ev_dir / f"{sc}.npz", rg_dir / f"{sc}.npz", gt_root / sc / "segment.npy"
        if not (ev_p.is_file() and rg_p.is_file() and seg_p.is_file()):
            continue
        ev, rg = np.load(ev_p), np.load(rg_p)
        seg = np.load(seg_p)[:, 0].reshape(-1).astype(np.int64)
        top1 = ev["top1"].astype(np.int64)
        valid = ev["valid"].astype(bool)
        conf = ev["conf"].astype(np.float32)
        nv = int(ev["n_vertices"]) if "n_vertices" in ev else top1.shape[0]
        if nv <= 0:
            continue
        top1_bn = to_bn_bf(top1)
        seg_bn = np.full(nv, -1, dtype=np.int64)
        okg = (seg >= 0) & (seg < len(TOP100_2BN))
        seg_bn[okg] = TOP100_2BN[seg[okg]]
        pi = rg["point_index"].astype(np.int64)
        ai_bn = np.full(nv, -1, dtype=np.int64)
        if pi.size:
            okp = (pi >= 0) & (pi < nv)
            ai_bn[pi[okp]] = to_bn_bf(rg["orig_ai"].astype(np.int64))[okp]
        seg_at = seg_bn[:nv]
        for g in regis_novel_bn:
            cand = valid & (ai_bn == g) & (top1_bn == g)
            if not cand.any():
                continue
            gtset = np.array(sorted(p for p, gg in pos2bn.items() if gg == g))
            wrong = cand & ~np.isin(seg, gtset)
            for c_ in conf[wrong].tolist():
                conf_neg[g].append((sc, c_, 0))

    thresholds, iso_tables, oof_stats = {}, {}, {}
    grid = np.arange(args.grid_step, 1.0, args.grid_step)
    for g in regis_novel_bn:
        pos, neg = conf_by_class.get(g, []), conf_neg.get(g, [])
        data = [(s, c, 1) for s, c, _ in pos] + [(s, c, 0) for s, c, _ in neg]
        if len(data) < args.min_points or not pos:
            thresholds[str(g)] = float(fb_conf)
            oof_stats[str(g)] = {"n_pos": len(pos), "n_neg": len(neg), "fallback": True,
                                 "fallback_conf": float(fb_conf)}
            continue
        arr = np.array([(c, y) for _, c, y in data], dtype=np.float32)
        confs, ys = arr[:, 0], arr[:, 1]
        scenes_arr = np.array([s for s, _, _ in data])
        oof_c = np.empty_like(confs)
        for sc in np.unique(scenes_arr):
            tr = scenes_arr != sc
            te = ~tr
            if ys[tr].sum() < 5 or (1 - ys[tr]).sum() < 5:
                oof_c[te] = confs[te]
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
        oof_stats[str(g)] = {"n_pos": len(pos), "n_neg": len(neg), "chosen_threshold": chosen,
                             "oof_purity_at_chosen": curve.get(round(chosen, 2)),
                             "curve_head": dict(list(curve.items())[:6])}

    if all_prob:
        min_prob = float(np.quantile(np.asarray(all_prob), 0.1))
        min_margin = float(np.quantile(np.asarray(all_margin), 0.1))
    else:
        min_prob, min_margin = 0.5, 0.1

    payload = {
        "schema": "dualteach_registration_crossfit_calibration_v1",
        "schema_note": "pp v1: gfs30 space; LOO isotonic over registration support scenes",
        "class_space": "gfs30_interleaved",
        "allowed_novel_ids": sorted(NOVEL_BN),
        "min_open3dis_conf_by_class": thresholds,
        "default_conf": args.default_conf,
        "isotonic_tables": iso_tables,
        "min_regionplc_prob": round(min_prob, 6),
        "min_regionplc_margin": round(min_margin, 6),
        "per_class_fit_stats": oof_stats,
        "provenance": {
            "fit_split": "registration_only_crossfit",
            "validation_gt_used": False,
            "novel_full_train_gt_used": False,
            "regis": args.regis,
            "support_file": args.support_file,
            "evidence_dir": str(ev_dir),
            "n_support_scenes": len(support_scenes),
            "skipped_nonnovel_regis_classes": skipped[:10],
            "class_space_table_sha256": __import__("hashlib").sha256(TOP100_2BF.tobytes()).hexdigest()[:16],
            "threshold_rule": f"LOO-isotonic OOF purity>={args.purity_target}, min_points={args.min_points}, fallback={args.default_conf}, fallback_conf={fb_conf}",
            "regionplc_gate_rule": "quantile(q=0.1) of prob/margin on agreement points",
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")
    nf = sum(1 for s in oof_stats.values() if "fallback" not in s)
    print(f"calibration pp written: {args.out}")
    print(f"classes fitted: {nf}/{len(regis_novel_bn)}; support scenes: {len(support_scenes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
