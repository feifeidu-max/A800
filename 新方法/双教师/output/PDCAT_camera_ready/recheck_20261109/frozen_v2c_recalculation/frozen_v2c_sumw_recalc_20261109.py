#!/usr/bin/env python3
"""Frozen final-v2c offline anchor-weight statistics (CPU, read-only).

Scope: ONLY the final banks
  /chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/f2_anchor_isb_regis{1..5}_v2c
and the final configs work2/cfg_regis{1..5}.py (parameters supplied as a safe
AST-extracted JSON; configs are never imported or executed).

What this computes (descriptive, pre-batch-mean-normalization):
  * per-fold anchor class counts (basefirst and interleaved GFS57 spaces)
  * cb13 class counts
  * raw sum of anchor weights  sum_{anchor} wconf * wclass
  * confidence-off counterfactual sum_{anchor} wclass
  * ratio sum(wconf*wclass) / sum(wclass) on the same fixed anchor set
  * all-anchor weight sum / all-anchor point count

What it deliberately does NOT compute:
  * the trainer's actual per-batch mean normalization (mean over
    real_label_mask in the post-GridSample/SphereCrop batch), because that
    needs native base GT + online VLM pseudo labels + REGIS patches + actual
    batch sampling;
  * any loss / gradient / CE quantity.

No training, no GPU, no writes to the cache. Only numpy + stdlib.
"""
import argparse
import ast
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

NUM_BASE = 12
NUM_TOTAL = 57

CB13 = [
    "shower curtain", "kitchen counter", "shower wall", "bag", "book",
    "clothes", "jacket", "mirror", "telephone", "recycling bin",
    "bathroom vanity", "paper towel dispenser", "office chair",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_class_space(path):
    """Read the two literal name tables from gfs_class_space_v4.py via AST."""
    src = open(path, "r", encoding="utf-8").read()
    tree = ast.parse(src, filename=path)
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            tgt = node.targets[0]
            if isinstance(tgt, ast.Name) and tgt.id in ("GFS57_INTERLEAVED", "BASE_NAMES"):
                found[tgt.id] = ast.literal_eval(node.value)
    gfs = found["GFS57_INTERLEAVED"]
    base = found["BASE_NAMES"]
    assert len(gfs) == NUM_TOTAL and len(base) == NUM_BASE
    novel = [n for n in gfs if n not in set(base)]
    bf_names = base + novel
    bf2bn = np.asarray([gfs.index(n) for n in bf_names], dtype=np.int64)
    bn2bf = np.empty(NUM_TOTAL, dtype=np.int64)
    bn2bf[bf2bn] = np.arange(NUM_TOTAL, dtype=np.int64)
    return {
        "source": os.path.abspath(path),
        "sha256": hashlib.sha256(src.encode("utf-8")).hexdigest(),
        "GFS57_INTERLEAVED": gfs,
        "BASE_NAMES": base,
        "BF_NAMES": bf_names,
        "BF2BN": bf2bn,
        "BN2BF": bn2bf,
        "table_sha256": hashlib.sha256(
            ("\n".join(gfs) + "##" + ",".join(base)).encode("utf-8")).hexdigest(),
    }


def class_weight_vector(cw_dict):
    w = np.ones(NUM_TOTAL, dtype=np.float64)
    for k, v in cw_dict.items():
        w[int(k)] = float(v)
    assert len(cw_dict) == NUM_TOTAL
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg-root", required=True,
                    help="directory containing f2_anchor_isb_regis{i}_v2c")
    ap.add_argument("--cfg-json", required=True,
                    help="safe AST extraction JSON of work2/cfg_regis{1..5}.py")
    ap.add_argument("--class-space", required=True,
                    help="gfs_class_space_v4.py (parsed via AST, not imported)")
    ap.add_argument("--extension", required=True,
                    help="hop3d_extensions.py (hashed for provenance only)")
    ap.add_argument("--folds", default="2",
                    help="comma list, e.g. 2 or 1,2,3,4,5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0,
                    help="debug: only first N scenes per fold (0 = all)")
    args = ap.parse_args()

    t0 = time.time()
    cs = parse_class_space(args.class_space)
    names = cs["BF_NAMES"]
    bf2bn = cs["BF2BN"]
    bn2bf = cs["BN2BF"]

    cfg_doc = json.load(open(args.cfg_json, encoding="utf-8"))
    cfg_by_fold = {}
    for i in range(1, 6):
        key = f"regis{i}"
        a = cfg_doc[key]["assignments"]
        alpha = float(a["anchor_w_alpha"])
        tau = float(a["anchor_w_tau"])
        noise_ids = [int(x) for x in a["noise_class_ids"]]
        noise_weight = float(a["noise_weight"])
        cw = class_weight_vector(a["class_weight"])
        cfg_by_fold[i] = {
            "cfg_sha256": cfg_doc[key]["sha256"],
            "cfg_size": cfg_doc[key]["size"],
            "target_dir": a["dual_teacher_target_dir"],
            "anchor_w_alpha": alpha,
            "anchor_w_tau": tau,
            "noise_class_ids_bf": noise_ids,
            "noise_weight": noise_weight,
            "class_weight_bf": cw,
            "class_weight_sha256": hashlib.sha256(
                np.asarray(cw, dtype=np.float64).tobytes()).hexdigest(),
            "noise_names_bn": [
                cs["GFS57_INTERLEAVED"][int(bf2bn[i])] for i in noise_ids],
        }

    cb13_bn = [cs["GFS57_INTERLEAVED"].index(n) for n in CB13]
    cb13_bf = [int(bn2bf[b]) for b in cb13_bn]

    doc = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host": os.uname().nodename if hasattr(os, "uname") else "",
        "python": sys.version,
        "numpy": np.__version__,
        "scope": {
            "pkg_root": os.path.abspath(args.pkg_root),
            "cfg_json": os.path.abspath(args.cfg_json),
            "cfg_json_sha256": sha256_file(args.cfg_json),
            "class_space": cs["source"],
            "class_space_sha256": cs["sha256"],
            "class_space_table_sha256": cs["table_sha256"],
            "hop3d_extensions": os.path.abspath(args.extension),
            "hop3d_extensions_sha256": sha256_file(args.extension),
        },
        "definitions": {
            "wconf": "clamp(1 + alpha*(anchor_conf - tau), 0.3, 3.0), "
                     "alpha/tau from the final fold config",
            "wclass": "class_weight[new_target] with new_target in basefirst "
                      "ids 0..56; base ids 0..11 are 1.0",
            "per_point_weight": "wconf * wclass on anchor points that survived "
                                "the native-label gate (anchor_mask=1 & "
                                "real_label_mask); non-anchor supervised points "
                                "get 1 * wclass; then divided by mean over all "
                                "real_label_mask points in the actual batch",
            "noise_override": "per_point_weight[pseudo_label_mask & class in "
                              "noise_class_ids] = noise_weight (REPLACEMENT, "
                              "not multiplication); anchors can never be "
                              "pseudo_label_mask because anchor labels are "
                              "non-background before target_calibrate",
            "mean_normalization": "per micro-batch over all real_label_mask "
                                  "points after GridSample(0.02)+SphereCrop"
                                  "(102400) + REGIS patches + online VLM "
                                  "pseudo labels; NOT reconstructable from the "
                                  "static bank and NOT applied here",
            "use_anchor_gate": "get_data uses anchor only where native "
                               "segment < 0; native base training maps every "
                               "non-base (novel) class to -1, so anchor>=12 is "
                               "the intended set; exact exclusion of a novel "
                               "anchor landing on a native base-labeled point "
                               "needs native base GT and is not done here",
            "counts_space": "anchor arrays are basefirst; per-class tables "
                            "also report the interleaved GFS57 id/name",
            "cache_total_points": "manifest total_points is the number of "
                                  "cached scene vertices (174,350,109 per "
                                  "fold), NOT supervised points",
        },
        "cb13": {
            "names": CB13,
            "interleaved_ids": cb13_bn,
            "basefirst_ids": cb13_bf,
        },
        "folds": {},
    }

    folds = [int(x) for x in args.folds.split(",") if x.strip()]
    for fold in folds:
        t_fold = time.time()
        cfg = cfg_by_fold[fold]
        pkg = os.path.join(args.pkg_root, f"f2_anchor_isb_regis{fold}_v2c")
        man_path = os.path.join(pkg, "manifest.json")
        man = json.load(open(man_path, encoding="utf-8"))
        rows = {r["scene"]: r for r in man["scenes"]}
        files = sorted(glob.glob(os.path.join(pkg, "scene*.npz")))
        if args.limit:
            files = files[: args.limit]

        alpha, tau = cfg["anchor_w_alpha"], cfg["anchor_w_tau"]
        cw = cfg["class_weight_bf"]

        counts_bf = np.zeros(NUM_TOTAL, dtype=np.int64)
        sum_conf = np.zeros(NUM_TOTAL, dtype=np.float64)
        sum_wconf = np.zeros(NUM_TOTAL, dtype=np.float64)
        sum_wclass = np.zeros(NUM_TOTAL, dtype=np.float64)
        sum_product = np.zeros(NUM_TOTAL, dtype=np.float64)
        sum_product_gate1 = np.zeros(NUM_TOTAL, dtype=np.float64)  # fallback=1 when scene all-zero
        n_anchor_zero_conf = np.zeros(NUM_TOTAL, dtype=np.int64)

        n_points = 0
        n_anchor = 0
        n_zero_conf = 0
        n_scenes_allzero = 0
        n_anchor_in_allzero = 0
        teacher_counts = {}
        anchor_sha_mismatch = 0
        conf_mean_mismatch = 0
        schema_mismatch = 0
        invalid_anchor_vals = 0
        hashes = {"manifest_sha256": sha256_file(man_path)}

        cmin, cmax = np.inf, -np.inf
        wcmin, wcmax = np.inf, -np.inf
        pmin, pmax = np.inf, -np.inf
        t_start = time.time()

        for si, path in enumerate(files):
            sid = os.path.basename(path)[:-4]
            with np.load(path, allow_pickle=False) as d:
                if str(d["schema"].item()) != "dualteach_f2_anchor_target_v1":
                    schema_mismatch += 1
                anchor = np.asarray(d["anchor"], dtype=np.int16).reshape(-1)
                conf = np.asarray(d["anchor_conf"], dtype=np.float32).reshape(-1)
                teacher = np.asarray(d["anchor_teacher"], dtype=np.int8).reshape(-1)
            am = anchor >= NUM_BASE
            # contract checks
            vals = np.unique(anchor)
            if not np.all((vals == -1) | ((vals >= NUM_BASE) & (vals < NUM_TOTAL))):
                invalid_anchor_vals += 1
            n_points += int(anchor.size)
            n_anchor += int(am.sum())
            row = rows.get(sid)
            if row is not None:
                if hashlib.sha256(anchor.tobytes()).hexdigest() != row.get("anchor_sha256"):
                    anchor_sha_mismatch += 1
                if int(anchor.size) != int(row.get("n_points", -1)):
                    anchor_sha_mismatch += 1  # length mismatch shares the counter
            if am.any():
                a = anchor[am].astype(np.int64)
                c = conf[am].astype(np.float64)
                if not np.all(np.isfinite(c)):
                    c = np.nan_to_num(c, nan=0.0, posinf=1.0, neginf=0.0)
                wc = cw[a]
                wconf = np.clip(1.0 + alpha * (c - tau), 0.3, 3.0)
                prod = wconf * wc
                z = c <= 1e-6
                nz = int(z.sum())
                n_zero_conf += nz
                scene_allzero = bool(c.max() <= 1e-6)
                if scene_allzero:
                    n_scenes_allzero += 1
                    n_anchor_in_allzero += int(c.size)
                    prod_gate1 = 1.0 * wc
                else:
                    prod_gate1 = prod
                counts_bf += np.bincount(a, minlength=NUM_TOTAL)
                sum_conf += np.bincount(a, weights=c, minlength=NUM_TOTAL)
                sum_wconf += np.bincount(a, weights=wconf, minlength=NUM_TOTAL)
                sum_wclass += np.bincount(a, weights=wc, minlength=NUM_TOTAL)
                sum_product += np.bincount(a, weights=prod, minlength=NUM_TOTAL)
                sum_product_gate1 += np.bincount(a, weights=prod_gate1, minlength=NUM_TOTAL)
                if nz:
                    n_anchor_zero_conf += np.bincount(
                        a[z], minlength=NUM_TOTAL).astype(np.int64)
                cmin = min(cmin, float(c.min()))
                cmax = max(cmax, float(c.max()))
                wcmin = min(wcmin, float(wconf.min()))
                wcmax = max(wcmax, float(wconf.max()))
                pmin = min(pmin, float(prod.min()))
                pmax = max(pmax, float(prod.max()))
                # teacher provenance (expected all 0 for these v2c banks)
                tv, tc = np.unique(teacher[am], return_counts=True)
                for v, k in zip(tv.tolist(), tc.tolist()):
                    teacher_counts[int(v)] = teacher_counts.get(int(v), 0) + int(k)
                m = float(c.mean())
                if row is not None and abs(round(m, 4) - float(row.get("conf_mean", -999))) > 1e-9:
                    conf_mean_mismatch += 1
            if (si + 1) % 200 == 0:
                print(f"[regis{fold}] {si+1}/{len(files)} scenes, "
                      f"{n_anchor} anchors, {time.time()-t_start:.1f}s",
                      file=sys.stderr, flush=True)

        total_wconf = float(sum_wconf.sum())
        total_wclass = float(sum_wclass.sum())
        total_product = float(sum_product.sum())
        total_product_gate1 = float(sum_product_gate1.sum())

        per_class = []
        for bf in range(NUM_TOTAL):
            cnt = int(counts_bf[bf])
            if cnt == 0:
                continue
            bw = float(sum_wclass[bf])
            per_class.append({
                "bf": bf,
                "bn": int(bf2bn[bf]),
                "name": names[bf],
                "kind": "base" if bf < NUM_BASE else "novel",
                "count": cnt,
                "sum_conf": float(sum_conf[bf]),
                "sum_wconf": float(sum_wconf[bf]),
                "sum_wclass": bw,
                "sum_product": float(sum_product[bf]),
                "mean_conf": float(sum_conf[bf] / cnt),
                "mean_wconf": float(sum_wconf[bf] / cnt),
                "mean_wclass": float(bw / cnt),
                "mean_product": float(sum_product[bf] / cnt),
                "ratio_product_over_wclass": (
                    float(sum_product[bf] / bw) if bw > 0 else None),
                "zero_conf_count": int(n_anchor_zero_conf[bf]),
            })

        cb = {
            "names": CB13,
            "bf_ids": cb13_bf,
            "bn_ids": cb13_bn,
            "count": int(sum(int(counts_bf[b]) for b in cb13_bf)),
            "sum_wconf": float(sum(float(sum_wconf[b]) for b in cb13_bf)),
            "sum_wclass": float(sum(float(sum_wclass[b]) for b in cb13_bf)),
            "sum_product": float(sum(float(sum_product[b]) for b in cb13_bf)),
            "per_class": [p for p in per_class if p["bf"] in set(cb13_bf)],
        }
        cb["mean_product"] = cb["sum_product"] / cb["count"] if cb["count"] else None
        cb["ratio_product_over_wclass"] = (
            cb["sum_product"] / cb["sum_wclass"] if cb["sum_wclass"] > 0 else None)
        cb["share_anchor_count"] = cb["count"] / n_anchor if n_anchor else None
        cb["share_sum_product"] = cb["sum_product"] / total_product if total_product else None

        doc["folds"][f"regis{fold}"] = {
            "pkg": pkg,
            "manifest": {
                "sha256": hashes["manifest_sha256"],
                "schema": man.get("schema"),
                "n_scenes_manifest": man.get("n_scenes"),
                "n_scenes_scanned": len(files),
                "anchor_points_manifest": man.get("anchor_points"),
                "total_points_manifest": man.get("total_points"),
                "anchor_coverage_manifest": man.get("anchor_coverage"),
                "parameters": man.get("parameters"),
                "conf_stats": man.get("conf_stats"),
                "class_space": man.get("class_space"),
                "label_provenance": man.get("label_provenance"),
            },
            "cfg": {
                "sha256": cfg["cfg_sha256"],
                "size": cfg["cfg_size"],
                "target_dir": cfg["target_dir"],
                "anchor_w_alpha": alpha,
                "anchor_w_tau": tau,
                "class_weight_bf": [float(x) for x in cw],
                "class_weight_sha256": cfg["class_weight_sha256"],
                "noise_class_ids_bf": cfg["noise_class_ids_bf"],
                "noise_class_names_bn": cfg["noise_names_bn"],
                "noise_weight": cfg["noise_weight"],
            },
            "integrity": {
                "n_points_scanned": n_points,
                "n_anchor": n_anchor,
                "anchor_fraction_of_cache": (n_anchor / n_points) if n_points else None,
                "anchor_points_manifest_matches": (
                    int(man.get("anchor_points", -1)) == n_anchor),
                "total_points_manifest_matches": (
                    int(man.get("total_points", -1)) == n_points),
                "anchor_sha_or_length_mismatch_scenes": anchor_sha_mismatch,
                "conf_mean_round4_mismatch_scenes": conf_mean_mismatch,
                "schema_mismatch_scenes": schema_mismatch,
                "invalid_anchor_value_scenes": invalid_anchor_vals,
                "teacher_counts": {str(k): v for k, v in sorted(teacher_counts.items())},
            },
            "weights_raw": {
                "note": "pre-batch-mean-normalization; sum over all anchors in "
                        "this fold's bank",
                "sum_wconf": total_wconf,
                "sum_wclass": total_wclass,
                "sum_product": total_product,
                "sum_product_gate1_allzero_fallback": total_product_gate1,
                "mean_wconf_per_anchor": total_wconf / n_anchor if n_anchor else None,
                "mean_wclass_per_anchor": total_wclass / n_anchor if n_anchor else None,
                "mean_product_per_anchor": total_product / n_anchor if n_anchor else None,
                "ratio_product_over_wclass": (
                    total_product / total_wclass if total_wclass else None),
                "ratio_product_over_wconf": (
                    total_product / total_wconf if total_wconf else None),
                "conf_min": cmin if n_anchor else None,
                "conf_max": cmax if n_anchor else None,
                "wconf_min": wcmin if n_anchor else None,
                "wconf_max": wcmax if n_anchor else None,
                "product_min": pmin if n_anchor else None,
                "product_max": pmax if n_anchor else None,
                "n_zero_conf_anchors": n_zero_conf,
                "n_scenes_allzero_conf": n_scenes_allzero,
                "n_anchor_in_allzero_scene": n_anchor_in_allzero,
            },
            "descriptive_anchor_only_normalization": {
                "note": "NOT the trainer's normalization; divides by the "
                        "anchor-only mean product so the anchor set has mean 1",
                "mean_product_set_to_1": 1.0,
                "sum_normalized_product": float(n_anchor),
                "n_anchor": n_anchor,
            },
            "class_counts_bf": [int(x) for x in counts_bf],
            "class_counts_bn": [
                int(counts_bf[int(bn2bf[bn])]) for bn in range(NUM_TOTAL)],
            "per_class": per_class,
            "cb13": cb,
            "runtime_sec": time.time() - t_fold,
        }
        print(f"[regis{fold}] DONE anchors={n_anchor} points={n_points} "
              f"sum_product={total_product:.6f} "
              f"sum_wclass={total_wclass:.6f} "
              f"ratio={total_product/total_wclass if total_wclass else 0:.6f} "
              f"time={time.time()-t_fold:.1f}s", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    print(f"WROTE {args.out} total_time={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
