#!/usr/bin/env python3
"""Post-hoc, CPU-only audit of immutable 5-shot registration-1 predictions."""
import ast
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError("CUDA_VISIBLE_DEVICES must be empty")
if hasattr(os, "sched_getaffinity"):
    allowed = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, set(allowed[:4]))

import numpy as np

ARCHIVE = Path("/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3")
DATA = Path("/chencen005/server_management/datasets/public")
OUT = Path(sys.argv[1]).resolve()


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def taxonomy(dataset):
    module = (ARCHIVE / "bundle_v1" / ("scannetpp_raw" if dataset == "scpp" else "joint_inference") / "feature_io.py")
    tree = ast.parse(module.read_text(encoding="utf-8"))
    wanted = {"BASE_NAMES", "NOVEL_NAMES", "RAW_CLASS_IDS"}
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in wanted:
                values[name] = ast.literal_eval(node.value)
    names = values["BASE_NAMES"] + values["NOVEL_NAMES"]
    ids = values["RAW_CLASS_IDS"]
    assert len(names) == len(ids) and len(set(ids)) == len(ids)
    return names, ids, module


def bincount_by_target(target, mask, n):
    return np.bincount(target[mask], minlength=n).astype(np.int64)


def audit(dataset):
    key = dataset + "_k5_r1"
    query = ARCHIVE / "runs" / (key + "_query_s20261106_a1")
    evaluation = ARCHIVE / "runs" / (key + "_evaluate_s20261106_a1")
    root = DATA / ("ScanNetpp" if dataset == "scpp" else "ScanNet200") / "val"
    label_filename = "segment.npy" if dataset == "scpp" else "segment200.npy"
    names, rawids, source = taxonomy(dataset)
    classes = len(names)
    seal_bytes = (query / "seal.json").read_bytes()
    seal = json.loads(seal_bytes)
    gt_bytes = (evaluation / "gt_identity.json").read_bytes()
    identities = json.loads(gt_bytes)
    expected_scenes = set(identities)
    available_scenes = {p.stem for p in (query / "predictions").glob("*.npz")}
    assert expected_scenes == available_scenes, (len(expected_scenes), len(available_scenes))
    lookup = np.full(max(rawids) + 1, -1, dtype=np.int16)
    lookup[np.array(rawids, dtype=int)] = np.arange(classes, dtype=np.int16)
    accum = np.zeros((3, classes, classes), dtype=np.int64)
    scenes = []
    start = time.monotonic()
    for number, scene in enumerate(sorted(expected_scenes), 1):
        pred_path = query / "predictions" / (scene + ".npz")
        pred_bytes = pred_path.read_bytes()
        pred_sha = digest(pred_bytes)
        assert pred_sha == seal["files"]["predictions/" + scene + ".npz"], scene
        with np.load(io.BytesIO(pred_bytes), allow_pickle=False) as z:
            assert set(z.files) == {"point_id", "pred"}
            ids, pred = z["point_id"], z["pred"]
        count = len(ids)
        assert ids.dtype == np.int64 and np.array_equal(ids, np.arange(count, dtype=np.int64))
        assert pred.shape == (3, count) and pred.dtype == np.int16
        assert np.all((pred >= 0) & (pred < classes)) and np.array_equal(pred[0], pred[1])
        label_bytes = (root / scene / label_filename).read_bytes()
        assert digest(label_bytes) == identities[scene]["sha256"], scene
        labels = np.load(io.BytesIO(label_bytes), allow_pickle=False)
        labels = labels[:, 0] if labels.ndim == 2 else labels
        assert labels.shape == (count,) and labels.dtype.kind in "iu"
        target = np.full(count, -1, dtype=np.int16)
        mapped = (labels >= 0) & (labels < len(lookup))
        target[mapped] = lookup[labels[mapped]]
        valid = target >= 0
        assert count == identities[scene]["raw_points"]
        assert int(np.count_nonzero(valid)) == identities[scene]["evaluated_points"]
        source_pred, raw_pred = pred[0], pred[2]
        source_correct = valid & (source_pred == target)
        raw_correct = valid & (raw_pred == target)
        fixed = valid & ~source_correct & raw_correct
        broken = source_correct & ~raw_correct
        novel = target >= 12
        for b in range(3):
            cm = np.bincount(target[valid].astype(np.int64) * classes + pred[b, valid], minlength=classes * classes)
            accum[b] += cm.reshape(classes, classes)
        support = bincount_by_target(target, valid, classes)
        cs = bincount_by_target(target, source_correct, classes)
        cr = bincount_by_target(target, raw_correct, classes)
        fx = bincount_by_target(target, fixed, classes)
        br = bincount_by_target(target, broken, classes)
        row = {
            "scene": scene, "prediction_sha256": pred_sha, "gt_sha256": identities[scene]["sha256"],
            "raw_points": count, "evaluated_points": int(valid.sum()), "novel_points": int(novel.sum()),
            "source_correct": int(source_correct.sum()), "raw_correct": int(raw_correct.sum()),
            "fixed": int(fixed.sum()), "introduced_errors": int(broken.sum()),
            "novel_source_correct": int((source_correct & novel).sum()),
            "novel_raw_correct": int((raw_correct & novel).sum()),
            "novel_fixed": int((fixed & novel).sum()), "novel_introduced_errors": int((broken & novel).sum()),
            "classes": [dict(class_id=i, raw_id=int(rawids[i]), name=names[i], novel=bool(i >= 12),
                             points=int(support[i]), source_correct=int(cs[i]), raw_correct=int(cr[i]),
                             fixed=int(fx[i]), introduced_errors=int(br[i]), net_correct=int(cr[i] - cs[i]))
                        for i in range(classes) if support[i] > 0],
        }
        scenes.append(row)
        if number % 25 == 0 or number == len(expected_scenes):
            print(json.dumps({"dataset": dataset, "scenes_done": number, "total": len(expected_scenes),
                              "seconds": round(time.monotonic() - start, 1)}), flush=True)
    with np.load(evaluation / "confusion.npz", allow_pickle=False) as z:
        reference = z["confusion"][0]
        seeds = z["seeds"].tolist()
        branches = z["branches"].tolist()
    assert branches == ["source", "zero", "raw"] and np.array_equal(accum, reference), "sealed evaluation confusion mismatch"
    totals = {field: sum(s[field] for s in scenes) for field in (
        "raw_points", "evaluated_points", "novel_points", "source_correct", "raw_correct", "fixed",
        "introduced_errors", "novel_source_correct", "novel_raw_correct", "novel_fixed", "novel_introduced_errors")}
    totals["novel_net_correct"] = totals["novel_raw_correct"] - totals["novel_source_correct"]
    by_gain = sorted(scenes, key=lambda x: x["novel_raw_correct"] - x["novel_source_correct"], reverse=True)
    result = {"dataset": dataset, "shot": 5, "registration": 1, "query_run": str(query),
              "evaluation_run": str(evaluation), "query_seal_sha256": digest(seal_bytes),
              "gt_identity_sha256": digest(gt_bytes), "taxonomy_file": str(source),
              "taxonomy_sha256": digest(source.read_bytes()), "classes": list(names),
              "raw_class_ids": list(rawids), "ignore": "GT raw IDs outside mapped class set; -1",
              "prediction_branches": branches, "seed_pair": seeds, "query_seed": seeds[0],
              "num_scenes": len(scenes), "sealed_first_seed_confusion_match": True,
              "totals": totals, "scenes": scenes}
    path = OUT / (dataset + "_all_scene_statistics.json")
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    top = []
    for row in by_gain[:15]:
        leading = sorted((x for x in row["classes"] if x["novel"]), key=lambda x: x["net_correct"], reverse=True)[:4]
        top.append({"scene": row["scene"], "novel_gain": row["novel_raw_correct"] - row["novel_source_correct"],
                    "novel_fixed": row["novel_fixed"], "novel_introduced_errors": row["novel_introduced_errors"],
                    "all_fixed": row["fixed"], "all_introduced_errors": row["introduced_errors"],
                    "classes": [(x["name"], x["points"], x["source_correct"], x["raw_correct"]) for x in leading]})
    print(json.dumps({"dataset": dataset, "totals": totals, "top": top}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    for dataset in sys.argv[2:]:
        assert dataset in ("scpp", "sc200")
        audit(dataset)
