"""Summarize verified read-only audit evidence into bounded diagnostics."""
import json
from pathlib import Path
import sys

import numpy as np

WORK = Path(__file__).resolve().parent.parent
EVIDENCE = WORK / "实验记录/20261109_scannetpp_audit"
PREDICTIONS = EVIDENCE / "predictions_attempt1/result.json"
OUT = EVIDENCE / "verified_diagnostics_attempt1.json"


def hm(b, n):
    return 2 * b * n / (b + n) if b + n else 0.0


def main():
    need = lambda test: None if test else sys.exit("Audit assertion failed")
    need(not OUT.exists())
    audited = json.loads(PREDICTIONS.read_text(encoding="utf-8"))
    support = json.loads((EVIDENCE / "support_selection_attempt1.json").read_text(encoding="utf-8"))
    source = json.loads((EVIDENCE / "source_bytes_attempt1.json").read_text(encoding="utf-8"))
    need(source["summary"]["all_match"])
    need(audited["query_predictions_checked"] == 1000)
    result = {"settings": {}, "raw_class_ids": audited["official_raw_class_ids"],
              "class_names": audited["class_names"],
              "sample_scope": "First 16 stored raw rows of each scene, not a random representative point sample",
              "support_metadata": {"bundle": support["bundle"]},
              "all_confusions_exact": all(row["confusion_exact_match"] for row in audited["rows"].values()),
              "source_all_match": source["summary"]["all_match"]}
    for shot in (1, 5):
        rows = [audited["rows"]["scpp_k%d_r%d" % (shot, r)] for r in range(1, 6)]
        source_iou = np.asarray([row["means"]["source"]["class_iou"] for row in rows])
        raw_iou = np.asarray([row["means"]["raw"]["class_iou"] for row in rows])
        class_delta = (raw_iou - source_iou).mean(0)
        classes = [{"class_id": i, "raw_id": audited["official_raw_class_ids"][i],
                    "name": audited["class_names"][i], "group": "base" if i < 12 else "novel",
                    "source_iou": float(source_iou[:, i].mean()), "raw_iou": float(raw_iou[:, i].mean()),
                    "delta_iou": float(class_delta[i]), "positive_registrations": int(((raw_iou - source_iou)[:, i] > 0).sum())}
                   for i in range(30)]
        changes = {field: sum(scene[field] for row in rows for scene in row["scenes"])
                   for field in ("raw_points", "evaluated_points", "changed_predictions", "wrong_to_right", "right_to_wrong", "both_wrong_changed")}
        need(changes["changed_predictions"] == changes["wrong_to_right"] + changes["right_to_wrong"] + changes["both_wrong_changed"])
        changes["changed_fraction_pct"] = changes["changed_predictions"] / changes["evaluated_points"] * 100
        changes["net_correct_points"] = changes["wrong_to_right"] - changes["right_to_wrong"]
        changes["net_accuracy_pp"] = changes["net_correct_points"] / changes["evaluated_points"] * 100
        scene_deltas = [scene["raw"]["hm"] - scene["source"]["hm"] for row in rows for scene in row["scenes"]]
        scene_accuracy = [scene["wrong_to_right"] - scene["right_to_wrong"] for row in rows for scene in row["scenes"]]
        sample = [item for row in rows for item in row["samples"]]
        base_contributions, novel_contributions = [], []
        for row in rows:
            for seed in row["per_seed"]:
                s, a = seed["source"], seed["raw"]
                b0, n0, b1, n1 = s["base_iou"], s["novel_iou"], a["base_iou"], a["novel_iou"]
                base = ((hm(b1, n0) - hm(b0, n0)) + (hm(b1, n1) - hm(b0, n1))) / 2
                novel = ((hm(b0, n1) - hm(b0, n0)) + (hm(b1, n1) - hm(b1, n0))) / 2
                need(abs(base + novel - (a["hm"] - s["hm"])) < 1e-10)
                base_contributions.append(base)
                novel_contributions.append(novel)
        mean = {branch: {metric: float(np.mean([row["means"][branch][metric] for row in rows]))
                         for metric in ("base_iou", "novel_iou", "hm", "miou", "accuracy")}
                for branch in ("source", "raw")}
        mean["delta"] = {metric: mean["raw"][metric] - mean["source"][metric] for metric in mean["source"]}
        cms = sum(np.asarray(row["confusion"], dtype=np.int64).sum(0) for row in rows)
        direction = {}
        for branch, index in (("source", 0), ("raw", 2)):
            cm = cms[index]
            direction[branch] = {"base_as_novel": int(cm[:12, 12:].sum()), "novel_as_base": int(cm[12:, :12].sum()),
                                 "novel_wrong_novel": int(cm[12:, 12:].sum() - np.trace(cm[12:, 12:])),
                                 "base_wrong_base": int(cm[:12, :12].sum() - np.trace(cm[:12, :12])),
                                 "novel_right": int(np.trace(cm[12:, 12:])), "base_right": int(np.trace(cm[:12, :12]))}
        result["settings"]["scpp_k%d" % shot] = {
            "means": mean, "classes": classes,
            "positive_classes": int((class_delta > 0).sum()),
            "positive_base_classes": int((class_delta[:12] > 0).sum()),
            "positive_novel_classes": int((class_delta[12:] > 0).sum()),
            "largest_novel_gains": sorted(classes[12:], key=lambda item: -item["delta_iou"])[:6],
            "declining_classes": sorted([item for item in classes if item["delta_iou"] < 0], key=lambda item: item["delta_iou"]),
            "point_changes": changes,
            "scene_statistics": {"count": len(scene_deltas), "hm_positive": sum(d > 1e-12 for d in scene_deltas),
                                 "hm_negative": sum(d < -1e-12 for d in scene_deltas), "hm_tied": sum(abs(d) <= 1e-12 for d in scene_deltas),
                                 "correct_points_positive": sum(d > 0 for d in scene_accuracy),
                                 "correct_points_negative": sum(d < 0 for d in scene_accuracy),
                                 "warning": "Scene HM is diagnostic only; official metrics pool scenes before computing IoU. Same 50 scenes are repeated across registrations and RNGs."},
            "sample_statistics": {"scene_samples": len(sample), "points": sum(item["points"] for item in sample),
                                  "max_probability_error": max(item["max_probability_error"] for item in sample),
                                  "ridge_top1_probability_mean": float(np.mean([item["ridge_top1_probability_mean"] for item in sample])),
                                  "ridge_entropy_mean": float(np.mean([item["ridge_entropy_mean"] for item in sample])),
                                  "source_top1_probability_mean": float(np.mean([item["source_top1_probability_mean"] for item in sample]))},
            "hm_algebraic_attribution": {"base_pp": float(np.mean(base_contributions)), "novel_pp": float(np.mean(novel_contributions)),
                                        "novel_share_pct": float(np.mean(novel_contributions) / mean["delta"]["hm"] * 100),
                                        "method": "Exact symmetric two-factor decomposition of HM, averaged over paired seeds then registrations; algebraic, not a causal module attribution."},
            "error_direction_counts": direction,
        }
    with OUT.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: {name: value for name, value in block.items() if name != "classes"}
                      for key, block in result["settings"].items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
