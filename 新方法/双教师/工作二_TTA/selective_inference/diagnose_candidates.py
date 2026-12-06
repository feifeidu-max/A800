#!/usr/bin/env python
"""D1 CPU-only diagnosis from sealed evidence and authorized base target caches.

No feature extraction, solver invocation, torch import, validation query access,
or D2 parameter search. Confusion matrices and per-class counts are accumulated
before division. Missing classes are explicit nulls, never artificial zeros.
"""
import argparse
import itertools
from pathlib import Path
import time

import numpy as np

try:
    from . import cache_development as cache
except ImportError:
    import cache_development as cache


NUM_BASE, NUM_CLASSES = 12, 57


def base_targets(target):
    target = np.asarray(target)
    if target.ndim != 1 or not np.issubdtype(target.dtype, np.integer):
        raise cache.ProtocolError("Targets must be a one-dimensional integer array")
    return np.where((target >= 0) & (target < NUM_BASE), target, -1).astype(np.int64)


def confusion(baseline, target):
    baseline, target = np.asarray(baseline), base_targets(target)
    if (baseline.shape != target.shape or not np.issubdtype(baseline.dtype, np.integer)
            or np.any((baseline < 0) | (baseline >= NUM_CLASSES))):
        raise cache.ProtocolError("Invalid baseline point prediction")
    valid = target >= 0
    return np.bincount(target[valid] * NUM_CLASSES + baseline[valid],
                       minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)


def class_counts(target, selected):
    valid = (target >= 0) & (target < NUM_BASE) & selected
    return np.bincount(target[valid], minlength=NUM_BASE).astype(np.int64)


def summarize_counts(numerator, denominator):
    numerator, denominator = np.asarray(numerator), np.asarray(denominator)
    if (numerator.shape != (NUM_BASE,) or denominator.shape != (NUM_BASE,)
            or np.any(numerator < 0) or np.any(numerator > denominator)):
        raise cache.ProtocolError("Invalid class count totals")
    present = denominator > 0
    ratios = [float(numerator[c] / denominator[c]) if present[c] else None for c in range(NUM_BASE)]
    return dict(numerator=numerator.tolist(), denominator=denominator.tolist(), per_class=ratios,
                missing_classes=np.flatnonzero(~present).tolist(),
                macro_all12=float(np.mean(ratios)) if present.all() else None,
                macro_supported=float(np.mean([r for r in ratios if r is not None])) if present.any() else None,
                supported_classes=np.flatnonzero(present).tolist(),
                micro=float(numerator.sum() / denominator.sum()) if denominator.sum() else None)


def scene_statistics(scene, baseline, target, candidate_arrays, geometry=None):
    target = base_targets(target)
    cm = confusion(baseline, target)
    denominator = class_counts(target, np.ones(len(target), dtype=bool))
    errors = (target >= 0) & (baseline != target)
    error_denominator = class_counts(target, errors)
    arms = {}
    for name in cache.ARMS:
        candidates = np.asarray(candidate_arrays[name])
        if (candidates.shape != (len(target), 6) or not np.issubdtype(candidates.dtype, np.integer)
                or np.any((candidates < 0) | (candidates >= NUM_CLASSES))
                or np.any(np.diff(np.sort(candidates, axis=1), axis=1) == 0)):
            raise cache.ProtocolError("Expected six unique candidate classes per raw point")
        source_in_candidates = (candidates == baseline[:, None]).any(1)
        if not source_in_candidates.all():
            raise cache.ProtocolError("Original top1 must always remain a candidate")
        hit = (candidates == target[:, None]).any(1)
        arms[name] = dict(
            top6_true_class_coverage=summarize_counts(class_counts(target, hit), denominator),
            true_alt_candidate_recall=summarize_counts(class_counts(target, hit & errors), error_denominator),
            source_top1_coverage=dict(numerator=int(source_in_candidates.sum()),
                                      denominator=len(target), ratio=1.0))
    return dict(scene=scene, physical_room=cache.physical_room(scene), geometry=geometry or {},
                n_points=len(target), ignored_points=int((target < 0).sum()),
                baseline_confusion=cm.tolist(), arms=arms)


def aggregate_statistics(records, support_budget):
    if not records:
        raise cache.ProtocolError("No committed scene statistics")
    rooms = [record["physical_room"] for record in records]
    if len(set(rooms)) != len(rooms):
        raise cache.ProtocolError("Cannot double-count a physical scene")
    cm = sum((np.asarray(row["baseline_confusion"], dtype=np.int64) for row in records),
             np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64))
    targets = cm.sum(1)[:NUM_BASE]
    intersection = np.diag(cm)[:NUM_BASE]
    union = cm.sum(1)[:NUM_BASE] + cm.sum(0)[:NUM_BASE] - intersection
    baseline = dict(confusion=cm.tolist(), evaluated_points=int(cm.sum()),
                    correct_points=int(intersection.sum()),
                    base_accuracy=float(intersection.sum() / cm.sum()) if cm.sum() else None,
                    per_class_accuracy=summarize_counts(intersection, targets),
                    per_class_iou=[float(intersection[c] / union[c]) if targets[c] else None
                                   for c in range(NUM_BASE)],
                    base_macro_iou=float(np.mean(intersection / np.maximum(union, 1)))
                    if np.all(targets > 0) else None)
    arms = {}
    for arm in cache.ARMS:
        arms[arm] = {}
        for metric in ("top6_true_class_coverage", "true_alt_candidate_recall"):
            numerator = sum((np.asarray(r["arms"][arm][metric]["numerator"], dtype=np.int64)
                             for r in records), np.zeros(NUM_BASE, dtype=np.int64))
            denominator = sum((np.asarray(r["arms"][arm][metric]["denominator"], dtype=np.int64)
                               for r in records), np.zeros(NUM_BASE, dtype=np.int64))
            arms[arm][metric] = summarize_counts(numerator, denominator)
        n = sum(r["n_points"] for r in records)
        arms[arm]["source_top1_coverage"] = dict(numerator=n, denominator=n, ratio=1.0)
    a = arms["control"]["true_alt_candidate_recall"]
    b = arms["coverage"]["true_alt_candidate_recall"]
    budget_counts = support_budget.get("class_point_counts", {})
    same_budget = (support_budget.get("same_support_budget") is True
                   and len(budget_counts.get("control", [])) == NUM_CLASSES
                   and budget_counts.get("control") == budget_counts.get("coverage"))
    if a["denominator"] != b["denominator"]:
        raise cache.ProtocolError("Paired arms have different evaluated points")
    missing_targets = np.flatnonzero(targets == 0).tolist()
    if not same_budget:
        status = "support_budget_mismatch"
    elif missing_targets or a["missing_classes"]:
        status = "insufficient_class_support_for_all12_macro"
    elif b["macro_all12"] > a["macro_all12"]:
        status = "candidate_recall_improved_can_proceed_d2"
    else:
        status = "candidate_recall_not_improved_requires_dev_safe_curve"
    paired = []
    for record in records:
        left = record["arms"]["control"]["true_alt_candidate_recall"]
        right = record["arms"]["coverage"]["true_alt_candidate_recall"]
        macro_delta = (right["macro_supported"] - left["macro_supported"]
                       if left["macro_supported"] is not None else None)
        paired.append(dict(scene=record["scene"], physical_room=record["physical_room"],
                           error_denominator=left["denominator"],
                           control_numerator=left["numerator"], coverage_numerator=right["numerator"],
                           supported_classes=left["supported_classes"],
                           delta_macro_supported=macro_delta,
                           delta_micro=right["micro"] - left["micro"] if left["micro"] is not None else None))
    deltas = [row["delta_macro_supported"] for row in paired if row["delta_macro_supported"] is not None]
    paired_summary = dict(physical_scenes=paired, units=len(deltas),
                          mean_delta_macro_supported=float(np.mean(deltas)) if deltas else None,
                          standard_deviation=float(np.std(deltas, ddof=1)) if len(deltas) > 1 else None,
                          note="Descriptive paired scene statistics; varying class support is explicit. "
                               "Not a scene-averaged replacement for the pooled class macro gate.")
    if deltas:
        means = [float(np.mean(np.asarray(deltas) * signs))
                 for signs in itertools.product((-1, 1), repeat=len(deltas))]
        paired_summary["exact_sign_flip_two_sided_p_descriptive"] = float(
            np.mean(np.abs(means) >= abs(float(np.mean(deltas))) - 1e-15))
    return dict(status=status, may_proceed_d2=status == "candidate_recall_improved_can_proceed_d2",
                same_support_budget=same_budget, baseline=baseline, arms=arms,
                missing_target_classes=missing_targets, paired_statistics=paired_summary,
                candidate_rule="six distinct classes, mandatory source top1; both arms identical rule",
                decision_rule="strict positive pooled all-12 macro true-alt-candidate recall delta; "
                              "otherwise inspect predeclared development-safe D2 curves", scenes=records)


def diagnose(cache_dir):
    outdir = Path(cache_dir).resolve()
    run = cache.read_json(outdir / "run.json")
    if run.get("status") != "completed":
        raise cache.ProtocolError("D1 diagnosis requires a completed cache")
    identity = run["identity"]
    identity_hash = cache.assert_resume_identity(run, identity)
    if identity.get("partition") != "development" or identity.get("split") != "train":
        raise cache.ProtocolError("D1 candidate diagnosis only accepts development, never holdout")
    rows = identity["scenes"]
    expected = {row["scene"] for row in rows}
    if set(run.get("scene_commit_sha256", {})) != expected:
        raise cache.ProtocolError("Run has missing or unexpected scene commits")
    records = []
    for row in rows:
        scene = row["scene"]
        folder = outdir / "scenes" / scene
        if cache.sha256_file(folder / "commit.json") != run["scene_commit_sha256"][scene]:
            raise cache.ProtocolError("Scene commit hash mismatch")
        commit = cache.read_commit(outdir, scene, identity_hash)
        pred = cache.load_npz(folder / "predictions.npz")
        targets = cache.load_npz(outdir / ("evaluator/targets_%s.npz" % scene))
        n = commit["n_points"]
        if (not np.array_equal(pred["point_id"], np.arange(n)) or
                not np.array_equal(targets["point_id"], pred["point_id"])):
            raise cache.ProtocolError("Prediction/GT original point alignment mismatch")
        candidate_arrays = {}
        for arm in cache.ARMS:
            evidence = cache.load_npz(folder / ("evidence_%s.npz" % arm))
            metadata = cache.read_json(folder / ("evidence_%s.json" % arm))["metadata"]
            cache.validate_evidence(dict(arrays=evidence, metadata=metadata), pred["baseline"])
            candidate_arrays[arm] = evidence["candidate_classes"]
        record = scene_statistics(scene, pred["baseline"], targets["target"], candidate_arrays,
                                  geometry=commit["geometry"])
        if record["arms"]["control"]["top6_true_class_coverage"]["denominator"] != row["base_counts"]:
            raise cache.ProtocolError("Evaluator labels differ from the frozen split")
        records.append(record)
    report = aggregate_statistics(records, run["support_budget"])
    report.update(format_version=1, cache_dir=str(outdir), partition="development", seed=identity["seed"],
                  sourcehash=identity["source_sha256"], identity_sha256=identity_hash,
                  run_sha256=cache.sha256_file(outdir / "run.json"),
                  model_sha256=identity["model_sha256"],
                  geometry=dict(raw_point_order=True, scene_count=len(records),
                                total_raw_points=sum(r["n_points"] for r in records)),
                  checks=dict(gpu_used=False, actual_novel_targets_used=False,
                              only_saved_evidence_and_base_targets=True, confusion_is_point_accumulated=True,
                              all12_targets_present=not report["missing_target_classes"]))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    started = time.monotonic()
    result = diagnose(args.cache_dir)
    result["cpu_wall_seconds"] = time.monotonic() - started
    cache.atomic_json(args.out, result)
    print(result["status"], flush=True)


if __name__ == "__main__":
    main()
