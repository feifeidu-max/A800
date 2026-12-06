import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


SEEDS = (20261106, 20261107)
BRANCHES = ("source", "zero", "raw")
METRICS = ("base_iou", "novel_iou", "hm", "miou", "accuracy")
EXPECTED = {"sc200": (312, 57), "scpp": (50, 30)}
TOLERANCE = 1e-10


def load_json(path):
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def calculate(confusion):
    diagonal = np.diag(confusion).astype(np.float64)
    union = confusion.sum(axis=0) + confusion.sum(axis=1) - np.diag(confusion)
    iou = np.divide(diagonal, union, out=np.zeros_like(diagonal), where=union != 0) * 100.0
    base = float(np.mean(iou[:12]))
    novel = float(np.mean(iou[12:]))
    hm = 2.0 * base * novel / (base + novel) if base + novel else 0.0
    return {
        "base_iou": base,
        "novel_iou": novel,
        "hm": hm,
        "miou": float(np.mean(iou)),
        "accuracy": float(100.0 * diagonal.sum() / confusion.sum()),
        "class_iou": iou.tolist(),
    }


def average_dict(items):
    return {name: float(np.mean([item[name] for item in items])) for name in METRICS}


def main(root, output):
    root = Path(root).resolve(strict=True)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    summary = load_json(root / "reports" / "final_summary_a1" / "summary.json")
    acceptance = load_json(root / "reports" / "final_unified_acceptance_a1.json")
    receipt = load_json(root.parent / "receipt.json")
    differences = []
    comparisons = {"numeric_values": 0, "max_absolute_error": 0.0, "tolerance": TOLERANCE}
    checks_passed = 0

    def check(condition, location, detail=None):
        nonlocal checks_passed
        if condition:
            checks_passed += 1
        else:
            differences.append({"location": location, "detail": detail or "check failed"})

    def compare(actual, expected, location):
        comparisons["numeric_values"] += 1
        if not isinstance(expected, (int, float)) or not math.isfinite(float(expected)) or not math.isfinite(float(actual)):
            differences.append({"location": location, "actual": actual, "expected": expected})
            return
        error = abs(float(actual) - float(expected))
        comparisons["max_absolute_error"] = max(comparisons["max_absolute_error"], error)
        if error > TOLERANCE:
            differences.append({"location": location, "actual": float(actual), "expected": expected, "abs_error": error})

    def compare_metrics(actual, expected, location, classes=False):
        for name in METRICS:
            compare(actual[name], expected[name], f"{location}.{name}")
        if classes:
            check(len(actual["class_iou"]) == len(expected["class_iou"]), f"{location}.class_count")
            for index, (a, b) in enumerate(zip(actual["class_iou"], expected["class_iou"])):
                compare(a, b, f"{location}.class_iou[{index}]")

    def compare_delta(deltas, expected, location, by_rng=None):
        compare(float(np.mean(deltas)), expected["mean"], f"{location}.mean")
        compare(float(np.min(deltas)), expected["min"], f"{location}.min")
        compare(float(np.max(deltas)), expected["max"], f"{location}.max")
        check(len(expected["values"]) == len(deltas), f"{location}.count")
        for index, value in enumerate(deltas):
            compare(value, expected["values"][index], f"{location}.values[{index}]")
        for name, count in (("positive", sum(v > 0 for v in deltas)), ("negative", sum(v < 0 for v in deltas)), ("zero", sum(v == 0 for v in deltas))):
            check(expected[name] == count, f"{location}.{name}", {"actual": count, "expected": expected[name]})
        if by_rng is not None:
            for seed in SEEDS:
                vals = by_rng[seed]
                record = expected["per_rng"][str(seed)]
                compare(float(np.mean(vals)), record["mean"], f"{location}.per_rng.{seed}.mean")
                for index, value in enumerate(vals):
                    compare(value, record["values"][index], f"{location}.per_rng.{seed}[{index}]")
                for name, count in (("positive", sum(v > 0 for v in vals)), ("negative", sum(v < 0 for v in vals)), ("zero", sum(v == 0 for v in vals))):
                    check(record[name] == count, f"{location}.per_rng.{seed}.{name}")

    check(receipt.get("status") == "complete" and receipt.get("members_verified") == 758, "archive.receipt")
    check(summary.get("status") == "complete", "summary.status")
    check(summary["main_table"].get("official") is True, "summary.main_table.official")
    check(acceptance.get("status") == "complete", "acceptance.status")
    check(acceptance.get("stage_counts") == {"support": 20, "select": 20, "query": 40, "evaluate": 20}, "acceptance.stage_counts")
    expected_keys = {f"{d}_k{k}_r{r}" for d in EXPECTED for k in (1, 5) for r in range(1, 6)}
    check(len(acceptance["sources"]) == 20 and {v["key"] for v in acceptance["sources"]} == expected_keys, "acceptance.20_sources")
    sources = {item["key"]: item for item in acceptance["sources"]}
    all_paths = list((root / "runs").glob("*_evaluate_s20261106_a1/confusion.npz"))
    check(len(all_paths) == 20, "archive.20_evaluate_confusions", len(all_paths))
    settings = {}
    common_scene_sets = {}
    all_source_zero_equal = True
    for dataset, (scene_count, class_count) in EXPECTED.items():
        for shot in (1, 5):
            setting = f"{dataset}_k{shot}"
            setting_summary = next(x for x in summary["settings"] if x["dataset"] == dataset and x["shot"] == shot)
            check(setting_summary["status"] == "complete", f"summary.{setting}.status")
            check(setting_summary["coverage"]["verified"] == 5 and setting_summary["coverage"]["verified_registrations"] == [1, 2, 3, 4, 5], f"summary.{setting}.five_verified")
            check(len(setting_summary["registrations"]) == 5, f"summary.{setting}.registration_count")
            registrations = []
            for reg in range(1, 6):
                key = f"{setting}_r{reg}"
                folder = root / "runs" / f"{key}_evaluate_s20261106_a1"
                archived_metrics = load_json(folder / "metrics.json")
                identity = load_json(folder / "input_identity.json")
                audit = load_json(folder / "audit.json")
                eval_seal = load_json(folder / "seal.json")
                gt_identity = load_json(folder / "gt_identity.json")
                src = sources[key]
                reg_summary = next(x for x in setting_summary["registrations"] if x["registration"] == reg)
                check(reg_summary["status"] == "verified" and reg_summary["key"] == key, f"{key}.summary_verified")
                check(src["query_scenes_per_seed"] == scene_count and src["both_fixed_rngs"] is True and src["paired_metrics_and_confusions_verified"] is True, f"{key}.acceptance")
                check(src["checkpoint_sha256"] == identity["identity"]["checkpoint_sha256"] and acceptance["manifest_sha256"] == identity["identity"]["manifest_sha256"], f"{key}.acceptance_identity")
                check(audit.get("both_seals_and_all_predictions_verified_before_ground_truth") is True and audit.get("metric_recomputation_match") is True, f"{key}.audit")
                check(eval_seal["status"] == "complete" and eval_seal["extra"]["inference_seeds"] == list(SEEDS), f"{key}.eval_seal")
                for name in ("confusion.npz", "metrics.json", "input_identity.json"):
                    actual_hash = sha256_file(folder / name)
                    check(actual_hash == audit["artifact_sha256"][name] == eval_seal["files"][name], f"{key}.{name}.sha256")
                check(archived_metrics["num_base"] == 12 and archived_metrics["num_classes"] == class_count and archived_metrics["seeds"] == list(SEEDS), f"{key}.class_and_seed_metadata")
                scene_list = identity["query_scenes"]
                scenes = set(scene_list)
                check(len(scene_list) == len(scenes) == scene_count and scenes == set(identity["query_geometry"]) == set(gt_identity), f"{key}.evaluation_scene_identity")
                if dataset not in common_scene_sets:
                    common_scene_sets[dataset] = scenes
                check(scenes == common_scene_sets[dataset], f"{key}.dataset_scene_consistency")
                check(identity["prediction_seals"] == eval_seal["extra"]["prediction_seals"], f"{key}.prediction_seal_references")
                with np.load(folder / "confusion.npz", allow_pickle=False) as arrays:
                    matrices = arrays["confusion"]
                    seeds = arrays["seeds"].tolist()
                    branches = arrays["branches"].tolist()
                if matrices.shape != (2, 3, class_count, class_count) or seeds != list(SEEDS) or branches != list(BRANCHES):
                    raise ValueError(f"Unexpected matrix dimensions or labels for {key}")
                check(np.issubdtype(matrices.dtype, np.integer) and bool(np.all(matrices >= 0)) and bool(np.all(matrices.sum(axis=(-2, -1)) > 0)), f"{key}.valid_counts")
                identical = bool(np.array_equal(matrices[:, 0], matrices[:, 1]))
                all_source_zero_equal &= identical
                check(identical, f"{key}.source_zero_equal")
                marginal = matrices[0, 0].sum(axis=1)
                check(all(np.array_equal(matrices[i, j].sum(axis=1), marginal) for i in range(2) for j in range(3)), f"{key}.ground_truth_marginals_equal")
                per_seed = {}
                for i, seed in enumerate(SEEDS):
                    query_seal_path = root / "runs" / f"{key}_query_s{seed}_a1" / "seal.json"
                    check(sha256_file(query_seal_path) == identity["prediction_seals"][i], f"{key}.{seed}.query_seal_sha256")
                    query_seal = load_json(query_seal_path)
                    listed = [item["scene"] for item in query_seal["extra"]["scenes"]]
                    check(query_seal["status"] == "complete" and query_seal["seed"] == seed and query_seal["key"] == key and len(listed) == len(set(listed)) == scene_count and set(listed) == scenes, f"{key}.{seed}.query_scene_coverage")
                    per_seed[str(seed)] = {}
                    for j, branch in enumerate(BRANCHES):
                        result = calculate(matrices[i, j])
                        per_seed[str(seed)][branch] = result
                        compare_metrics(result, archived_metrics["per_seed"][i][branch], f"{key}.{seed}.{branch}.metrics", classes=True)
                        compare_metrics(result, reg_summary["per_seed"][i][branch], f"{key}.{seed}.{branch}.summary")
                rng_mean = {branch: average_dict([per_seed[str(seed)][branch] for seed in SEEDS]) for branch in BRANCHES}
                for branch in BRANCHES:
                    compare_metrics(rng_mean[branch], archived_metrics["equal_seed_mean"][branch], f"{key}.{branch}.rng_mean.metrics")
                    compare_metrics(rng_mean[branch], reg_summary["rng_mean"][branch], f"{key}.{branch}.rng_mean.summary")
                    class_means = np.mean([per_seed[str(seed)][branch]["class_iou"] for seed in SEEDS], axis=0)
                    for index, val in enumerate(class_means):
                        compare(val, archived_metrics["equal_seed_mean"][branch]["class_iou"][index], f"{key}.{branch}.rng_mean.class_iou[{index}]")
                deltas = {}
                for metric in METRICS:
                    per_rng = [per_seed[str(seed)]["raw"][metric] - per_seed[str(seed)]["source"][metric] for seed in SEEDS]
                    value = rng_mean["raw"][metric] - rng_mean["source"][metric]
                    deltas[metric] = {"per_seed": dict(zip(map(str, SEEDS), per_rng)), "rng_mean": value}
                    compare(value, reg_summary["delta"][metric]["rng_mean"], f"{key}.{metric}.delta.rng_mean")
                    for i, delta in enumerate(per_rng):
                        compare(delta, reg_summary["delta"][metric]["per_seed"][i], f"{key}.{metric}.delta.seed[{i}]")
                registrations.append({"key": key, "scenes_per_rng": scene_count, "source_zero_confusion_identical": identical, "per_rng": per_seed, "rng_mean": rng_mean, "delta_raw_minus_source": deltas})
            branches_mean = {branch: average_dict([r["rng_mean"][branch] for r in registrations]) for branch in BRANCHES}
            delta_summary = {}
            for branch in BRANCHES:
                compare_metrics(branches_mean[branch], summary["main_table"]["values"][setting]["branches"][branch], f"main_table.{setting}.{branch}")
                compare_metrics(branches_mean[branch], setting_summary["metrics"]["branches"][branch], f"settings.{setting}.{branch}")
            for metric in METRICS:
                values = [r["delta_raw_minus_source"][metric]["rng_mean"] for r in registrations]
                rng_values = {seed: [r["delta_raw_minus_source"][metric]["per_seed"][str(seed)] for r in registrations] for seed in SEEDS}
                delta_summary[metric] = {"mean": float(np.mean(values)), "positive": sum(v > 0 for v in values), "negative": sum(v < 0 for v in values), "zero": sum(v == 0 for v in values), "per_registration": values, "per_rng_positive": {str(seed): sum(v > 0 for v in rng_values[seed]) for seed in SEEDS}}
                compare_delta(values, summary["main_table"]["values"][setting]["delta"][metric], f"main_table.{setting}.delta.{metric}", rng_values)
                compare_delta(values, setting_summary["metrics"]["delta"][metric], f"settings.{setting}.delta.{metric}", rng_values)
            settings[setting] = {"branches": branches_mean, "delta_raw_minus_source": delta_summary, "registrations": registrations}
    check(set(summary["main_table"]["completed_settings"]) == set(settings), "summary.main_table.complete_settings")
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_root": str(root),
        "policy": {"iou": "100*diagonal/(row_sum+column_sum-diagonal), zero when union is zero", "base": "mean of first 12 class IoUs", "novel": "mean of remaining class IoUs", "hm": "harmonic mean calculated independently per RNG", "accuracy": "100*sum(diagonal)/sum(confusion)", "aggregation": "equal two RNGs per registration, then equal five registrations", "delta": "paired raw minus source in percentage points", "numeric_tolerance_pp": TOLERANCE},
        "scope": {"query_dataset_labels_read": False, "downloaded_code_executed": False, "weights_rehashed": False, "archive_receipt_members_verified": receipt.get("members_verified"), "coverage_evidence": "evaluation audit, input identities, query seal metadata and recorded GT-identity scene keys; no labels loaded", "acceptance_numeric_metrics": "not present; compared status, 20 source identities and coverage claims"},
        "status": "complete_no_differences" if not differences else "complete_with_differences",
        "summary_status": summary.get("status"),
        "main_table_official_20_verified": summary["main_table"].get("official") is True and all(s["status"] == "complete" and s["coverage"]["verified"] == 5 and len(s["registrations"]) == 5 and all(r["status"] == "verified" for r in s["registrations"]) for s in summary["settings"]) and len(summary["settings"]) == 4,
        "acceptance_status": acceptance.get("status"),
        "source_zero_equal_all_40_rngs": all_source_zero_equal,
        "comparisons": comparisons,
        "other_checks_passed": checks_passed,
        "differences": differences,
        "settings": settings,
    }
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print("status", report["status"], "comparisons", comparisons, "checks", checks_passed, "differences", len(differences))
    print("official_20", report["main_table_official_20_verified"], "source_zero", all_source_zero_equal)
    for setting, result in settings.items():
        b, d = result["branches"], result["delta_raw_minus_source"]
        print(setting, "HM", repr(b["source"]["hm"]), repr(b["raw"]["hm"]), repr(d["hm"]["mean"]), "positive", d["hm"]["positive"], "per_rng_positive", d["hm"]["per_rng_positive"], "accuracy", repr(b["source"]["accuracy"]), repr(b["raw"]["accuracy"]), repr(d["accuracy"]["mean"]), "acc_positive", d["accuracy"]["positive"])
    for item in differences[:30]:
        print("DIFFERENCE", json.dumps(item, ensure_ascii=False))
    print("report", output)
    return 0 if not differences else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python -I -B audit.py ARCHIVE_EXTRACTED OUTPUT_JSON")
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
