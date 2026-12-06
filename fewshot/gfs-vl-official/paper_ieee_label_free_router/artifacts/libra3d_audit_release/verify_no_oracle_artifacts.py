#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent

FORBIDDEN_SCREENING_COLUMNS = {
    "dataset",
    "split",
    "hm",
    "iou",
    "miou",
    "base",
    "novel",
    "reference_hm",
    "audit_hm",
    "audit_delta_hm",
    "candidate_hm",
    "delta_hm",
}

REQUIRED_SCREENING_COLUMNS = {
    "blind_pool_id",
    "blind_candidate_id",
    "family",
    "candidate",
    "screen_decision",
    "bounded_cleanup_pass",
    "screen_score",
    "delta_novel_mass",
    "delta_entropy",
    "delta_abs_margin",
    "base_to_novel_ratio",
    "high_conf_base_flip_ratio",
    "decision_locked_before_training",
    "forbidden_inputs_excluded",
}

REQUIRED_MANIFEST_KEYS = {
    "tag",
    "method",
    "batch_size",
    "tasks",
}

SCREENING_MANIFEST_KEYS = {"rule", "score", "forbidden_inputs"}
SHORT_GENERATION_KEYS = {"candidate_families", "forbidden_inputs"}
AUDIT_TRAIN_KEYS = {"forbidden_inputs_for_screening", "locked_screening_path", "locked_training_plan_path"}


def read_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        return next(reader)


def count_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return max(sum(1 for _ in csv.DictReader(handle)), 0)


def check_manifest(path: Path) -> list[str]:
    errors: list[str] = []
    data = json.loads(path.read_text(encoding="utf-8"))
    missing = REQUIRED_MANIFEST_KEYS - set(data)
    if missing:
        errors.append(f"{path}: missing manifest keys {sorted(missing)}")
    key_sets = [SCREENING_MANIFEST_KEYS, SHORT_GENERATION_KEYS, AUDIT_TRAIN_KEYS]
    if not any(keys.issubset(set(data)) for keys in key_sets):
        errors.append(
            f"{path}: manifest type is not recognized as screening, short-generation, or audit-training"
        )
    forbidden_values = data.get("forbidden_inputs", data.get("forbidden_inputs_for_screening", []))
    forbidden = [str(x).lower() for x in forbidden_values]
    expected_groups = {
        "hm": ["hm"],
        "iou": ["iou"],
        "query labels": ["query label", "query labels"],
        "test labels": ["test label", "test labels"],
        "dataset id": ["dataset id"],
        "split id": ["split id"],
    }
    for expected, needles in expected_groups.items():
        if not any(any(needle in item for needle in needles) for item in forbidden):
            errors.append(f"{path}: forbidden_inputs missing {expected!r}")
    tasks = data.get("tasks", [])
    if not isinstance(tasks, list) or not tasks:
        errors.append(f"{path}: tasks is empty or not a list")
    return errors


def check_locked_screening(path: Path) -> list[str]:
    errors: list[str] = []
    header = read_header(path)
    lower = {col.lower() for col in header}
    forbidden_hits = sorted(FORBIDDEN_SCREENING_COLUMNS & lower)
    if forbidden_hits:
        errors.append(f"{path}: forbidden screening columns {forbidden_hits}")
    missing = sorted(REQUIRED_SCREENING_COLUMNS - lower)
    if missing:
        errors.append(f"{path}: missing required screening columns {missing}")
    rows = count_rows(path)
    if rows <= 0:
        errors.append(f"{path}: no screening rows")
    return errors


def check_training_plan(path: Path) -> list[str]:
    errors: list[str] = []
    lower = {col.lower() for col in read_header(path)}
    for required in ["candidate_id", "dataset", "split", "train_config_name", "init_checkpoint", "seed"]:
        if required not in lower:
            errors.append(f"{path}: missing training-plan column {required}")
    if count_rows(path) <= 0:
        errors.append(f"{path}: no training-plan rows")
    return errors


def main() -> int:
    errors: list[str] = []
    manifests = sorted(ROOT.glob("**/manifest_*.json"))
    screenings = sorted(ROOT.glob("**/locked_screening_*.csv"))
    plans = sorted(ROOT.glob("**/locked_training_plan_*.csv"))

    if not manifests:
        errors.append("no manifest_*.json files found")
    if not screenings:
        errors.append("no locked_screening_*.csv files found")
    if not plans:
        errors.append("no locked_training_plan_*.csv files found")

    for path in manifests:
        errors.extend(check_manifest(path))
    for path in screenings:
        errors.extend(check_locked_screening(path))
    for path in plans:
        errors.extend(check_training_plan(path))

    if errors:
        print("FAIL")
        for error in errors:
            print(f"- {error}")
        return 1

    print("PASS")
    print(f"manifests={len(manifests)} locked_screening={len(screenings)} training_plans={len(plans)}")
    for path in screenings:
        print(f"screening_rows {path.relative_to(ROOT)} {count_rows(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
