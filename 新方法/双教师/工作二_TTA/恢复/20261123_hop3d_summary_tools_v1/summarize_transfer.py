#!/usr/bin/env python3
"""Summarize sealed HOP3D transfer runs without reading any dataset ground truth.

Input layout (experiment root, or its ``runs`` directory)::

    <root>/runs/<key>_evaluate_s20261106_a<N>/
        seal.json  metrics.json  confusion.npz  audit.json
        gt_identity.json  input_identity.json
    <root>/runs/<key>_select_s20261106_a<N>/seal.json selection.json cost.json
    <root>/runs/<key>_query_s20261106_a<N>/seal.json cost.json
    <root>/runs/<key>_query_s20261107_a<N>/seal.json cost.json

Only the small sealed artifacts listed above are read.  Prediction files,
support banks and dataset labels are never opened.  The final evaluate stage
already verified every query prediction member against its seal, so this tool
does not traverse those large members again.  For every registration the tool
checks the seal inventory hashes for metrics/confusion/audit inputs, the sealed
metrics recomputation from confusion, source/zero identity, and the same
checkpoint/manifest/source identity across select, both query RNGs and evaluate
seals.

Missing registrations or missing provenance seals are reported as
``incomplete`` (not failure).  The official four-setting main table is filled
only when all four settings have 5/5 verified registrations; otherwise the main
table stays empty and a separately labelled partial table lists any completed
settings.

Usage::

    python summarize_transfer.py --root <experiment_root_or_runs> --out <new_dir>
    python summarize_transfer.py --root ... --out ... --attempt 1
    python summarize_transfer.py --self-test

``--out`` must not exist.  The tool writes ``summary.json`` and ``summary.md``
into it with exclusive-create semantics and never overwrites anything.
"""

from __future__ import annotations

import argparse
import datetime as _datetime
import hashlib
import json
import math
import re
import shutil
import sys
import tempfile
from pathlib import Path, PurePosixPath

sys.dont_write_bytecode = True

import numpy as np

RNG_SEEDS = (20261106, 20261107)
REGISTRATIONS = (1, 2, 3, 4, 5)
BRANCHES = ("source", "zero", "raw")
METRIC_KEYS = ("base_iou", "novel_iou", "hm", "miou", "accuracy")
SETTINGS = (("sc200", 1), ("sc200", 5), ("scpp", 1), ("scpp", 5))
NUM_CLASSES = {"sc200": 57, "scpp": 30}
NUM_BASE = 12
KEY_RE = re.compile(r"^(sc200|scpp)_k(1|5)_r([1-5])$")
HEX_RE = re.compile(r"[0-9a-f]{64}\Z")

# Historical HOP3D reference HMs from the paper/reproduction table.
# They are a separate reference column only: never used for Delta or gains.
PAPER_REFERENCE_HM = {
    ("sc200", 1): 43.12,
    ("sc200", 5): 44.56,
    ("scpp", 1): 31.01,
    ("scpp", 5): 34.28,
}

EVALUATE_MEMBERS = (
    "confusion.npz",
    "metrics.json",
    "gt_identity.json",
    "input_identity.json",
    "audit.json",
)


class SummaryError(RuntimeError):
    """Invalid input, seal mismatch, or unsupported layout."""


def need(value, message):
    if not bool(value):
        raise SummaryError(message)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _hex(value):
    return isinstance(value, str) and HEX_RE.fullmatch(value) is not None


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        need(key not in out, "duplicate JSON key: " + str(key))
        out[key] = value
    return out


def _reject_constant(value):
    raise SummaryError("non-finite JSON constant: " + str(value))


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)


def write_json_new(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def write_text_new(path, text):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def _safe_member(folder, relative):
    need(isinstance(relative, str) and relative, "invalid sealed member")
    rel = PurePosixPath(relative)
    need(not rel.is_absolute() and "\\" not in relative and ".." not in rel.parts,
         "invalid sealed member path: " + relative)
    path = Path(folder).joinpath(*rel.parts)
    need(path.is_file() and not path.is_symlink(), "missing or symlinked sealed member: " + relative)
    resolved = path.resolve()
    root = Path(folder).resolve()
    need(resolved == root or root in resolved.parents, "sealed member escapes run directory")
    return path


def load_seal(folder):
    folder = Path(folder)
    path = folder / "seal.json"
    need(path.is_file() and not path.is_symlink(), "missing seal.json: " + str(folder))
    seal = read_json(path)
    need(isinstance(seal, dict), "seal.json is not an object: " + str(folder))
    return seal, sha256_file(path)


def check_seal_identity(seal, key, stage, seed):
    need(seal.get("schema_version") == 1, "seal schema mismatch")
    need(seal.get("status") == "complete", "seal is not complete")
    need(seal.get("stage") == stage, "seal stage mismatch")
    need(seal.get("key") == key, "seal key mismatch")
    need(seal.get("seed") == seed, "seal seed mismatch")
    inputs = seal.get("inputs")
    need(isinstance(inputs, dict) and inputs.get("key") == key, "seal inputs mismatch")
    return inputs


def verify_small_members(folder, seal, names):
    folder = Path(folder)
    files = seal.get("files")
    need(isinstance(files, dict) and files, "seal lacks files inventory")
    hashes = {}
    for name in names:
        need(name in files, "seal missing member: " + name)
        path = _safe_member(folder, name)
        actual = sha256_file(path)
        need(actual == files[name], "sealed SHA mismatch: " + name)
        hashes[name] = actual
    return hashes


def _optional_cost(folder, seal):
    files = seal.get("files", {})
    if not isinstance(files, dict) or "cost.json" not in files:
        return None
    hashes = verify_small_members(folder, seal, ["cost.json"])
    del hashes
    value = read_json(Path(folder) / "cost.json")
    need(isinstance(value, dict), "cost.json is not an object")
    elapsed = value.get("elapsed")
    need(_is_number(elapsed), "cost.json lacks finite elapsed")
    return {
        "elapsed": float(elapsed),
        "peak_allocated_bytes": value.get("peak_allocated_bytes"),
        "peak_reserved_bytes": value.get("peak_reserved_bytes"),
    }


# ---------------------------------------------------------------------------
# Metric recomputation, copied semantically from bundle_v1/scannetpp_raw/evaluate.py
# ---------------------------------------------------------------------------

def summarize_confusion(matrix, num_base=NUM_BASE):
    cm = np.asarray(matrix)
    need(cm.ndim == 2 and cm.shape[0] == cm.shape[1] and 0 < num_base < len(cm)
         and cm.dtype.kind in "iu" and np.all(cm >= 0), "invalid confusion matrix")
    tp = np.diag(cm).astype(np.float64)
    union = cm.sum(axis=0, dtype=np.float64) + cm.sum(axis=1, dtype=np.float64) - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union != 0)
    base = float(iou[:num_base].mean() * 100)
    novel = float(iou[num_base:].mean() * 100)
    hm = 2 * base * novel / (base + novel) if base + novel else 0.0
    total = float(cm.sum(dtype=np.float64))
    accuracy = float(tp.sum() / total * 100) if total else 0.0
    return {
        "base_iou": base,
        "novel_iou": novel,
        "hm": hm,
        "miou": float(iou.mean() * 100),
        "accuracy": accuracy,
        "class_iou": (iou * 100).tolist(),
    }


def metric_results(matrices):
    per_seed = [
        {name: summarize_confusion(matrices[i, j]) for j, name in enumerate(BRANCHES)}
        for i in range(2)
    ]
    means = {}
    for branch in BRANCHES:
        means[branch] = {
            key: (per_seed[0][branch][key] + per_seed[1][branch][key]) / 2.0
            for key in METRIC_KEYS
        }
        means[branch]["class_iou"] = [
            (a + b) / 2.0
            for a, b in zip(per_seed[0][branch]["class_iou"], per_seed[1][branch]["class_iou"])
        ]
    return {
        "branches": list(BRANCHES),
        "per_seed": per_seed,
        "equal_seed_mean": means,
        "policy": "pooled query confusion per seed; union-zero IoU=0; average metrics across seeds",
    }


def _compare_metric(actual, expected, label):
    need(isinstance(actual, dict), "missing metric object: " + label)
    for key in METRIC_KEYS:
        value = actual.get(key)
        need(_is_number(value), "non-finite metric %s/%s" % (label, key))
        need(abs(float(value) - float(expected[key])) <= 1e-9,
             "sealed metric mismatch %s/%s" % (label, key))
    if "class_iou" in expected:
        need(isinstance(actual.get("class_iou"), list), "missing class IoU list: " + label)
        a = np.asarray(actual["class_iou"], dtype=np.float64)
        b = np.asarray(expected["class_iou"], dtype=np.float64)
        need(a.shape == b.shape and np.allclose(a, b, rtol=0, atol=1e-9),
             "sealed class IoU mismatch: " + label)


def _check_metrics(metrics, matrices, key, dataset, classes):
    need(isinstance(metrics, dict), "metrics.json is not an object")
    need(metrics.get("branches") == list(BRANCHES), "metrics branch inventory mismatch")
    need(metrics.get("seeds") == list(RNG_SEEDS), "metrics seeds mismatch")
    need(metrics.get("key") == key, "metrics key mismatch")
    need(metrics.get("dataset") == dataset, "metrics dataset mismatch")
    need(metrics.get("num_classes") == classes, "metrics class axis mismatch")
    need(metrics.get("num_base") == NUM_BASE, "metrics base axis mismatch")
    per_seed = metrics.get("per_seed")
    need(isinstance(per_seed, list) and len(per_seed) == 2, "metrics per_seed inventory mismatch")
    expected = metric_results(matrices)
    for index, row in enumerate(per_seed):
        need(isinstance(row, dict) and set(row) == set(BRANCHES), "metrics per_seed branch mismatch")
        for branch in BRANCHES:
            _compare_metric(row[branch], expected["per_seed"][index][branch],
                            "per_seed[%d]/%s" % (index, branch))
    sealed_mean = metrics.get("equal_seed_mean")
    need(isinstance(sealed_mean, dict) and set(sealed_mean) == set(BRANCHES),
         "metrics equal_seed_mean inventory mismatch")
    for branch in BRANCHES:
        _compare_metric(sealed_mean[branch], expected["equal_seed_mean"][branch],
                        "equal_seed_mean/" + branch)
    return expected


def _check_source_zero(metrics, matrices):
    for index in range(2):
        need(np.array_equal(matrices[index, 0], matrices[index, 1]),
             "source/zero confusion differ for RNG index %d" % index)
        for key in METRIC_KEYS:
            need(metrics["per_seed"][index]["source"][key] == metrics["per_seed"][index]["zero"][key],
                 "source/zero metrics differ for RNG index %d/%s" % (index, key))
    for key in METRIC_KEYS:
        need(metrics["equal_seed_mean"]["source"][key] == metrics["equal_seed_mean"]["zero"][key],
             "source/zero equal-seed metrics differ: " + key)


# ---------------------------------------------------------------------------
# Input discovery and stage verification
# ---------------------------------------------------------------------------

def resolve_runs(root):
    root = Path(root).resolve()
    need(root.is_dir(), "input root does not exist: " + str(root))
    if (root / "runs").is_dir():
        return root, root / "runs"
    if root.name == "runs" or any(root.glob("*_evaluate_s20261106_a*")):
        return root.parent, root
    raise SummaryError("input root must contain runs/ or be the runs directory: " + str(root))


def _stage_pattern(key, stage, seed):
    return re.compile(r"^" + re.escape(key) + "_" + re.escape(stage) + r"_s" + str(seed) + r"_a(\d+)$")


def find_stage_runs(runs_dir, key, stage, seed, attempt=None):
    found = []
    pattern = _stage_pattern(key, stage, seed)
    for folder in sorted(Path(runs_dir).iterdir()):
        if not folder.is_dir():
            continue
        match = pattern.match(folder.name)
        if match:
            found.append((int(match.group(1)), folder))
    if attempt is not None:
        exact = [folder for number, folder in found if number == attempt]
        return (exact[0], attempt) if len(exact) == 1 else (None, None)
    valid = []
    for number, folder in found:
        try:
            seal, _ = load_seal(folder)
            check_seal_identity(seal, key, stage, seed)
            valid.append((number, folder, seal))
        except SummaryError:
            continue
    if not valid:
        return None, None
    inputs = [entry[2]["inputs"] for entry in valid]
    need(all(item == inputs[0] for item in inputs[1:]),
         "multiple complete %s attempts have different inputs; pass --attempt" % stage)
    return valid[-1][1], valid[-1][0]


def verify_evaluate(folder, key, dataset, shot, regis):
    classes = NUM_CLASSES[dataset]
    seal, seal_sha = load_seal(folder)
    inputs = check_seal_identity(seal, key, "evaluate", 20261106)
    need(inputs.get("dataset") == dataset, "evaluate dataset identity mismatch")
    need(inputs.get("shot") == shot, "evaluate shot identity mismatch")
    need(inputs.get("regis") == regis, "evaluate registration identity mismatch")
    for field in ("manifest_sha256", "checkpoint_sha256", "config_sha256",
                  "support_sha256", "query_inventory_sha256"):
        need(_hex(inputs.get(field)), "evaluate inputs lack valid " + field)
    source_map = inputs.get("source_sha256")
    need(isinstance(source_map, dict) and source_map and all(_hex(v) for v in source_map.values()),
         "evaluate inputs lack source hashes")

    hashes = verify_small_members(folder, seal, EVALUATE_MEMBERS)
    metrics = read_json(Path(folder) / "metrics.json")
    with np.load(str(Path(folder) / "confusion.npz"), allow_pickle=False) as stored:
        need(set(stored.files) == {"confusion", "seeds", "branches"}, "confusion.npz schema mismatch")
        matrices = stored["confusion"].copy()
        seeds = stored["seeds"].copy()
        branches = stored["branches"].copy()
    need(matrices.dtype == np.int64 and matrices.shape == (2, 3, classes, classes),
         "confusion.npz array shape/dtype mismatch")
    need(np.array_equal(seeds, np.asarray(RNG_SEEDS, dtype=np.int64)), "confusion seeds mismatch")
    need(np.array_equal(branches, np.asarray(BRANCHES)), "confusion branches mismatch")
    recomputed = _check_metrics(metrics, matrices, key, dataset, classes)
    _check_source_zero(metrics, matrices)

    audit = read_json(Path(folder) / "audit.json")
    need(isinstance(audit, dict), "audit.json is not an object")
    artifact = audit.get("artifact_sha256")
    need(isinstance(artifact, dict), "audit artifact hashes missing")
    for name in ("confusion.npz", "metrics.json", "gt_identity.json", "input_identity.json"):
        need(artifact.get(name) == hashes[name], "audit hash mismatch: " + name)
    need(audit.get("metric_recomputation_match") is True, "audit metric recomputation flag is not true")
    need(audit.get("both_seals_and_all_predictions_verified_before_ground_truth") is True,
         "audit ground-truth ordering flag is not true")

    identity_file = read_json(Path(folder) / "input_identity.json")
    need(isinstance(identity_file, dict) and identity_file.get("identity") == inputs,
         "input_identity.json differs from seal inputs")

    extra = seal.get("extra")
    need(isinstance(extra, dict), "evaluate seal extra missing")
    need(extra.get("inference_seeds") == list(RNG_SEEDS), "evaluate inference seeds mismatch")
    need(extra.get("metric_recomputation_match") is True, "evaluate metric recomputation flag is not true")
    need(extra.get("query_labels_used_only_for_evaluation") is True,
         "evaluate query-label usage flag is not true")
    need(isinstance(extra.get("prediction_seals"), list) and len(extra["prediction_seals"]) == 2,
         "evaluate prediction seal inventory mismatch")

    return {
        "key": key,
        "registration": regis,
        "evaluate_dir": str(Path(folder).resolve()),
        "seal_sha256": seal_sha,
        "artifact_sha256": hashes,
        "inputs": inputs,
        "metrics": metrics,
        "recomputed": recomputed,
        "checks": {
            "seal_complete": True,
            "metrics_confusion_sha_verified": True,
            "metrics_recomputed_from_confusion": True,
            "source_zero_identical": True,
            "audit_ground_truth_ordering": True,
            "query_gt_read": False,
        },
    }


def _check_query_extra(seal, label):
    extra = seal.get("extra")
    need(isinstance(extra, dict), label + " seal extra missing")
    need(extra.get("query_gt_loaded") is False, label + " reports query GT was loaded")
    need(extra.get("full_probability_saved") is False, label + " reports full probability saved")
    need(_hex(extra.get("model_state_sha256")), label + " model state hash missing")
    need(_hex(extra.get("selection_seal_sha256")), label + " selection seal hash missing")
    return extra


def verify_provenance(runs_dir, key, evaluate, attempt=None):
    missing = []
    select_dir, select_attempt = find_stage_runs(runs_dir, key, "select", 20261106, attempt)
    q1_dir, q1_attempt = find_stage_runs(runs_dir, key, "query", 20261106, attempt)
    q2_dir, q2_attempt = find_stage_runs(runs_dir, key, "query", 20261107, attempt)
    if select_dir is None:
        missing.append("select_s20261106")
    if q1_dir is None:
        missing.append("query_s20261106")
    if q2_dir is None:
        missing.append("query_s20261107")
    if missing:
        return {"complete": False, "missing": missing}

    select_seal, select_sha = load_seal(select_dir)
    select_inputs = check_seal_identity(select_seal, key, "select", 20261106)
    q1_seal, q1_sha = load_seal(q1_dir)
    q1_inputs = check_seal_identity(q1_seal, key, "query", 20261106)
    q2_seal, q2_sha = load_seal(q2_dir)
    q2_inputs = check_seal_identity(q2_seal, key, "query", 20261107)

    need(select_inputs == evaluate["inputs"], "select inputs differ from evaluate")
    need(q1_inputs == evaluate["inputs"], "query RNG 20261106 inputs differ from evaluate")
    need(q2_inputs == evaluate["inputs"], "query RNG 20261107 inputs differ from evaluate")
    need(select_inputs.get("checkpoint_sha256") == evaluate["inputs"].get("checkpoint_sha256"),
         "checkpoint hash differs across select/evaluate")
    need(select_inputs.get("manifest_sha256") == evaluate["inputs"].get("manifest_sha256"),
         "manifest hash differs across select/evaluate")

    evaluate_extra = load_seal(Path(evaluate["evaluate_dir"]))[0].get("extra")
    need(isinstance(evaluate_extra, dict), "evaluate seal extra missing")
    need(evaluate_extra.get("prediction_seals") == [q1_sha, q2_sha],
         "evaluate prediction seals do not match the two query seals")

    select_extra = select_seal.get("extra")
    need(isinstance(select_extra, dict), "select seal extra missing")
    need(_hex(select_extra.get("model_state_sha256")), "select model state hash missing")
    q1_extra = _check_query_extra(q1_seal, "query RNG 20261106")
    q2_extra = _check_query_extra(q2_seal, "query RNG 20261107")
    need(q1_extra["selection_seal_sha256"] == select_sha,
         "query RNG 20261106 selection seal hash mismatch")
    need(q2_extra["selection_seal_sha256"] == select_sha,
         "query RNG 20261107 selection seal hash mismatch")
    need(q1_extra["model_state_sha256"] == q2_extra["model_state_sha256"] ==
         select_extra["model_state_sha256"], "model state hash differs across select/query")

    # selection.json is the only place lambda/T/alpha are recorded.
    select_hashes = verify_small_members(select_dir, select_seal, ["selection.json"])
    selection = read_json(Path(select_dir) / "selection.json")
    need(isinstance(selection, dict), "selection.json is not an object")
    need(selection.get("model_state_sha256") == select_extra["model_state_sha256"],
         "selection.json model state hash mismatch")
    need(isinstance(selection.get("alpha"), (int, float)) and not isinstance(selection.get("alpha"), bool),
         "selection.json alpha missing")
    need(_is_number(selection.get("alpha")), "selection.json alpha is not finite")
    if float(selection["alpha"]) > 0:
        need(_is_number(selection.get("temperature")), "selection.json temperature missing for alpha>0")
        need(selection.get("lambda_rel") is not None, "selection.json lambda_rel missing for alpha>0")

    support_checked = False
    support_dir, support_attempt = find_stage_runs(runs_dir, key, "support", 20261106, attempt)
    if support_dir is not None:
        support_seal, support_sha = load_seal(support_dir)
        check_seal_identity(support_seal, key, "support", 20261106)
        need(select_extra.get("support_seal_sha256") == support_sha,
             "select support seal hash mismatch")
        support_checked = True

    select_cost = _optional_cost(select_dir, select_seal)
    q1_cost = _optional_cost(q1_dir, q1_seal)
    q2_cost = _optional_cost(q2_dir, q2_seal)
    evaluate_cost = _optional_cost(Path(evaluate["evaluate_dir"]), load_seal(Path(evaluate["evaluate_dir"]))[0])

    selection_public = {
        "alpha": float(selection["alpha"]),
        "temperature": float(selection["temperature"]) if _is_number(selection.get("temperature")) else None,
        "lambda_rel": float(selection["lambda_rel"]) if _is_number(selection.get("lambda_rel")) else None,
        "lambda_abs": None,
        "baseline_nll": selection.get("baseline_nll"),
        "selected_nll": selection.get("selected_nll"),
        "fold_strategy": selection.get("fold_strategy"),
        "fold_count": selection.get("fold_count"),
    }
    final = selection.get("final")
    if isinstance(final, dict) and _is_number(final.get("lambda_abs")):
        selection_public["lambda_abs"] = float(final["lambda_abs"])

    return {
        "complete": True,
        "missing": [],
        "select_dir": str(Path(select_dir).resolve()),
        "select_attempt": select_attempt,
        "query_dirs": {
            "20261106": str(Path(q1_dir).resolve()),
            "20261107": str(Path(q2_dir).resolve()),
        },
        "query_attempts": {"20261106": q1_attempt, "20261107": q2_attempt},
        "select_seal_sha256": select_sha,
        "query_seal_sha256": {"20261106": q1_sha, "20261107": q2_sha},
        "selection": selection_public,
        "selection_sha256": select_hashes["selection.json"],
        "cost": {
            "select_seconds": select_cost["elapsed"] if select_cost else None,
            "query_seconds": {
                "20261106": q1_cost["elapsed"] if q1_cost else None,
                "20261107": q2_cost["elapsed"] if q2_cost else None,
            },
            "evaluate_seconds": evaluate_cost["elapsed"] if evaluate_cost else None,
            "peak_allocated_bytes": max(
                [v for v in (
                    select_cost.get("peak_allocated_bytes") if select_cost else None,
                    q1_cost.get("peak_allocated_bytes") if q1_cost else None,
                    q2_cost.get("peak_allocated_bytes") if q2_cost else None,
                ) if _is_number(v)] or [None]
            ),
        },
        "support_seal_checked": support_checked,
        "checks": {
            "same_inputs_across_select_query_evaluate": True,
            "same_checkpoint_and_manifest": True,
            "query_gt_not_loaded": True,
            "evaluate_used_the_two_query_seals": True,
        },
    }


def load_registration(runs_dir, dataset, shot, regis, attempt=None):
    key = "%s_k%d_r%d" % (dataset, shot, regis)
    base = {"key": key, "dataset": dataset, "shot": shot, "registration": regis}
    try:
        evaluate_dir, evaluate_attempt = find_stage_runs(runs_dir, key, "evaluate", 20261106, attempt)
    except SummaryError as error:
        return dict(base, status="invalid_evaluate", errors=[str(error)])
    if evaluate_dir is None:
        return dict(base, status="missing_evaluate", errors=[], missing=["evaluate_s20261106"])
    try:
        evaluate = verify_evaluate(evaluate_dir, key, dataset, shot, regis)
    except SummaryError as error:
        return dict(base, status="invalid_evaluate", errors=[str(error)], evaluate_dir=str(evaluate_dir))
    try:
        provenance = verify_provenance(runs_dir, key, evaluate, attempt)
    except SummaryError as error:
        return dict(base, status="invalid_provenance", errors=[str(error)], evaluate=evaluate)
    if not provenance["complete"]:
        return dict(base, status="missing_provenance", errors=[], evaluate=evaluate,
                    missing=provenance["missing"])
    return dict(base, status="verified", errors=[], evaluate=evaluate, provenance=provenance)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _mean(values):
    values = [float(v) for v in values if _is_number(v)]
    return sum(values) / len(values) if values else None


def _minmax(values):
    values = [float(v) for v in values if _is_number(v)]
    return (min(values), max(values)) if values else (None, None)


def _per_registration_public(record):
    if record["status"] not in ("verified", "missing_provenance", "invalid_provenance"):
        return {
            "key": record["key"],
            "registration": record["registration"],
            "status": record["status"],
            "missing": record.get("missing", []),
            "errors": record.get("errors", []),
        }
    evaluate = record["evaluate"]
    metrics = evaluate["metrics"]
    public = {
        "key": record["key"],
        "registration": record["registration"],
        "status": record["status"],
        "evaluate_dir": evaluate["evaluate_dir"],
        "evaluate_seal_sha256": evaluate["seal_sha256"],
        "rng_mean": {
            branch: {key: metrics["equal_seed_mean"][branch][key] for key in METRIC_KEYS}
            for branch in BRANCHES
        },
        "per_seed": [
            {branch: {key: metrics["per_seed"][index][branch][key] for key in METRIC_KEYS}
             for branch in BRANCHES}
            for index in range(2)
        ],
        "delta": {},
        "checks": dict(evaluate["checks"]),
        "errors": list(record.get("errors", [])),
    }
    for key in METRIC_KEYS:
        public["delta"][key] = {
            "rng_mean": metrics["equal_seed_mean"]["raw"][key] - metrics["equal_seed_mean"]["source"][key],
            "per_seed": [
                metrics["per_seed"][index]["raw"][key] - metrics["per_seed"][index]["source"][key]
                for index in range(2)
            ],
        }
    if record["status"] == "verified":
        public["selection"] = record["provenance"]["selection"]
        public["cost"] = record["provenance"]["cost"]
        public["checks"].update(record["provenance"]["checks"])
        public["checks"]["query_gt_not_loaded"] = True
    else:
        public["selection"] = None
        public["cost"] = None
        public["missing"] = record.get("missing", [])
    return public


def aggregate_metrics(records):
    need(records, "no verified registrations")
    branches = {}
    for branch in BRANCHES:
        branches[branch] = {
            key: _mean([r["evaluate"]["metrics"]["equal_seed_mean"][branch][key] for r in records])
            for key in METRIC_KEYS
        }
    delta = {}
    for key in METRIC_KEYS:
        values = [
            r["evaluate"]["metrics"]["equal_seed_mean"]["raw"][key]
            - r["evaluate"]["metrics"]["equal_seed_mean"]["source"][key]
            for r in records
        ]
        per_rng = {}
        for index, seed in enumerate(RNG_SEEDS):
            rng_values = [
                r["evaluate"]["metrics"]["per_seed"][index]["raw"][key]
                - r["evaluate"]["metrics"]["per_seed"][index]["source"][key]
                for r in records
            ]
            per_rng[str(seed)] = {
                "mean": _mean(rng_values),
                "positive": sum(v > 0 for v in rng_values),
                "zero": sum(v == 0 for v in rng_values),
                "negative": sum(v < 0 for v in rng_values),
                "values": rng_values,
            }
        delta[key] = {
            "mean": _mean(values),
            "positive": sum(v > 0 for v in values),
            "zero": sum(v == 0 for v in values),
            "negative": sum(v < 0 for v in values),
            "min": min(values),
            "max": max(values),
            "values": values,
            "per_rng": per_rng,
        }
        need(abs(delta[key]["mean"] - (branches["raw"][key] - branches["source"][key])) <= 1e-9,
             "paired delta identity failed for " + key)
    return {
        "n_registrations": len(records),
        "branches": branches,
        "delta": delta,
        "policy": "equal RNG mean per registration, then equal registration mean; Delta is raw-source paired by registration",
    }


def aggregate_params(records):
    values = {}
    for field in ("lambda_rel", "temperature", "alpha", "lambda_abs"):
        vals = [
            r["provenance"]["selection"].get(field) for r in records
            if r.get("provenance") and _is_number(r["provenance"]["selection"].get(field))
        ]
        low, high = _minmax(vals)
        values[field] = {
            "mean": _mean(vals),
            "min": low,
            "max": high,
            "count": len(vals),
            "missing": len(records) - len(vals),
            "values": vals,
        }
    return values


def aggregate_cost(records):
    select = [r["provenance"]["cost"]["select_seconds"] for r in records
              if r.get("provenance") and r["provenance"]["cost"].get("select_seconds") is not None]
    q1 = [r["provenance"]["cost"]["query_seconds"]["20261106"] for r in records
          if r.get("provenance") and r["provenance"]["cost"]["query_seconds"].get("20261106") is not None]
    q2 = [r["provenance"]["cost"]["query_seconds"]["20261107"] for r in records
          if r.get("provenance") and r["provenance"]["cost"]["query_seconds"].get("20261107") is not None]
    evaluate = [r["provenance"]["cost"]["evaluate_seconds"] for r in records
                if r.get("provenance") and r["provenance"]["cost"].get("evaluate_seconds") is not None]
    totals = []
    for r in records:
        if not r.get("provenance"):
            continue
        cost = r["provenance"]["cost"]
        parts = [cost.get("select_seconds"), cost["query_seconds"].get("20261106"),
                 cost["query_seconds"].get("20261107"), cost.get("evaluate_seconds")]
        parts = [v for v in parts if _is_number(v)]
        if parts:
            totals.append(sum(parts))
    peaks = [r["provenance"]["cost"].get("peak_allocated_bytes") for r in records
             if r.get("provenance") and _is_number(r["provenance"]["cost"].get("peak_allocated_bytes"))]
    result = {
        "select_seconds": {"mean": _mean(select), "total": sum(select) if select else None, "n": len(select)},
        "query_seconds_per_rng": {
            "20261106": {"mean": _mean(q1), "total": sum(q1) if q1 else None, "n": len(q1)},
            "20261107": {"mean": _mean(q2), "total": sum(q2) if q2 else None, "n": len(q2)},
        },
        "evaluate_seconds": {"mean": _mean(evaluate), "total": sum(evaluate) if evaluate else None, "n": len(evaluate)},
        "registration_total_seconds": {"mean": _mean(totals), "total": sum(totals) if totals else None, "n": len(totals)},
        "peak_allocated_bytes": {"max": max(peaks) if peaks else None, "n": len(peaks)},
        "note": "stage wall-clock only; excludes one-off source extraction/environment build; evaluate has no cost.json in v3",
    }
    return result


def build_setting(dataset, shot, records):
    verified = [r for r in records if r["status"] == "verified"]
    evaluate_present = [r for r in records if r["status"] != "missing_evaluate"]
    invalid = [r for r in records if r["status"] in ("invalid_evaluate", "invalid_provenance")]
    status = "complete" if len(verified) == len(REGISTRATIONS) else "incomplete"
    setting = {
        "setting": "%s_k%d" % (dataset, shot),
        "dataset": dataset,
        "shot": shot,
        "status": status,
        "coverage": {
            "expected": len(REGISTRATIONS),
            "evaluate_present": len(evaluate_present),
            "verified": len(verified),
            "missing_evaluate": [r["registration"] for r in records if r["status"] == "missing_evaluate"],
            "missing_provenance": [r["registration"] for r in records if r["status"] == "missing_provenance"],
            "invalid": [r["registration"] for r in invalid],
            "verified_registrations": [r["registration"] for r in verified],
        },
        "registrations": [_per_registration_public(r) for r in records],
        "paper_reference_hm": PAPER_REFERENCE_HM[(dataset, shot)],
        "paper_reference_note": "historical paper/reproduction reference only; never used for Delta or gain counts",
        "metrics": None,
        "partial_metrics": None,
        "params": None,
        "partial_params": None,
        "cost": None,
        "partial_cost": None,
    }
    if verified:
        aggregate = aggregate_metrics(verified)
        params = aggregate_params(verified)
        cost = aggregate_cost(verified)
        if status == "complete":
            setting["metrics"] = aggregate
            setting["params"] = params
            setting["cost"] = cost
        else:
            setting["partial_metrics"] = dict(aggregate, partial=True, not_for_main_table=True)
            setting["partial_params"] = dict(params, partial=True, not_for_main_table=True)
            setting["partial_cost"] = dict(cost, partial=True, not_for_main_table=True)
    return setting


def build_summary(root, out, attempt=None):
    root, runs_dir = resolve_runs(root)
    out = Path(out).resolve()
    need(not out.exists(), "output directory already exists: " + str(out))
    records = {setting: [load_registration(runs_dir, setting[0], setting[1], regis, attempt)
                         for regis in REGISTRATIONS]
               for setting in SETTINGS}
    settings = [build_setting(dataset, shot, records[(dataset, shot)]) for dataset, shot in SETTINGS]
    all_invalid = any(s["coverage"]["invalid"] for s in settings)
    all_complete = all(s["status"] == "complete" for s in settings)
    status = "failed" if all_invalid else ("complete" if all_complete else "incomplete")
    verified_records = [r for group in records.values() for r in group if r["status"] == "verified"]
    any_evaluate = any(r["status"] != "missing_evaluate" for group in records.values() for r in group)
    main_table = {
        "official": all_complete,
        "values": ({
            s["setting"]: s["metrics"] for s in settings
        } if all_complete else None),
        "completed_settings": [s["setting"] for s in settings if s["status"] == "complete"],
        "note": "the official four-setting main table is filled only when all four settings have 5/5 verified registrations",
    }
    summary = {
        "schema_version": 1,
        "tool": "summarize_transfer.py",
        "generated_utc": _datetime.datetime.now(_datetime.timezone.utc).isoformat(),
        "root": str(root),
        "runs_dir": str(runs_dir.resolve()),
        "out": str(out),
        "status": status,
        "policy": {
            "rng_seeds": list(RNG_SEEDS),
            "registrations": list(REGISTRATIONS),
            "branches": list(BRANCHES),
            "rng_weighting": "two fixed RNGs equal weight within each registration",
            "registration_weighting": "five registrations equal weight",
            "delta_baseline": "source",
            "delta_definition": "raw-source after equal RNG averaging, paired by registration, then equal mean over verified registrations",
            "main_table_complete_only": True,
            "paper_reference_used_in_delta": False,
            "query_gt_read": False,
            "dataset_ground_truth_read": False,
        },
        "checks": {
            "seals_verified": bool(any_evaluate and not all_invalid),
            "metrics_confusion_sha_verified": bool(any_evaluate and not all_invalid),
            "metrics_recomputed_from_confusion": bool(verified_records) and all(
                r.get("evaluate", {}).get("checks", {}).get("metrics_recomputed_from_confusion", False)
                for r in verified_records
            ),
            "source_zero_identical": bool(verified_records) and all(
                r.get("evaluate", {}).get("checks", {}).get("source_zero_identical", False)
                for r in verified_records
            ),
            "cross_stage_inputs_identical": bool(verified_records) and all(
                r.get("provenance", {}).get("checks", {}).get("same_inputs_across_select_query_evaluate", False)
                for r in verified_records
            ),
            "same_checkpoint_and_manifest": bool(verified_records) and all(
                r.get("provenance", {}).get("checks", {}).get("same_checkpoint_and_manifest", False)
                for r in verified_records
            ),
            "query_gt_not_loaded": True,
            "paper_reference_used_in_delta": False,
        },
        "main_table": main_table,
        "settings": settings,
        "paper_reference": {
            "values": {"%s_k%d" % k: v for k, v in PAPER_REFERENCE_HM.items()},
            "note": "historical paper/reproduction HMs for HOP3D; separate reference column only, not used in Delta",
        },
    }
    markdown = render_markdown(summary)
    need(len(markdown.encode("utf-8")) < 240000, "summary.md exceeds 240000 bytes")
    out.mkdir(parents=True, exist_ok=False)
    write_json_new(out / "summary.json", summary)
    write_text_new(out / "summary.md", markdown)
    return summary


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------

def _fmt(value, digits=4, signed=False):
    if not _is_number(value):
        return "—"
    if signed:
        return ("%+." + str(digits) + "f") % float(value)
    return ("%." + str(digits) + "f") % float(value)


def _triple(metrics, key):
    return "%s / %s / %s" % (
        _fmt(metrics["branches"]["source"][key]),
        _fmt(metrics["branches"]["raw"][key]),
        _fmt(metrics["delta"][key]["mean"], signed=True),
    )


def _coverage_text(setting):
    coverage = setting["coverage"]
    if setting["status"] == "complete":
        return "complete (5/5)"
    parts = ["incomplete"]
    if coverage["verified"] != coverage["expected"]:
        parts.append("verified %d/5" % coverage["verified"])
    if coverage["evaluate_present"] != coverage["expected"]:
        parts.append("evaluate %d/5" % coverage["evaluate_present"])
    if coverage["missing_evaluate"]:
        parts.append("缺 evaluate r" + ",r".join(map(str, coverage["missing_evaluate"])))
    if coverage["missing_provenance"]:
        parts.append("缺 provenance r" + ",r".join(map(str, coverage["missing_provenance"])))
    if coverage["invalid"]:
        parts.append("invalid r" + ",r".join(map(str, coverage["invalid"])))
    return "；".join(parts)


def render_markdown(summary):
    lines = []
    lines.append("# HOP3D 补实验封存结果汇总")
    lines.append("")
    lines.append("- 生成时间（UTC）：`%s`" % summary["generated_utc"])
    lines.append("- 实验根：`%s`" % summary["root"])
    lines.append("- 汇总状态：**%s**" % summary["status"])
    lines.append("- 口径：每个注册先对 2 个固定 RNG（20261106 / 20261107）指标等权平均，再对 5 个注册等权平均；Δ 为 raw−source 的配对均值。")
    lines.append("- 只读封存小产物与混淆矩阵；未读取数据集真值，未重新推理。")
    lines.append("")
    official = bool(summary["main_table"]["official"])
    if official:
        lines.append("## 1. 正式主表（4/4 设置均达到 5/5 完整覆盖）")
        lines.append("")
        lines.append("| 设置 | 状态 / 覆盖 | Base (S / R / Δ) | Novel (S / R / Δ) | HM (S / R / Δ) | mIoU (S / R / Δ) | Acc (S / R / Δ) | 历史参考 HM* |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for setting in summary["settings"]:
            metrics = setting["metrics"]
            cells = [_triple(metrics, key) for key in METRIC_KEYS]
            lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
                setting["setting"], _coverage_text(setting), *cells,
                _fmt(setting["paper_reference_hm"], digits=2)))
        lines.append("")
        lines.append("S = source，R = raw，Δ = R−S。source 与 zero 在封存混淆和指标中逐项相同，主表不重复列 zero。历史参考 HM 仅作单独参考列，不参与 Δ、正增益统计或任何排序。")
    else:
        lines.append("## 1. 正式主表（未完成，不得作为正式结果）")
        lines.append("")
        lines.append("四个设置未全部达到 5/5 完整覆盖，因此不填正式主表数值；仅列状态、覆盖与单独的历史参考列。")
        lines.append("")
        lines.append("| 设置 | 状态 / 覆盖 | Base | Novel | HM | mIoU | Acc | 历史参考 HM* |")
        lines.append("|---|---|---|---|---|---|---|---:|")
        for setting in summary["settings"]:
            lines.append("| %s | %s | — | — | — | — | — | %s |" % (
                setting["setting"], _coverage_text(setting),
                _fmt(setting["paper_reference_hm"], digits=2)))
        lines.append("")
        completed = [s for s in summary["settings"] if s["metrics"] is not None]
        if completed:
            lines.append("### 1b. 已完成设置的部分结果（非正式主表）")
            lines.append("")
            lines.append("| 设置 | 状态 / 覆盖 | Base (S / R / Δ) | Novel (S / R / Δ) | HM (S / R / Δ) | mIoU (S / R / Δ) | Acc (S / R / Δ) |")
            lines.append("|---|---|---:|---:|---:|---:|---:|")
            for setting in completed:
                metrics = setting["metrics"]
                cells = [_triple(metrics, key) for key in METRIC_KEYS]
                lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
                    setting["setting"], _coverage_text(setting), *cells))
            lines.append("")
            lines.append("这些行只覆盖已完成设置，不能据此宣称四设置结论，也不能替代正式主表。")
        lines.append("")
        lines.append("历史参考 HM 仅作单独参考列，不参与 Δ、正增益统计或任何排序。")
    lines.append("")
    lines.append("## 2. Δ 配对统计（5 注册等权）")
    lines.append("")
    lines.append("| 设置 | HM Δ | HM 正增益注册 | HM RNG1 Δ | HM RNG2 Δ | Base Δ | Novel Δ | mIoU Δ | Acc Δ |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for setting in summary["settings"]:
        metrics = setting["metrics"]
        if metrics is None:
            lines.append("| %s | — | — | — | — | — | — | — | — |" % setting["setting"])
            continue
        delta = metrics["delta"]
        lines.append("| %s | %s | %d/5 | %s | %s | %s | %s | %s | %s |" % (
            setting["setting"], _fmt(delta["hm"]["mean"], signed=True), delta["hm"]["positive"],
            _fmt(delta["hm"]["per_rng"]["20261106"]["mean"], signed=True),
            _fmt(delta["hm"]["per_rng"]["20261107"]["mean"], signed=True),
            _fmt(delta["base_iou"]["mean"], signed=True),
            _fmt(delta["novel_iou"]["mean"], signed=True),
            _fmt(delta["miou"]["mean"], signed=True),
            _fmt(delta["accuracy"]["mean"], signed=True)))
    lines.append("")
    lines.append("各指标的正增益注册数：")
    lines.append("")
    lines.append("| 设置 | Base | Novel | HM | mIoU | Acc |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for setting in summary["settings"]:
        metrics = setting["metrics"]
        if metrics is None:
            lines.append("| %s | — | — | — | — | — |" % setting["setting"])
            continue
        lines.append("| %s | %d/5 | %d/5 | %d/5 | %d/5 | %d/5 |" % (
            setting["setting"], *[metrics["delta"][key]["positive"] for key in METRIC_KEYS]))
    lines.append("")
    lines.append("每 RNG 的 HM Δ 分布（均值 / 正增益数）：")
    lines.append("")
    lines.append("| 设置 | RNG 20261106 | RNG 20261107 |")
    lines.append("|---|---:|---:|")
    for setting in summary["settings"]:
        metrics = setting["metrics"]
        if metrics is None:
            lines.append("| %s | — | — |" % setting["setting"])
            continue
        p = metrics["delta"]["hm"]["per_rng"]
        lines.append("| %s | %s / %d/5 | %s / %d/5 |" % (
            setting["setting"],
            _fmt(p["20261106"]["mean"], signed=True), p["20261106"]["positive"],
            _fmt(p["20261107"]["mean"], signed=True), p["20261107"]["positive"]))
    lines.append("")
    lines.append("## 3. λ / T / α 与成本")
    lines.append("")
    lines.append("| 设置 | λ_rel 均值 [min,max] | T 均值 [min,max] | α 均值 [min,max] | select 秒/注册 | query 秒/注册/RNG | evaluate 秒/注册 | 阶段总秒/注册 | 峰值 GB |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for setting in summary["settings"]:
        params = setting["params"]
        cost = setting["cost"]
        if params is None or cost is None:
            lines.append("| %s | — | — | — | — | — | — | — | — |" % setting["setting"])
            continue
        def pr(field):
            item = params[field]
            if item["mean"] is None:
                return "—"
            return "%s [%s, %s]" % (_fmt(item["mean"], 4), _fmt(item["min"], 4), _fmt(item["max"], 4))
        query_mean = _mean([cost["query_seconds_per_rng"]["20261106"]["mean"],
                            cost["query_seconds_per_rng"]["20261107"]["mean"]])
        peak = cost["peak_allocated_bytes"]["max"]
        peak_gb = float(peak) / (1024 ** 3) if _is_number(peak) else None
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            setting["setting"], pr("lambda_rel"), pr("temperature"), pr("alpha"),
            _fmt(cost["select_seconds"]["mean"], 2), _fmt(query_mean, 2),
            _fmt(cost["evaluate_seconds"]["mean"], 2),
            _fmt(cost["registration_total_seconds"]["mean"], 2), _fmt(peak_gb, 2)))
    lines.append("")
    lines.append("λ_rel 为支持选择网格的相对 λ；最终拟合 `lambda_abs` 的均值/范围见 summary.json 的 `params.lambda_abs`。成本口径：select / query / evaluate 各阶段 wall-clock 的均值或合计；不含一次性源特征抽取、环境构建与数据准备。v3 evaluate 阶段没有 cost.json，evaluate 秒数通常为空。")
    lines.append("")
    lines.append("## 4. 逐注册明细")
    lines.append("")
    lines.append("| 设置 | 注册 | 状态 | HM source | HM raw | HM Δ | λ_rel | T | α | select s | query s (RNG1+RNG2) | 峰值 GB |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for setting in summary["settings"]:
        for reg in setting["registrations"]:
            if reg.get("rng_mean"):
                rng = reg["rng_mean"]
                delta_hm = reg["delta"]["hm"]["rng_mean"]
                sel = reg.get("selection") or {}
                cost = reg.get("cost") or {}
                qcost = cost.get("query_seconds", {}) if isinstance(cost, dict) else {}
                qsum = None
                if _is_number(qcost.get("20261106")) or _is_number(qcost.get("20261107")):
                    qsum = sum(v for v in (qcost.get("20261106"), qcost.get("20261107")) if _is_number(v))
                peak = cost.get("peak_allocated_bytes") if isinstance(cost, dict) else None
                peak_gb = float(peak) / (1024 ** 3) if _is_number(peak) else None
                lines.append("| %s | r%d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    setting["setting"], reg["registration"], reg["status"],
                    _fmt(rng["source"]["hm"]), _fmt(rng["raw"]["hm"]), _fmt(delta_hm, signed=True),
                    _fmt(sel.get("lambda_rel")), _fmt(sel.get("temperature")), _fmt(sel.get("alpha")),
                    _fmt(cost.get("select_seconds") if isinstance(cost, dict) else None, 2),
                    _fmt(qsum, 2), _fmt(peak_gb, 2)))
            else:
                lines.append("| %s | r%d | %s | — | — | — | — | — | — | — | — | — |" % (
                    setting["setting"], reg["registration"], reg["status"]))
    lines.append("")
    lines.append("## 5. 核验与覆盖")
    lines.append("")
    checks = summary["checks"]
    lines.append("- 封存与 SHA：%s" % ("通过" if checks["seals_verified"] else "存在失败项"))
    lines.append("- metrics / confusion 封存哈希：%s" % ("通过" if checks["metrics_confusion_sha_verified"] else "存在失败项"))
    lines.append("- metrics 由 confusion 重算一致：%s" % ("通过" if checks["metrics_recomputed_from_confusion"] else "存在失败项"))
    lines.append("- source / zero 逐项相同：%s" % ("通过" if checks["source_zero_identical"] else "存在失败项"))
    lines.append("- select / query / evaluate 的 checkpoint、manifest、source 等 inputs 相同：%s" % (
        "通过" if checks["cross_stage_inputs_identical"] and checks["same_checkpoint_and_manifest"] else "存在失败项"))
    lines.append("- 无 queryGT 读取：工具未打开任何数据集文件；封存 flags 要求 query_gt_loaded=false、query_labels_used_only_for_evaluation=true。")
    lines.append("")
    incomplete = [s for s in summary["settings"] if s["status"] != "complete"]
    if incomplete:
        lines.append("不完整设置（主表不填完整均值）：")
        lines.append("")
        for setting in incomplete:
            coverage = setting["coverage"]
            lines.append("- **%s**：verified %d/5；evaluate %d/5；缺 evaluate %s；缺 provenance %s；invalid %s。" % (
                setting["setting"], coverage["verified"], coverage["evaluate_present"],
                coverage["missing_evaluate"] or "无", coverage["missing_provenance"] or "无",
                coverage["invalid"] or "无"))
    else:
        lines.append("四设置均达到 5/5 完整覆盖。")
    errors = [(s["setting"], r["registration"], r["status"], r.get("errors", []))
              for s in summary["settings"] for r in s["registrations"] if r.get("errors")]
    if errors:
        lines.append("")
        lines.append("无效项：")
        for setting, reg, status, errs in errors:
            lines.append("- %s r%d：%s；%s" % (setting, reg, status, "；".join(errs)))
    lines.append("")
    lines.append("## 6. 历史参考列（不参与 Δ）")
    lines.append("")
    lines.append("| 设置 | 历史参考 HM |")
    lines.append("|---|---:|")
    for setting in summary["settings"]:
        lines.append("| %s | %s |" % (setting["setting"], _fmt(setting["paper_reference_hm"], digits=2)))
    lines.append("")
    lines.append("这些 HM 来自历史论文/复现表（HOP3D 参考），仅用于单独对照。它们不是本次封存结果，不参与 Δ、正增益注册数、均值或任何显著性判断；评测口径也未必与本机 v3 完全一致。")
    lines.append("")
    lines.append("---")
    lines.append("本文件由 `summarize_transfer.py` 生成。没有真实完整结果时，缺失项保持 `—` / `incomplete`，不会填入推测值。")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Synthetic structural self-check (no real scores, no real experiment data)
# ---------------------------------------------------------------------------

def _synthetic_cm(classes, seed, regis, raw):
    rng = np.random.RandomState(20261123 + seed + regis * 1000 + (1 if raw else 0))
    cm = np.zeros((classes, classes), dtype=np.int64)
    for row in range(classes):
        total = int(12 + (row * 7 + seed % 17 + regis * 3) % 13)
        correct = int(total * (0.90 if raw else 0.72))
        cm[row, row] += correct
        wrong = total - correct
        if wrong:
            col = (row + 1 + int(rng.randint(0, 3))) % classes
            if col == row:
                col = (col + 1) % classes
            cm[row, col] += wrong
    return cm


def _synthetic_inputs(dataset, shot, regis):
    token = lambda label: hashlib.sha256(("%s/%s/%s" % (dataset, shot, label)).encode()).hexdigest()
    return {
        "key": "%s_k%d_r%d" % (dataset, shot, regis),
        "dataset": dataset,
        "shot": shot,
        "regis": regis,
        "manifest_sha256": token("manifest"),
        "ledger_sha256": token("ledger"),
        "config_sha256": token("config"),
        "checkpoint_sha256": token("checkpoint"),
        "support_sha256": token("support"),
        "source_sha256": {"pointcept/datasets/defaults.py": token("source")},
        "query_inventory_sha256": token("query_inventory"),
    }


def _write_synthetic_stage(folder, stage, key, seed, inputs, files, extra):
    folder.mkdir(parents=True, exist_ok=False)
    for name, value in files.items():
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, np.ndarray) or (isinstance(value, dict) and "__npz__" in value):
            arrays = value["__npz__"] if isinstance(value, dict) else value
            with target.open("xb") as stream:
                np.savez_compressed(stream, **arrays)
        elif isinstance(value, (dict, list)):
            write_json_new(target, value)
        else:
            raise SummaryError("unsupported synthetic stage member")
    seal = {
        "schema_version": 1,
        "status": "complete",
        "stage": stage,
        "key": key,
        "seed": seed,
        "inputs": inputs,
        "files": {name: sha256_file(folder / name) for name in files},
        "extra": extra,
    }
    write_json_new(folder / "seal.json", seal)
    return sha256_file(folder / "seal.json")


def _make_synthetic_root(root):
    for dataset, shot in SETTINGS:
        classes = NUM_CLASSES[dataset]
        for regis in REGISTRATIONS:
            key = "%s_k%d_r%d" % (dataset, shot, regis)
            inputs = _synthetic_inputs(dataset, shot, regis)
            model_state = hashlib.sha256(("model/" + key).encode()).hexdigest()

            select_dir = root / "runs" / (key + "_select_s20261106_a1")
            selection = {
                "alpha": 0.4,
                "temperature": 0.2,
                "lambda_rel": 0.1,
                "model_state_sha256": model_state,
                "final": {"lambda_abs": 0.3, "fit_count": 1},
            }
            select_sha = _write_synthetic_stage(
                select_dir, "select", key, 20261106, inputs,
                {"selection.json": selection, "cost.json": {"elapsed": 1.0 + 0.1 * regis}},
                {"model_state_sha256": model_state},
            )

            query_shas = {}
            for seed in RNG_SEEDS:
                query_dir = root / "runs" / ("%s_query_s%d_a1" % (key, seed))
                query_shas[seed] = _write_synthetic_stage(
                    query_dir, "query", key, seed, inputs,
                    {"cost.json": {"elapsed": 2.0 + 0.1 * regis}},
                    {"model_state_sha256": model_state, "selection_seal_sha256": select_sha,
                     "query_gt_loaded": False, "full_probability_saved": False},
                )

            matrices = np.zeros((2, 3, classes, classes), dtype=np.int64)
            for index, seed in enumerate(RNG_SEEDS):
                source = _synthetic_cm(classes, seed, regis, raw=False)
                raw = _synthetic_cm(classes, seed, regis, raw=True)
                matrices[index, 0] = source
                matrices[index, 1] = source
                matrices[index, 2] = raw
            metrics = metric_results(matrices)
            metrics.update(dataset=dataset, key=key, num_classes=classes, num_base=NUM_BASE, seeds=list(RNG_SEEDS))

            evaluate_dir = root / "runs" / (key + "_evaluate_s20261106_a1")
            evaluate_dir.mkdir(parents=True, exist_ok=False)
            with (evaluate_dir / "confusion.npz").open("xb") as stream:
                np.savez_compressed(stream, confusion=matrices,
                                    seeds=np.asarray(RNG_SEEDS, dtype=np.int64),
                                    branches=np.asarray(BRANCHES))
            write_json_new(evaluate_dir / "metrics.json", metrics)
            write_json_new(evaluate_dir / "gt_identity.json",
                           {"scenes": ["scene_a", "scene_b"], "query_gt_read": False})
            write_json_new(evaluate_dir / "input_identity.json", {"identity": inputs})
            audited = ("confusion.npz", "metrics.json", "gt_identity.json", "input_identity.json")
            audit = {
                "artifact_sha256": {name: sha256_file(evaluate_dir / name) for name in audited},
                "metric_recomputation_match": True,
                "both_seals_and_all_predictions_verified_before_ground_truth": True,
            }
            write_json_new(evaluate_dir / "audit.json", audit)
            files = {name: sha256_file(evaluate_dir / name) for name in audited + ("audit.json",)}
            seal = {
                "schema_version": 1,
                "status": "complete",
                "stage": "evaluate",
                "key": key,
                "seed": 20261106,
                "inputs": inputs,
                "files": files,
                "extra": {
                    "prediction_seals": [query_shas[20261106], query_shas[20261107]],
                    "inference_seeds": list(RNG_SEEDS),
                    "metric_recomputation_match": True,
                    "query_labels_used_only_for_evaluation": True,
                },
            }
            write_json_new(evaluate_dir / "seal.json", seal)


def run_self_test():
    checks = []

    # Independent hand-check of the HM/IoU formula on a 13-class matrix.
    cm = np.zeros((13, 13), dtype=np.int64)
    cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1] = 3, 1, 1, 1
    cm[12, 12], cm[12, 1] = 1, 1
    value = summarize_confusion(cm)
    need(abs(value["base_iou"] - 7.083333333333333) < 1e-9, "self-test base IoU formula")
    need(abs(value["novel_iou"] - 50.0) < 1e-9, "self-test novel IoU formula")
    need(abs(value["hm"] - 12.40875912408759) < 1e-9, "self-test HM formula")
    need(abs(value["miou"] - 10.384615384615385) < 1e-9, "self-test mIoU formula")
    need(abs(value["accuracy"] - 62.5) < 1e-9, "self-test accuracy formula")
    checks.append("metric_formula")

    with tempfile.TemporaryDirectory(prefix="hop3d_summary_selftest_") as temporary:
        root = Path(temporary) / "synthetic_root"
        _make_synthetic_root(root)
        out = Path(temporary) / "out_complete"
        summary = build_summary(root, out)
        need(summary["status"] == "complete", "self-test complete status")
        for setting in summary["settings"]:
            need(setting["status"] == "complete", "self-test setting complete")
            need(setting["coverage"]["verified"] == 5, "self-test coverage")
            for key in METRIC_KEYS:
                values = [r["delta"][key]["rng_mean"] for r in setting["registrations"]]
                need(abs(setting["metrics"]["delta"][key]["mean"] - sum(values) / 5) < 1e-9,
                     "self-test paired delta")
            need(setting["paper_reference_hm"] == PAPER_REFERENCE_HM[(setting["dataset"], setting["shot"])],
                 "self-test paper reference")
        need(summary["checks"]["source_zero_identical"], "self-test source/zero")
        need(summary["checks"]["cross_stage_inputs_identical"], "self-test cross-stage inputs")
        need((out / "summary.md").stat().st_size < 240000, "self-test markdown size")
        checks.append("complete_aggregation")

        # Remove one query seal: the affected setting must become incomplete and
        # must not fill the main table with a 4-registration mean.
        shutil.rmtree(root / "runs" / "sc200_k1_r5_query_s20261107_a1")
        out_incomplete = Path(temporary) / "out_incomplete"
        partial = build_summary(root, out_incomplete)
        need(partial["status"] == "incomplete", "self-test incomplete status")
        affected = [s for s in partial["settings"] if s["setting"] == "sc200_k1"][0]
        need(affected["status"] == "incomplete", "self-test incomplete setting")
        need(affected["coverage"]["verified"] == 4, "self-test incomplete coverage")
        need(affected["metrics"] is None, "self-test incomplete main metrics")
        need(affected["partial_metrics"]["n_registrations"] == 4, "self-test partial diagnostics")
        text = (out_incomplete / "summary.md").read_text(encoding="utf-8")
        need("incomplete" in text and "verified 4/5" in text, "self-test incomplete markdown")
        checks.append("incomplete_no_main_table")

        try:
            build_summary(root, out_incomplete)
            raise AssertionError("self-test overwrite was not rejected")
        except SummaryError:
            checks.append("no_overwrite")

    return {"self_test": "pass", "checks": checks,
            "note": "synthetic structural check only; no real experiment score was produced"}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Summarize sealed HOP3D transfer runs (CPU, read-only small artifacts).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--root", help="experiment root containing runs/, or the runs/ directory itself")
    parser.add_argument("--out", help="new output directory (must not exist)")
    parser.add_argument("--attempt", type=int, default=None,
                        help="pin stage attempt number (e.g. 1); default picks newest complete attempt per stage")
    parser.add_argument("--self-test", action="store_true",
                        help="run synthetic structural self-check; does not touch --root/--out")
    args = parser.parse_args(argv)

    if args.self_test:
        result = run_self_test()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if not args.root or not args.out:
        parser.error("--root and --out are required unless --self-test is used")

    summary = build_summary(args.root, args.out, args.attempt)
    print(json.dumps({
        "status": summary["status"],
        "out": summary["out"],
        "summary_json": str(Path(summary["out"]) / "summary.json"),
        "summary_md": str(Path(summary["out"]) / "summary.md"),
        "settings": {s["setting"]: {"status": s["status"], "coverage": s["coverage"]}
                     for s in summary["settings"]},
    }, ensure_ascii=False, indent=2))
    return 0 if summary["status"] != "failed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
