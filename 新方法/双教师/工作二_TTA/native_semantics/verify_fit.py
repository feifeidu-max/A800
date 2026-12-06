#!/usr/bin/env python3
"""Independent N7-B saved-fit audit; no optimizer, model, GPU, or new scene GT.
Real use requires pinned summary/prediction-seal/source-seal/native-seal SHA256.
Only the already authorized frozen support-bank labels are read, after seals.
--self-test uses tiny synthetic values and never certifies a real result.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import sys
import tempfile
import threading
import time

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
import numpy as np

BANK_DIR = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs/bank")
BANK_SHA = "0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a"
BANK_MANIFEST_SHA = "ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42"
FIT_SHA = "d3b3b8bc2d53fe595f4203910477cb7b6cef135e0e3c24d08ee320bcb8141a52"
TEST_SHA = "f404b2506efae7faf3b0c43c70f4742a346c4fa7d44ee16cc4701de7be8f7b84"
BRANCHES = ("source", "source_only", "native_only", "main", "shuffled")
N, K, BASE, FOLDS, SCANS = 7135, 57, 12, 191, 237
REG = .001
BOUNDS = [[.05, 20.], [0., 20.]]
OPTIONS = {"maxiter": 50, "gtol": 1e-6, "ftol": 1e-12}
SOURCE_IDENTITY = {
    "dev_run_sha256": "329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921",
    "seed": 20261106,
    "source_checkpoint_sha256": "9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65",
    "source_config_sha256": "4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2",
    "source_model_state_sha256": "a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b",
    "extractor_sha256": "1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360",
}
NATIVE_IDENTITY = {
    "seed": 20261107,
    "smoke_audit_sha256": "1ba4cd990623c13d286c2970fb27c6121ef4a08334b73e17e7bb6b253b91629a",
    "smoke_summary_sha256": "6f6b3fd09578bd0daf2344460c2e934cc0182b8bdfdd6c9a818953f1eea0341b",
    "smoke_output_seal_sha256": "56716f50d4deedc44aaf922dd244b83c51d56585a0a64ad245e8709570bd05b6",
    "smoke_model_state_sha256": "31d91ba0ff6a644067834c42d9af8093476c8403ac91d6c6faf6dd7cd99e99ed",
    "native_checkpoint_sha256": "3e56b14e634d195c3eb64083dd8b6bd09e97b1660aa7266d63b2c8b4ef9677fc",
    "clip_checkpoint_sha256": "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f",
    "vocabulary_sha256": "12b76d0006198d74ce7ad52e5eec0c021a287173a25144d6b34ba0a8c297e92f",
}
NATIVE_CODE = {
    "cache_native.py": "56fd0e640208f4b44cdf3a6952f77d3c73749e7a0b26effdcadf050d20f7d76e",
    "test_cache_native.py": "ecc31cd67a525061175e24dddcfdb9e492adb898f72dfbbf68aab997c79e72a6",
}
NATIVE_ROOT_FILES = {
    "native_support.npz", "input_identity.json", "runtime.json", "model_state.json", "model_load.json",
    "checkpoint_auxiliary.npz", "text_embeddings.npz", "text_encoder.json", "native_operator_smoke.npz",
    "native_operator_smoke.json", "native_cost.json",
}
ATOL, RTOL = 1e-10, 1e-10


def require(value, message):
    if not bool(value):
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def array_sha(value):
    value = np.ascontiguousarray(value)
    h = hashlib.sha256(json.dumps([value.dtype.str, list(value.shape)]).encode("ascii"))
    h.update(value.tobytes())
    return h.hexdigest()


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def child(root, relative):
    require(isinstance(relative, str) and "\\" not in relative, "invalid sealed path")
    part = PurePosixPath(relative)
    require(not part.is_absolute() and part.parts and all(x not in (".", "..") and ":" not in x for x in part.parts), "sealed path escapes root")
    root = Path(root).resolve()
    result = (root / relative).resolve()
    require(root in result.parents, "resolved sealed path escapes root")
    return result


def npz_fields(path, expected, load=None):
    with np.load(path, allow_pickle=False) as archive:
        require(len(archive.files) == len(set(archive.files)) and set(archive.files) == set(expected), "NPZ exact member schema: " + str(path))
        return {name: archive[name] for name in (expected if load is None else load)}


class Audit:
    def __init__(self, check):
        self.check = check
        self.count = 0
        self.hashes = {}
        self.phase = "identity"
        self.fold = None
        self.maximum_error = {}

    def ok(self, value, message):
        self.check()
        require(value, message)
        self.count += 1

    def file(self, path, expected=None):
        self.check()
        path = Path(path).resolve()
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                self.check()
                h.update(block)
        value = h.hexdigest()
        if expected is not None:
            self.ok(valid_sha(expected) and value == expected, "SHA mismatch: " + str(path))
        if str(path) in self.hashes:
            self.ok(value == self.hashes[str(path)], "file changed while auditing: " + str(path))
        self.hashes[str(path)] = value
        return value

    def files(self, root, files, expected_names):
        self.ok(type(files) is dict and set(files) == set(expected_names), "exact sealed file set mismatch")
        for name, digest in files.items():
            self.file(child(root, name), digest)

    def inventory(self, root, expected_names):
        found = set()
        for path in Path(root).rglob("*"):
            self.ok(not path.is_symlink(), "output symlink forbidden")
            if path.is_file():
                found.add(path.relative_to(root).as_posix())
        self.ok(found == set(expected_names), "saved directory contains missing/extra/temporary files")

    def close(self, actual, expected, message, group="numeric"):
        x, y = np.asarray(actual), np.asarray(expected)
        self.ok(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), message + ": shape/finite")
        error = float(np.max(np.abs(x - y))) if x.size else 0.
        self.maximum_error[group] = max(error, self.maximum_error.get(group, 0.))
        self.ok(np.allclose(x, y, atol=ATOL, rtol=RTOL), message)

    def tree(self, actual, expected, prefix):
        if isinstance(expected, dict):
            self.ok(isinstance(actual, dict) and set(actual) == set(expected), prefix + ": keys")
            for key, value in expected.items():
                self.tree(actual[key], value, prefix + "/" + key)
        elif isinstance(expected, list):
            self.ok(isinstance(actual, list) and len(actual) == len(expected), prefix + ": list length")
            for i, value in enumerate(expected):
                self.tree(actual[i], value, prefix + "/" + str(i))
        elif isinstance(expected, float):
            self.ok(type(actual) in (int, float) and math.isfinite(actual) and math.isclose(actual, expected, rel_tol=RTOL, abs_tol=ATOL), prefix + ": numeric mismatch")
        else:
            self.ok(type(actual) is type(expected) and actual == expected, prefix + ": value mismatch")


def room_ids(scenes):
    require(scenes.ndim == 1 and scenes.dtype.kind == "U", "Unicode scene IDs required")
    for scene in scenes:
        s = str(scene)
        require(len(s) == 12 and s.startswith("scene") and s[5:9].isdigit() and s[9] == "_" and s[10:12].isdigit(), "invalid scan name")
    return np.asarray([str(s)[:9] for s in scenes])


def split_rows(split, scenes, fold):
    rooms = room_ids(scenes)
    held_name = split["held_rooms"][fold]
    train = np.flatnonzero(rooms != held_name)
    held = np.flatnonzero(rooms == held_name)
    stored_train = split["train_indices"][split["train_offsets"][fold]:split["train_offsets"][fold + 1]]
    stored_held = split["held_indices"][split["held_offsets"][fold]:split["held_offsets"][fold + 1]]
    require(np.array_equal(train, stored_train) and np.array_equal(held, stored_held) and len(train) and len(held), "room split is not complete scan/class complement")
    require(set(rooms[train]).isdisjoint(set(rooms[held])), "room leakage")
    return train, held


def train_weights(labels, rooms, classes):
    weights = np.empty(len(labels), dtype=np.float64)
    counts, room_counts, masses, cells = [], [], [], []
    require(np.array_equal(np.unique(labels), np.arange(classes)), "training fold lacks a class")
    for c in range(classes):
        members = labels == c
        these_rooms = np.unique(rooms[members])
        counts.append(int(members.sum())); room_counts.append(int(len(these_rooms)))
        for room in these_rooms:
            take = members & (rooms == room)
            size = int(take.sum())
            weights[take] = 1. / (classes * len(these_rooms) * size)
            cells.append(dict(class_id=c, room=str(room), points=size, mass=float(1. / (classes * len(these_rooms)))))
        masses.append(float(weights[members].sum()))
    report = dict(sum=float(weights.sum()), minimum=float(weights.min()), maximum=float(weights.max()),
                  weights_sha256=array_sha(weights), class_counts=counts, class_room_counts=room_counts,
                  class_mass=masses, class_room_cells=cells)
    return weights, report


def objective_at(a, b, logp, external, labels, weights, source_only):
    """Re-evaluate a SAVED coefficient vector, never search or optimize."""
    z = a * logp if source_only else a * logp + b * external
    shift = z.max(axis=1, keepdims=True)
    exponent = np.exp(z - shift)
    total = exponent.sum(axis=1, keepdims=True)
    probability = exponent / total
    loss = np.sum(weights * (np.log(total[:, 0]) + shift[:, 0] - z[np.arange(len(labels)), labels]))
    loss += REG * ((a - 1.) ** 2 + b * b)
    residual = probability.copy()
    residual[np.arange(len(labels)), labels] -= 1.
    gradient = [float(np.sum(weights[:, None] * residual * logp) + 2 * REG * (a - 1.))]
    if not source_only:
        gradient.append(float(np.sum(weights[:, None] * residual * external) + 2 * REG * b))
    return float(loss), np.asarray(gradient)


def audit_coefficient(audit, fit, logp, external, labels, weights, source_only):
    a, b = fit["a"], fit["b"]
    audit.ok(type(a) is float and type(b) is float and math.isfinite(a) and math.isfinite(b), "coefficient type/finite")
    audit.ok(.05 <= a <= 20. and 0. <= b <= 20. and (not source_only or b == 0.), "coefficient fixed bounds")
    audit.ok(fit["converged"] is True and fit["optimizer_success"] is True and fit["status"] == 0, "optimizer success evidence")
    audit.ok(type(fit["iterations"]) is int and 0 <= fit["iterations"] <= 50 and type(fit["function_evaluations"]) is int and fit["function_evaluations"] >= 1, "optimizer iteration budget")
    audit.ok(isinstance(fit["message"], str) and bool(fit["message"]), "optimizer message absent")
    audit.ok(fit["options"] == OPTIONS and fit["regularizer"] == REG and fit["source_only"] is source_only, "optimizer fixed settings")
    loss, gradient = objective_at(a, b, logp, external, labels, weights, source_only)
    audit.close(fit["objective"], loss, "saved objective", "objective")
    audit.close(fit["gradient"], gradient, "saved analytic gradient", "gradient")
    theta = [a] if source_only else [a, b]
    projected = gradient.copy()
    bounds = BOUNDS[:len(theta)]
    at_bounds = []
    for i, (value, (lo, hi)) in enumerate(zip(theta, bounds)):
        at_bounds.append(bool(value == lo or value == hi))
        if value == lo and projected[i] > 0 or value == hi and projected[i] < 0:
            projected[i] = 0.
    audit.ok(fit["at_bounds"] == at_bounds, "coefficient boundary indicators")
    audit.close(fit["projected_gradient_inf"], float(np.max(np.abs(projected))), "saved projected gradient", "gradient")
    # L-BFGS-B can legally stop on ftol with a gradient above gtol. No new gate.
    return a, b


def metrics_and_changes(labels, pred, rooms, source, classes, base):
    class_accuracy, class_points, class_rooms, cells = [], [], [], []
    for c in range(classes):
        take = labels == c
        names = np.unique(rooms[take]); require(len(names) > 0, "metric class absent")
        values = []
        for room in names:
            mask = take & (rooms == room)
            total = int(mask.sum()); correct = int((pred[mask] == labels[mask]).sum())
            accuracy = 100. * correct / total
            cells.append(dict(class_id=c, room=str(room), total=total, correct=correct, accuracy=accuracy))
            values.append(accuracy)
        class_accuracy.append(float(np.mean(values)))
        class_points.append(int(take.sum())); class_rooms.append(len(names))
    ba, na = float(np.mean(class_accuracy[:base])), float(np.mean(class_accuracy[base:]))
    ha = 0. if ba + na == 0. else 2. * ba * na / (ba + na)
    old, new = source == labels, pred == labels
    corrected, damaged = ~old & new, old & ~new
    wrong = ~old & ~new & (source != pred)
    codes = np.zeros(len(labels), dtype=np.int8)
    codes[corrected] = 1; codes[damaged] = -1; codes[wrong] = 2
    per_room = {}
    for room in np.unique(rooms):
        keep = rooms == room
        good, bad, other = int((corrected & keep).sum()), int((damaged & keep).sum()), int((wrong & keep).sum())
        per_room[str(room)] = dict(corrected=good, damaged=bad, net_corrected=good - bad, wrong_to_wrong=other)
    changes = dict(corrected=int(corrected.sum()), damaged=int(damaged.sum()),
                   net_corrected=int(corrected.sum()) - int(damaged.sum()), wrong_to_wrong=int(wrong.sum()),
                   class_corrected=[int((corrected & (labels == c)).sum()) for c in range(classes)],
                   class_damaged=[int((damaged & (labels == c)).sum()) for c in range(classes)],
                   class_wrong_to_wrong=[int((wrong & (labels == c)).sum()) for c in range(classes)], per_room=per_room)
    report = dict(B_A=ba, N_A=na, H_A=ha, micro_accuracy=100. * float(new.mean()), class_accuracy=class_accuracy,
                  class_points=class_points, class_room_counts=class_rooms, class_room_accuracy=cells, changes=changes)
    cm, transitions = np.zeros((classes, classes), dtype=np.int64), np.zeros((classes, classes), dtype=np.int64)
    np.add.at(cm, (labels, pred), 1)
    np.add.at(transitions, (source, pred), 1)
    return report, cm, codes, transitions


def recompute_gates(results):
    baseline, main, shuffled = results["source_only"], results["main"], results["shuffled"]
    deltas = dict(novel_gain_pp=main["N_A"] - baseline["N_A"], harmonic_gain_pp=main["H_A"] - baseline["H_A"],
                  base_gain_pp=main["B_A"] - baseline["B_A"], shuffle_harmonic_gain_pp=main["H_A"] - shuffled["H_A"])
    gates = dict(novel_at_least_05=deltas["novel_gain_pp"] >= .5,
                 harmonic_at_least_05=deltas["harmonic_gain_pp"] >= .5,
                 base_at_least_minus03=deltas["base_gain_pp"] >= -.3,
                 shuffle_harmonic_at_least_03=deltas["shuffle_harmonic_gain_pp"] >= .3,
                 actual_net_positive=main["changes"]["net_corrected"] > 0)
    return deltas, gates, "pending_independent_audit" if all(gates.values()) else "stop"


def verify_cache(a, directory, seal_sha, kind, scenes, bank):
    root = Path(directory).resolve()
    a.file(root / "cache_seal.json", seal_sha)
    seal, manifest = read_json(root / "cache_seal.json"), read_json(root / "manifest.json")
    a.file(root / "manifest.json")
    rowname = "source_rows.npz" if kind == "source" else "native_rows.npz"
    aggregate = kind + "_support.npz"
    names = {aggregate, "runtime.json", "input_identity.json", "model_state.json"} if kind == "source" else set(NATIVE_ROOT_FILES)
    names |= {"scenes/" + s + "/" + f for s in scenes for f in (rowname, "commit.json")}
    a.ok(len(names) == (478 if kind == "source" else 485), "cache file-count contract")
    a.ok(seal["schema_version"] == 1 and seal["cache_kind"] == kind and seal["status"] == "sealed" and seal["complete_" + kind + "_support"] is True, "complete cache seal required")
    a.ok(all(seal[k] is False for k in ("labels_read", "calibration_executed", "method_success", "formal_eligible")), "cache label/eligibility boundary")
    a.ok(manifest["status"] == "completed" and manifest["completed"] is True and manifest["calibration_allowed"] is True and manifest["cache_seal_sha256"] == seal_sha and manifest["artifact_sha256"] == seal["files"], "cache final manifest binding")
    a.files(root, seal["files"], names)
    a.inventory(root, names | {"cache_seal.json", "manifest.json", "run.json", "progress.json"})
    for name in ("run.json", "progress.json"):
        a.file(root / name)
        state = read_json(root / name)
        a.ok(state["status"] == "completed" and state["completed"] is True and state["calibration_allowed"] is True, "cache terminal incomplete")
    identity = seal["input_identity"]
    fixed = dict(control_memory_sha256=BANK_SHA, bank_manifest_sha256=BANK_MANIFEST_SHA)
    fixed.update(SOURCE_IDENTITY if kind == "source" else NATIVE_IDENTITY)
    for key, value in fixed.items():
        a.ok(identity.get(key) == value, "cache fixed identity: " + key)
    if kind == "native":
        a.ok(identity["code_sha256"] == NATIVE_CODE, "native producer identity")
    provenance, state = read_json(root / "input_identity.json"), read_json(root / "model_state.json")
    a.ok(provenance["all_inputs_unchanged"] is True and provenance["scene_point_row_identity"] is True and provenance["labels_read"] is False, "cache input provenance")
    core_identity = manifest["identity"]
    internal_hash = canonical_sha(core_identity)
    a.ok(internal_hash == manifest["identity_sha256"] == identity["identity_sha256"], "cache internal identity")
    model_sha = SOURCE_IDENTITY["source_model_state_sha256"] if kind == "source" else NATIVE_IDENTITY["smoke_model_state_sha256"]
    a.ok(state["before"] == state["after"] == model_sha and state["parameters_and_buffers_unchanged"] is True, "cache model-state evidence")
    if kind == "native":
        a.ok(provenance["input_identity"] == core_identity and provenance["identity_sha256"] == internal_hash, "native provenance identity")
        a.ok(identity == dict(core_identity, identity_sha256=internal_hash, shuffle_scenes=provenance["shuffle_scenes"]), "native shuffle seal identity")
        a.ok(provenance["source_p0_read"] is False and provenance["coord_bitwise_equal"] is True, "native no-p0/input identity")
    fields = {"row_index", "scene", "point_id", "coord", "prob", "feat"} if kind == "source" else {"row_index", "scene", "point_id", "coord", "scores", "shuffled_scores", "donor_id"}
    cache = npz_fields(root / aggregate, fields, fields - {"feat"})
    a.ok(np.array_equal(cache["row_index"], np.arange(N)) and cache["row_index"].dtype == np.int64, "cache original bank row order")
    for key in ("scene", "point_id", "coord"):
        a.ok(cache[key].dtype == bank[key].dtype and cache[key].shape == bank[key].shape and cache[key].tobytes() == bank[key].tobytes(), "cache bank byte identity: " + key)
    for scene in scenes:
        a.check()
        rows = np.flatnonzero(bank["scene"] == scene)
        commit = read_json(root / ("scenes/" + scene + "/commit.json"))
        a.ok(commit["status"] == "committed" and commit["scene"] == scene and commit["split"] == "train" and commit["identity_sha256"] == internal_hash, "cache scene identity")
        a.ok(commit["labels_read"] is False and commit["coord_bitwise_equal"] is True and commit["same_forward"] is True and commit["model_state_sha256"] == model_sha, "cache scene input/model scope")
        a.ok(commit["bank_rows"] == rows.tolist() and commit["selected_points"] == len(rows) and commit[rowname.replace(".npz", "_sha256")] == seal["files"]["scenes/" + scene + "/" + rowname], "cache scene row/hash binding")
        part = npz_fields(root / ("scenes/" + scene + "/" + rowname), fields, fields - {"feat"})
        a.ok(np.array_equal(part["row_index"], rows), "scene aggregate row mapping")
        for key in fields - {"row_index", "feat"}:
            a.ok(part[key].dtype == cache[key].dtype and np.array_equal(part[key], cache[key][rows]), "scene/aggregate values: " + key)
        if kind == "native":
            shuffle = identity["shuffle_scenes"][scene]
            expected_seed = int.from_bytes(hashlib.sha256(("20261107|N7|fullscene_derangement|train|" + scene).encode()).digest()[:8], "big")
            a.ok(commit["source_p0_read"] is False and commit["model_unchanged"] is True and commit["forward_count"] == 1 and commit["whole_vectors_moved"] is True and commit["score_equality_rejected"] is False, "native scene fixed scope")
            a.ok(commit["shuffle"] == shuffle and shuffle["seed"] == expected_seed and shuffle["algorithm"] == "Sattolo" and shuffle["bit_generator"] == "PCG64" and valid_sha(shuffle["mapping_sha256"]), "native saved donor contract")
            donor = cache["donor_id"][rows]
            a.ok(donor.dtype == np.int64 and np.all(donor >= 0) and np.all(donor < shuffle["raw_points"]) and np.all(donor != bank["point_id"][rows]) and len(np.unique(donor)) == len(rows), "native donor range/injectivity")
    return cache, seal


def audit_saved(args, a):
    out, bank_dir = Path(args.fit_out).resolve(), Path(args.bank_dir).resolve()
    source_dir, native_dir = Path(args.source_cache_dir).resolve(), Path(args.native_cache_dir).resolve()
    a.file(out / "summary.json", args.summary_sha256)
    a.file(out / "prediction_seal.json", args.prediction_seal_sha256)
    summary, seal = read_json(out / "summary.json"), read_json(out / "prediction_seal.json")
    a.ok(summary["status"] == "completed" and summary["completed"] is True and summary["all_191_folds_converged"] is True, "fit must be fully completed, not a partial fit")
    a.ok(all(summary[k] is False for k in ("method_success", "formal_eligible", "unlock_locked_validation", "independent_audit_passed")), "fit eligibility/audit state")
    a.ok(summary["decision"] in ("stop", "pending_independent_audit"), "unknown completed fit decision")
    a.ok(seal["schema_version"] == 1 and seal["branch_names"] == list(BRANCHES) and (seal["n_rows"], seal["n_classes"], seal["n_folds"]) == (N, K, FOLDS), "fit prediction seal axes")
    a.ok(seal["fit_used_authorized_training_labels"] is True and seal["held_labels_passed_to_fold_fit"] is False and seal["evaluation_labels_read"] is False, "saved label boundary declarations")
    names = {"input_identity.json", "split_indices.npz", "split_seal.json", "oof_predictions.npz"}
    names |= {"folds/fold_%03d.json" % i for i in range(FOLDS)}
    a.ok(len(names) == 195, "fixed pre-evaluation artifact count")
    a.files(out, seal["files"], names)
    a.inventory(out, names | {"prediction_seal.json", "evaluation.npz", "summary.json", "run.json", "progress.json"})
    a.file(out / "evaluation.npz", summary["evaluation_sha256"])
    a.ok(summary["prediction_seal_sha256"] == args.prediction_seal_sha256, "summary/prediction seal identity")
    for name in ("run.json", "progress.json"):
        a.file(out / name)
        state = read_json(out / name)
        a.ok(state["status"] == "completed" and state["completed"] is True and state["decision"] == summary["decision"], "terminal completion/decision mismatch")
        a.ok(state["performance_gates_passed"] is summary["performance_gates_passed"] and state["formal_eligible"] is False and state["method_success"] is False, "terminal gate flags")
        a.ok(0 <= state["elapsed_seconds"] < state["budget_seconds"] <= 1200., "fit terminal exceeded fixed deadline")
    identity = read_json(out / "input_identity.json")
    a.ok(identity["source_sha256"] == FIT_SHA and identity["test_sha256"] == TEST_SHA, "fixed fit implementation identity")
    a.ok((identity["rows"], identity["scans"], identity["rooms"], identity["classes"], identity["num_base"]) == (N, SCANS, FOLDS, K, BASE), "fit identity dimensions")
    parameters = dict(bounds=BOUNDS, optimizer=OPTIONS, regularizer=REG, cpu_threads=4)
    a.ok(identity["parameters"] == summary["parameters"] == parameters, "fixed fit numeric settings")
    a.file(bank_dir / "control_memory.npz", BANK_SHA)
    a.file(bank_dir / "manifest.json", BANK_MANIFEST_SHA)
    bank_manifest = read_json(bank_dir / "manifest.json")
    a.ok(bank_manifest["status"] == "completed" and bank_manifest["control_memory_sha256"] == BANK_SHA and bank_manifest["num_classes"] == K and bank_manifest["num_base"] == BASE, "frozen legal bank")
    bank_fields = {"scene", "point_id", "coord", "feat", "label", "patch"}
    bank = npz_fields(bank_dir / "control_memory.npz", bank_fields, ("scene", "point_id", "coord"))
    a.ok(bank["scene"].shape == bank["point_id"].shape == (N,) and bank["point_id"].dtype == np.int64 and bank["coord"].shape == (N, 3) and bank["coord"].dtype == np.float32 and np.isfinite(bank["coord"]).all(), "bank identity schema")
    a.ok(len(set(zip(bank["scene"].tolist(), bank["point_id"].tolist()))) == N, "unique legal bank points")
    scenes = sorted(np.unique(bank["scene"]).tolist()); rooms = room_ids(bank["scene"])
    a.ok(len(scenes) == SCANS and len(np.unique(rooms)) == FOLDS and set(scenes) == set(bank_manifest["memory_scenes"]), "237 scans/191 physical rooms")
    a.phase = "cache_seals"
    source, source_seal = verify_cache(a, source_dir, args.source_seal_sha256, "source", scenes, bank)
    native, native_seal = verify_cache(a, native_dir, args.native_seal_sha256, "native", scenes, bank)
    input_hashes = dict(bank=BANK_SHA, bank_manifest=BANK_MANIFEST_SHA,
                       source_seal=args.source_seal_sha256, native_seal=args.native_seal_sha256,
                       source_cache=a.file(source_dir / "source_support.npz"), native_cache=a.file(native_dir / "native_support.npz"))
    a.ok(seal["input_hashes"] == identity["input_hashes"] == summary["input_hashes"] == input_hashes, "fit/cache complete hash linkage")
    a.ok(identity["source_cache_identity"] == source_seal["input_identity"] and identity["native_cache_identity"] == native_seal["input_identity"], "fit cache identity snapshots")
    split_fields = {"room", "held_rooms", "fold_index", "train_indices", "train_offsets", "held_indices", "held_offsets", "row_index", "scene", "point_id", "coord"}
    split = npz_fields(out / "split_indices.npz", split_fields)
    split_seal = read_json(out / "split_seal.json")
    a.ok(split_seal["labels_read"] is False and split_seal["files"] == {"split_indices.npz": seal["files"]["split_indices.npz"]}, "split seal before labels")
    a.ok(np.array_equal(split["row_index"], np.arange(N)) and np.array_equal(split["room"], rooms) and np.array_equal(split["held_rooms"], np.unique(rooms)), "complete fixed fold inventory")
    for key in ("scene", "point_id", "coord"):
        a.ok(split[key].dtype == bank[key].dtype and split[key].tobytes() == bank[key].tobytes(), "split/raw bank alignment")
    a.ok(split["fold_index"].dtype == np.int64 and np.array_equal(split["held_rooms"][split["fold_index"]], rooms), "fold row assignment")
    for key, array_key, length in (("train_offsets", "train_indices", N * (FOLDS - 1)), ("held_offsets", "held_indices", N)):
        offsets = split[key]
        a.ok(offsets.dtype == np.int64 and offsets.shape == (FOLDS + 1,) and offsets[0] == 0 and offsets[-1] == length and np.all(np.diff(offsets) > 0), "fold offset schema")
        a.ok(split[array_key].dtype == np.int64 and split[array_key].shape == (length,), "fold index array schema")
    split_pairs = [split_rows(split, bank["scene"], i) for i in range(FOLDS)]
    a.ok(sum(len(te) for _, te in split_pairs) == N, "each bank point held once")
    # First authorized label materialization. All result and cache seals already checked.
    labels = npz_fields(bank_dir / "control_memory.npz", bank_fields, ("label",))["label"]
    a.ok(labels.shape == (N,) and labels.dtype.kind in "iu" and np.array_equal(np.unique(labels), np.arange(K)), "authorized bank labels only")
    oof_fields = {"scores", "predictions", "row_index", "branch_names", "scene", "point_id", "room"}
    saved = npz_fields(out / "oof_predictions.npz", oof_fields)
    a.ok(saved["scores"].shape == (5, N, K) and saved["scores"].dtype == np.float64 and np.isfinite(saved["scores"]).all(), "saved OOF score schema")
    a.ok(saved["predictions"].shape == (5, N) and saved["predictions"].dtype == np.int64 and np.array_equal(saved["predictions"], saved["scores"].argmax(2)), "saved argmax incl smallest-class tie")
    a.ok(saved["branch_names"].tolist() == list(BRANCHES) and np.array_equal(saved["row_index"], np.arange(N)) and np.array_equal(saved["room"], rooms), "OOF branch/row order")
    for key in ("scene", "point_id"):
        a.ok(np.array_equal(saved[key], bank[key]), "OOF bank identity")
    probability = source["prob"].astype(np.float64)
    a.ok(source["prob"].dtype == np.float32 and probability.shape == (N, K) and np.isfinite(probability).all() and np.all((probability >= 0) & (probability <= 1)) and np.allclose(probability.sum(1), 1., atol=1e-5, rtol=0.), "true cached source probability simplex")
    logp = np.log(np.maximum(probability, 1e-12))
    a.ok(np.array_equal(logp.argmax(1), probability.argmax(1)), "clipped source argmax preserved")
    for name in ("scores", "shuffled_scores"):
        a.ok(native[name].dtype == np.float32 and native[name].shape == (N, K) and np.isfinite(native[name]).all(), "native score input schema")
    raw = native["scores"].astype(np.float64)
    permuted = native["shuffled_scores"].astype(np.float64)
    centered = {"main": raw - raw.mean(1, keepdims=True), "shuffled": permuted - permuted.mean(1, keepdims=True)}
    replay = np.empty((5, N, K), dtype=np.float64)
    replay[0], replay[2] = logp, raw
    coefficient_rows = []
    a.phase = "replay_saved_coefficients_no_optimization"
    for fold, (train, held) in enumerate(split_pairs):
        a.fold = fold
        record = read_json(out / ("folds/fold_%03d.json" % fold))
        a.ok(record["fold"] == fold and record["held_room"] == str(split["held_rooms"][fold]) and record["train_rows"] == len(train) and record["held_rows"] == len(held), "fold room/count record")
        a.ok(record["train_indices_sha256"] == array_sha(train) and record["held_indices_sha256"] == array_sha(held), "fold exact training/held rows")
        a.ok(record["converged"] is True and "failure" not in record and set(record["fits"]) == {"source_only", "main", "shuffled"}, "all three fold fits completed")
        weights, weight_report = train_weights(labels[train], rooms[train], K)
        a.tree(record["weights"], weight_report, "train_weights_fold_%03d" % fold)
        for branch, index in (("source_only", 1), ("main", 3), ("shuffled", 4)):
            fit = record["fits"][branch]
            if branch == "source_only":
                sigma, external = None, None
                a.ok(fit["sigma"] is None, "source-only must not use external scale")
            else:
                tr_center = centered[branch][train]
                sigma = float(np.sqrt(np.sum(weights * np.mean(tr_center ** 2, axis=1))))
                a.ok(math.isfinite(sigma) and sigma > 1e-12, "training-only external RMS")
                a.close(fit["sigma"], sigma, "saved training-only sigma", "sigma")
                external = tr_center / sigma
            ca, cb = audit_coefficient(a, fit, logp[train], external, labels[train], weights, branch == "source_only")
            result = ca * logp[held]
            if branch != "source_only":
                # Use independently recomputed sigma, with the frozen expression order.
                result += cb * centered[branch][held] / sigma
            a.close(saved["scores"][index, held], result, "held aL+bE replay", "OOF_scores")
            a.ok(np.array_equal(result.argmax(1), saved["predictions"][index, held]), "held replay argmax differs")
            replay[index, held] = result
            coefficient_rows.append(dict(fold=fold, branch=branch, a=ca, b=cb, sigma=sigma,
                                         iterations=fit["iterations"], projected_gradient_inf=fit["projected_gradient_inf"]))
    a.close(saved["scores"], replay, "all five saved OOF score arrays", "OOF_scores")
    a.ok(np.array_equal(saved["predictions"], replay.argmax(2)), "all five replay predictions")
    a.ok(np.array_equal(saved["predictions"][0], saved["predictions"][1]) and np.array_equal(saved["predictions"][0], probability.argmax(1)), "source-only original argmax invariant")
    a.phase = "independent_saved_prediction_scoring"
    results, cms, codes, transitions = {}, [], [], []
    for i, branch in enumerate(BRANCHES):
        report, cm, code, transition = metrics_and_changes(labels, saved["predictions"][i], rooms, saved["predictions"][0], K, BASE)
        report["diagnostic_only"] = branch == "native_only"
        a.tree(summary["results"][branch], report, "metrics/" + branch)
        results[branch] = report; cms.append(cm); codes.append(code); transitions.append(transition)
    a.ok(set(summary["results"]) == set(BRANCHES), "no evaluation-driven branch substitution")
    evaluation = npz_fields(out / "evaluation.npz", {"cm", "pairchanges", "source_to_prediction"})
    for key, expected in (("cm", np.asarray(cms)), ("pairchanges", np.asarray(codes)), ("source_to_prediction", np.asarray(transitions))):
        a.ok(evaluation[key].dtype == expected.dtype and np.array_equal(evaluation[key], expected), "independent evaluation tensor: " + key)
    deltas, gates, decision = recompute_gates(results)
    a.tree(summary["comparison"], deltas, "fixed gate deltas")
    a.ok(summary["performance_gates"] == gates and summary["performance_gates_passed"] is all(gates.values()) and summary["decision"] == decision, "five fixed numerical gates and decision")
    a.ok(summary["oracle_reported"] is False and summary["native_only_is_candidate"] is False, "no oracle/adaptive native-only choice")
    a.ok(summary["label_access"] == dict(training_labels_used=True, split_sealed_before_training_label_load=True, each_fit_receives_train_labels_only=True, evaluator_labels_loaded_after_prediction_seal=True), "label boundary declaration")
    a.phase = "final_hash_closure"
    for path, expected in list(a.hashes.items()):
        a.file(path, expected)
    compact = {branch: {key: results[branch][key] for key in ("B_A", "N_A", "H_A", "micro_accuracy")} for branch in BRANCHES}
    return dict(passed=True, real_result_audited=True, status="passed", fit_out=str(out),
        summary_sha256=args.summary_sha256, prediction_seal_sha256=args.prediction_seal_sha256,
        source_seal_sha256=args.source_seal_sha256, native_seal_sha256=args.native_seal_sha256,
        checks_passed=a.count, verified_unique_files=len(a.hashes), verified_hash_map_sha256=canonical_sha(a.hashes),
        independently_recomputed_metrics=compact, independently_recomputed_comparison=deltas,
        independently_recomputed_gates=gates, saved_decision=decision, performance_gates_passed=all(gates.values()),
        main_net_corrected=results["main"]["changes"]["net_corrected"], coefficient_rows_checked=len(coefficient_rows),
        fold_count=FOLDS, rows=N, scans=SCANS, classes=K, source_cache_sealed_files=478, native_cache_sealed_files=485,
        preevaluation_fit_files=195, expected_fit_files_total=200, maximum_numeric_errors=a.maximum_error,
        numeric_tolerance=dict(atol=ATOL, rtol=RTOL), model_executed=False, gpu_used=False, reoptimized=False,
        new_scene_GT_read=False, legal_support_bank_labels_read=True, methods_selected_by_evaluation=False,
        method_success=False, formal_eligible=False, unlock_locked_validation=False,
        scope="Independent reproduction of saved evidence and fixed support-accuracy gates; no historical access tracing.",
        limitations=["This verifies saved rows, train-side statistics, coefficients and predictions; it cannot prove historical code never accessed held labels.",
                     "Optimizer success/status and the saved objective/gradient are checked; no optimizer rerun or historical ftol trajectory proof.",
                     "Frozen cache bytes and donor metadata are checked; no model forward or full-scene Sattolo replay in this fit audit.",
                     "B_A/N_A/H_A are class-room-balanced sparse support accuracies, not full-scene IoU or formal HM.",
                     "Audit passing also applies to a correctly recorded stop result; it does not establish method effectiveness."])


def self_test():
    checks = []
    # Room-balanced scoring must not silently become point-weighted accuracy.
    labels = np.array([0] * 101 + [1, 1], dtype=np.int64)
    rooms = np.array(["a"] * 100 + ["b", "a", "a"])
    pred = np.array([0] * 100 + [1, 1, 0], dtype=np.int64)
    report, cm, codes, _ = metrics_and_changes(labels, pred, rooms, pred, 2, 1)
    require(report["B_A"] == report["N_A"] == report["H_A"] == 50., "synthetic balanced metrics")
    require(np.array_equal(cm, [[100, 1], [1, 1]]) and not codes.any(), "synthetic CM/change codes")
    checks.append("class_room_not_point_mean")
    scenes = np.array(["scene0000_00", "scene0000_01", "scene0001_00", "scene0002_00"])
    split = dict(held_rooms=np.array(["scene0000", "scene0001", "scene0002"]),
                 train_indices=np.array([2, 3, 0, 1, 3, 0, 1, 2]), train_offsets=np.array([0, 2, 5, 8]),
                 held_indices=np.array([0, 1, 2, 3]), held_offsets=np.array([0, 2, 3, 4]))
    tr, te = split_rows(split, scenes, 0)
    require(np.array_equal(tr, [2, 3]) and np.array_equal(te, [0, 1]), "synthetic all-scans room exclusion")
    broken = dict(split, train_indices=split["train_indices"].copy()); broken["train_indices"][0] = 1
    try:
        split_rows(broken, scenes, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("room contamination accepted")
    checks.append("whole_room_exclusion_and_corruption")
    y = np.array([0, 0, 0, 1, 1, 1]); r = np.array(["a", "a", "b", "a", "c", "c"])
    weights, _ = train_weights(y, r, 2)
    require(np.allclose(weights, [.125, .125, .25, .25, .125, .125]), "synthetic train weights")
    logp = np.log(np.array([[.7, .3], [.4, .6], [.8, .2], [.1, .9], [.3, .7], [.5, .5]]))
    external = np.array([[1., -1.], [-2., 2.], [3., -3.], [-1., 1.], [0., 0.], [2., -2.]])
    _, gradient = objective_at(.8, .3, logp, external, y, weights, False)
    numerical = []
    for da, db in ((1e-6, 0.), (0., 1e-6)):
        hi = objective_at(.8 + da, .3 + db, logp, external, y, weights, False)[0]
        lo = objective_at(.8 - da, .3 - db, logp, external, y, weights, False)[0]
        numerical.append((hi - lo) / 2e-6)
    require(np.allclose(gradient, numerical, atol=1e-8, rtol=1e-7), "synthetic coefficient gradient")
    checks.append("train_weight_and_saved_objective_gradient")
    with tempfile.TemporaryDirectory(prefix="n7_verify_fit_synthetic_") as tmp:
        path = Path(tmp) / "artifact"
        path.write_bytes(b"original")
        audit = Audit(lambda: None); digest = audit.file(path)
        path.write_bytes(b"tampered")
        try:
            audit.file(path, digest)
        except ValueError:
            pass
        else:
            raise AssertionError("tampered file accepted")
    checks.append("sealed_byte_tamper_rejected")
    results = {k: dict(B_A=50., N_A=50., H_A=50., changes=dict(net_corrected=0)) for k in BRANCHES}
    _, gates, decision = recompute_gates(results)
    require(decision == "stop" and not all(gates.values()), "numeric failure must remain stop")
    checks.append("stop_result_is_not_audit_failure")
    return dict(passed=False, real_result_audited=False, synthetic_tests_passed=True, cases=checks,
                gpu_used=False, model_executed=False, reoptimized=False, real_cache_or_labels_read=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    for name in ("fit-out", "summary-sha256", "prediction-seal-sha256", "source-cache-dir", "source-seal-sha256",
                 "native-cache-dir", "native-seal-sha256", "output-json"):
        parser.add_argument("--" + name)
    parser.add_argument("--bank-dir", default=str(BANK_DIR))
    parser.add_argument("--wall-seconds", type=float, default=120.)
    args = parser.parse_args(argv)
    names = ("fit_out", "summary_sha256", "prediction_seal_sha256", "source_cache_dir", "source_seal_sha256", "native_cache_dir", "native_seal_sha256", "output_json")
    if args.self_test:
        require(not any(getattr(args, name) for name in names), "self-test cannot accept real output/cache inputs")
        print(json.dumps(self_test(), ensure_ascii=False, allow_nan=False))
        return 0
    require(all(getattr(args, name) for name in names), "real audit requires all fixed inputs and output path")
    require(all(valid_sha(getattr(args, name)) for name in ("summary_sha256", "prediction_seal_sha256", "source_seal_sha256", "native_seal_sha256")), "four explicit SHA256 values required")
    require(math.isfinite(args.wall_seconds) and 0 < args.wall_seconds <= 120., "internal audit wall budget must be in (0,120]")
    output = Path(args.output_json).resolve()
    for raw in (args.fit_out, args.source_cache_dir, args.native_cache_dir, args.bank_dir):
        root = Path(raw).resolve()
        require(output != root and root not in output.parents, "audit JSON must not modify any result/cache/bank directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(passed=False, real_result_audited=False, status="running", device="cpu", cpu_threads=4,
                  gpu_used=False, model_executed=False, reoptimized=False, internal_wall_seconds=args.wall_seconds,
                  external_wall_seconds=150., fit_out=str(Path(args.fit_out).resolve()))
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream)
    lock, success_verified = threading.RLock(), threading.Event()
    started = time.monotonic()
    def check():
        if time.monotonic() - started >= args.wall_seconds:
            raise TimeoutError("independent saved-fit audit exceeded fixed CPU wall budget")
    audit = Audit(check)
    def save():
        report.update(elapsed_seconds=time.monotonic() - started, phase=audit.phase, fold=audit.fold)
        temporary = output.with_name(output.name + ".tmp")
        created = False
        try:
            with temporary.open("x", encoding="utf-8") as stream:
                created = True
                json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
            os.replace(temporary, output)
        finally:
            if created and temporary.exists():
                temporary.unlink()
    def expire():
        with lock:
            if success_verified.is_set():
                return
            try:
                check()
            except TimeoutError as error:
                try:
                    report.update(passed=False, status="timeout", error=str(error))
                    save()
                finally:
                    os._exit(124)
    timer = threading.Timer(args.wall_seconds, expire); timer.daemon = True; timer.start()
    try:
        verifier_sha = audit.file(__file__)
        result = audit_saved(args, audit)
        audit.file(__file__, verifier_sha)
        with lock:
            check(); report.update(result, verifier_sha256=verifier_sha)
            save(); check(); success_verified.set()
        print(json.dumps(dict(passed=True, status=report["status"], checks=report["checks_passed"],
                              decision=report["saved_decision"], elapsed_seconds=report["elapsed_seconds"], output_json=str(output))))
        return 0
    except Exception as error:
        with lock:
            report.update(passed=False, status="timeout" if isinstance(error, TimeoutError) else "failed",
                          error=type(error).__name__ + ": " + str(error), checks_passed=audit.count)
            save()
        print(json.dumps(dict(passed=False, status=report["status"], error=report["error"], output_json=str(output))))
        return 124 if isinstance(error, TimeoutError) else 1
    finally:
        timer.cancel()


if __name__ == "__main__":
    sys.exit(main())
