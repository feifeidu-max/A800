#!/usr/bin/env python3
"""N7-B fixed CPU calibration. No model imports, GPU, or new scene GT.

The CLI accepts only the frozen 7135-row/237-scan/191-room/57-class bank.
Core numerical functions accept smaller synthetic problems for tests.
Bank labels ARE used for supervision: split indices are sealed first, each
fitter receives training labels only, and the scoring function opens labels
only after every OOF prediction has been sealed. This is not a label-free fit.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import threading
import time

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "4"
sys.dont_write_bytecode = True
import numpy as np
import scipy
from scipy.optimize import minimize

BANK_SHA = "0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a"
MANIFEST_SHA = "ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42"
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
    "native_checkpoint_sha256": "3e56b14e634d195c3eb64083dd8b6bd09e97b1660aa7266d63b2c8b4ef9677fc",
    "clip_checkpoint_sha256": "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f",
    "vocabulary_sha256": "12b76d0006198d74ce7ad52e5eec0c021a287173a25144d6b34ba0a8c297e92f",
}
NATIVE_PRODUCER_SHA = {
    "cache_native.py": "56fd0e640208f4b44cdf3a6952f77d3c73749e7a0b26effdcadf050d20f7d76e",
    "test_cache_native.py": "ecc31cd67a525061175e24dddcfdb9e492adb898f72dfbbf68aab997c79e72a6",
}
BRANCHES = ("source", "source_only", "native_only", "main", "shuffled")
REG = 1e-3
BOUNDS = ((0.05, 20.0), (0.0, 20.0))
OPT_OPTIONS = {"maxiter": 50, "gtol": 1e-6, "ftol": 1e-12}
_IO_LOCK = threading.RLock()


class ProtocolError(ValueError):
    pass


class FitFailure(ProtocolError):
    def __init__(self, message, record):
        super().__init__(message)
        self.record = record


def require(condition, message):
    if not condition:
        raise ProtocolError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def array_sha(value):
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256(json.dumps([value.dtype.str, list(value.shape)]).encode("ascii"))
    digest.update(value.tobytes())
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value, replace=False):
    path = Path(path)
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with _IO_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        require(replace or not path.exists(), "refuse overwrite: " + str(path))
        temporary = path.with_name(path.name + ".tmp")
        created = False
        try:
            with temporary.open("xb") as stream:
                created = True
                stream.write(data)
            os.replace(temporary, path)
        finally:
            # A failed replace/write must not leave our own temporary file
            # blocking the unified failure publisher's retry for this status.
            if created and temporary.exists():
                temporary.unlink()
    return sha256(path)


def save_npz(path, **arrays):
    path = Path(path)
    with _IO_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            np.savez(stream, **arrays)
    return sha256(path)


def load_npz(path, fields):
    with np.load(path, allow_pickle=False) as archive:
        require(len(archive.files) == len(set(archive.files)), "duplicate NPZ members")
        require(set(fields).issubset(archive.files), "missing NPZ fields: " + str(set(fields) - set(archive.files)))
        return {name: archive[name] for name in fields}


def safe_child(root, relative):
    require(isinstance(relative, str) and "\\" not in relative, "invalid sealed relative path")
    part = PurePosixPath(relative)
    require(not part.is_absolute() and part.parts and all(p not in ("..", ".") and ":" not in p for p in part.parts),
            "sealed path escapes root")
    child = (Path(root) / relative).resolve()
    require(Path(root).resolve() in child.parents, "sealed path escapes root")
    return child


def verify_files(root, files, check=lambda: None):
    require(isinstance(files, dict) and bool(files), "empty artifact file map")
    for relative, digest in files.items():
        check()
        require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest), "invalid artifact SHA")
        require(sha256(safe_child(root, relative)) == digest, "artifact hash mismatch: " + relative)


class Deadline:
    def __init__(self, seconds):
        require(np.isfinite(seconds) and 0 < seconds <= 1200, "CPU budget must be in (0,1200]")
        self.started = time.monotonic()
        self.seconds = float(seconds)

    def check(self):
        if time.monotonic() - self.started >= self.seconds:
            raise TimeoutError("fixed CPU budget exceeded")

    def elapsed(self):
        return time.monotonic() - self.started


class TerminalState:
    """One lock orders completion, deadline checks, and failure publication.

    Files with completed=True are provisional until all three terminal writes
    and the final deadline check finish. Any failure before that check rewrites
    summary/run/progress as incomplete. After success_verified, a delayed timer
    cannot revoke success or terminate the process.
    """
    def __init__(self, output, budget):
        self.output = Path(output)
        self.budget = budget
        self.success_verified = threading.Event()
        self._failure = None
        self._summary = None

    def _existing(self, name):
        try:
            value = read_json(self.output / name)
            return value if isinstance(value, dict) else {}
        except (OSError, ValueError):
            return {}

    def start(self):
        with _IO_LOCK:
            self.budget.check()
            state = dict(status="running", completed=False, decision="incomplete", pid=os.getpid(),
                         budget_seconds=self.budget.seconds, elapsed_seconds=self.budget.elapsed(),
                         method_success=False, formal_eligible=False, real_probe=True)
            write_json(self.output / "run.json", state)
            write_json(self.output / "progress.json", dict(state, stage="start_CPU"))
            self.budget.check()

    def fail(self, status, error):
        with _IO_LOCK:
            if self.success_verified.is_set():
                return False
            if self._failure is None:
                self._failure = dict(status=status, error_type=type(error).__name__, error=str(error),
                                     failed_at_elapsed_seconds=self.budget.elapsed())
            state = dict(self._failure, completed=False, decision="incomplete", success_verified=False,
                         performance_gates_passed=False, independent_audit_passed=False,
                         method_success=False, formal_eligible=False, unlock_locked_validation=False,
                         elapsed_seconds=self.budget.elapsed(), budget_seconds=self.budget.seconds)
            # Preserve numerical evidence, but never leave a successful gate or
            # stale completed state at the top level of a failed run.
            summary = dict(self._summary if self._summary is not None else self._existing("summary.json"))
            if "performance_gates" in summary:
                if "diagnostic_performance_gates" not in summary:
                    summary["diagnostic_performance_gates"] = dict(summary["performance_gates"])
                    summary["diagnostic_performance_gates_passed"] = bool(summary.get("performance_gates_passed", False))
                summary["performance_gates"] = {name: False for name in summary["performance_gates"]}
            summary.update(state)
            errors = []
            for name, value in (("summary.json", summary),
                                ("run.json", dict(self._existing("run.json"), **state)),
                                ("progress.json", dict(self._existing("progress.json"), **state))):
                try:
                    write_json(self.output / name, value, replace=True)
                except Exception as write_error:
                    # Attempt all three even when one status file cannot write.
                    errors.append(name + ": " + str(write_error))
            if errors:
                raise OSError("incomplete terminal publication: " + "; ".join(errors))
            return True

    def complete(self, summary):
        with _IO_LOCK:
            require(self._failure is None and not self.success_verified.is_set(), "terminal state already settled")
            self._summary = dict(summary)
            try:
                self.budget.check()
                result = dict(summary, status="completed", completed=True,
                              elapsed_seconds=self.budget.elapsed(), budget_seconds=self.budget.seconds)
                self._summary = result
                state = dict(status="completed", completed=True, decision=result["decision"], pid=os.getpid(),
                             performance_gates_passed=result["performance_gates_passed"],
                             elapsed_seconds=self.budget.elapsed(), budget_seconds=self.budget.seconds,
                             method_success=False, formal_eligible=False, unlock_locked_validation=False)
                write_json(self.output / "summary.json", result)
                write_json(self.output / "run.json", dict(self._existing("run.json"), **state), replace=True)
                write_json(self.output / "progress.json", dict(self._existing("progress.json"), **state,
                           stage="finished_support_oof"), replace=True)
                # No success flag can become visible to the watchdog before
                # ALL terminal writes, their hashes, and this check finish.
                self.budget.check()
                self.success_verified.set()
                return result
            except Exception as error:
                self.fail("timeout" if isinstance(error, TimeoutError) else "failed", error)
                raise

    def watchdog(self, exit_process=None):
        with _IO_LOCK:
            if self.success_verified.is_set():
                return
            try:
                self.budget.check()
            except TimeoutError as error:
                try:
                    self.fail("timeout", error)
                finally:
                    if not self.success_verified.is_set():
                        (os._exit if exit_process is None else exit_process)(124)


def physical_rooms(scenes):
    scenes = np.asarray(scenes)
    require(scenes.ndim == 1 and scenes.dtype.kind == "U", "scene IDs must be a Unicode vector")
    require(all(re.fullmatch(r"scene\d{4}_\d{2}", str(s)) for s in scenes), "invalid scene identity")
    return np.asarray([str(s)[:9] for s in scenes])


def make_splits(scenes, expected_rooms=None):
    rooms = physical_rooms(scenes)
    held_rooms, fold_index = np.unique(rooms, return_inverse=True)
    require(len(held_rooms) >= 2, "need multiple physical rooms")
    if expected_rooms is not None:
        require(len(held_rooms) == expected_rooms, "physical-room inventory mismatch")
    train, held, train_offsets, held_offsets = [], [], [0], [0]
    for fold in range(len(held_rooms)):
        tr = np.flatnonzero(fold_index != fold)
        te = np.flatnonzero(fold_index == fold)
        train.extend(tr.tolist()); held.extend(te.tolist())
        train_offsets.append(len(train)); held_offsets.append(len(held))
    return dict(room=rooms, held_rooms=held_rooms, fold_index=fold_index.astype(np.int64),
                train_indices=np.asarray(train, dtype=np.int64), train_offsets=np.asarray(train_offsets, dtype=np.int64),
                held_indices=np.asarray(held, dtype=np.int64), held_offsets=np.asarray(held_offsets, dtype=np.int64))


def fold_rows(splits, fold):
    tr = splits["train_indices"][splits["train_offsets"][fold]:splits["train_offsets"][fold + 1]]
    te = splits["held_indices"][splits["held_offsets"][fold]:splits["held_offsets"][fold + 1]]
    expected = splits["fold_index"] == fold
    require(np.array_equal(te, np.flatnonzero(expected)) and np.array_equal(tr, np.flatnonzero(~expected)),
            "split rows do not equal complete physical-room complement")
    require(not set(splits["room"][tr]) & set(splits["room"][te]), "physical-room leakage")
    return tr, te


def training_weights(labels, rooms, num_classes):
    y, rooms = np.asarray(labels), np.asarray(rooms)
    require(y.ndim == 1 and y.dtype.kind in "iu" and y.shape == rooms.shape and len(y) > 0, "invalid training label axes")
    require(np.array_equal(np.unique(y), np.arange(num_classes)), "missing training class; do not skip this fold")
    room_names, room_ids = np.unique(rooms, return_inverse=True)
    cells, inverse, counts = np.unique(np.column_stack((y, room_ids)), axis=0, return_inverse=True, return_counts=True)
    class_rooms = np.bincount(cells[:, 0], minlength=num_classes)
    weights = 1.0 / (num_classes * class_rooms[y] * counts[inverse])
    mass = np.bincount(y, weights=weights, minlength=num_classes)
    require(np.allclose(mass, 1.0 / num_classes, atol=2e-14, rtol=0), "class weighting normalization failed")
    summary = dict(sum=float(weights.sum()), minimum=float(weights.min()), maximum=float(weights.max()),
                   weights_sha256=array_sha(weights), class_counts=np.bincount(y, minlength=num_classes).tolist(),
                   class_room_counts=class_rooms.tolist(), class_mass=mass.tolist(),
                   class_room_cells=[dict(class_id=int(c), room=str(room_names[r]), points=int(n),
                                          mass=float(1.0 / (num_classes * class_rooms[c])))
                                     for (c, r), n in zip(cells, counts)])
    return weights, summary


def source_log_probabilities(prob):
    prob = np.asarray(prob, dtype=np.float64)
    require(prob.ndim == 2 and len(prob) and prob.shape[1] >= 2 and np.isfinite(prob).all(), "invalid source probability array")
    require(np.all((prob >= 0) & (prob <= 1)) and np.allclose(prob.sum(1), 1, atol=1e-5, rtol=0),
            "source probabilities not on simplex")
    scores = np.log(np.maximum(prob, 1e-12))
    require(np.array_equal(scores.argmax(1), prob.argmax(1)), "clipped source log altered argmax")
    return scores


def centered_scores(raw):
    raw = np.asarray(raw, dtype=np.float64)
    require(raw.ndim == 2 and len(raw) and np.isfinite(raw).all(), "nonfinite external scores")
    result = raw - raw.mean(1, keepdims=True)
    require(np.isfinite(result).all(), "nonfinite centered scores")
    return result


def training_scale(centered, weights):
    scale = float(np.sqrt(np.dot(weights, np.mean(centered * centered, axis=1))))
    require(np.isfinite(scale) and scale > 1e-12, "external RMS is zero/tiny/nonfinite")
    return scale


def ce_gradient(theta, logp, external, labels, weights):
    """Weighted CE + fixed regularizer; one parameter means source-only b=0."""
    theta = np.asarray(theta, dtype=np.float64)
    a = theta[0]
    b = theta[1] if len(theta) == 2 else 0.0
    logits = a * logp
    if external is not None:
        logits = logits + b * external
    maximum = logits.max(1)
    exp = np.exp(logits - maximum[:, None])
    denominator = exp.sum(1)
    nll = np.log(denominator) + maximum - logits[np.arange(len(labels)), labels]
    loss = float(np.dot(weights, nll) + REG * ((a - 1.0) ** 2 + b ** 2))
    residual = exp / denominator[:, None]
    residual[np.arange(len(labels)), labels] -= 1.0
    residual *= weights[:, None]
    gradient = [float(np.sum(residual * logp) + 2 * REG * (a - 1.0))]
    if len(theta) == 2:
        gradient.append(float(np.sum(residual * external) + 2 * REG * b))
    return loss, np.asarray(gradient, dtype=np.float64)


def projected_gradient(theta, gradient, bounds):
    result = np.asarray(gradient, dtype=np.float64).copy()
    for i, (lower, upper) in enumerate(bounds):
        if (theta[i] <= lower and result[i] > 0) or (theta[i] >= upper and result[i] < 0):
            result[i] = 0.0
    return result


def fit_coefficients(logp, external, labels, weights, check=lambda: None):
    """Receives TRAIN rows only. Never accepts held labels or score statistics."""
    logp, weights = np.asarray(logp, dtype=np.float64), np.asarray(weights, dtype=np.float64)
    labels = np.asarray(labels)
    require(logp.ndim == 2 and labels.shape == weights.shape == (len(logp),) and labels.dtype.kind in "iu",
            "fit axes invalid")
    require(np.isfinite(logp).all() and np.isfinite(weights).all() and np.all(weights > 0)
            and abs(weights.sum() - 1) <= 2e-14 and np.all((labels >= 0) & (labels < logp.shape[1])), "invalid fit values")
    if external is not None:
        external = np.asarray(external, dtype=np.float64)
        require(external.shape == logp.shape and np.isfinite(external).all(), "invalid scaled external fit values")
    source_only = external is None
    bounds = BOUNDS[:1] if source_only else BOUNDS
    initial = np.array([1.0] if source_only else [1.0, 0.0], dtype=np.float64)

    def objective(theta):
        check()
        loss, grad = ce_gradient(theta, logp, external, labels, weights)
        require(np.isfinite(loss) and np.isfinite(grad).all(), "nonfinite objective/gradient")
        return loss, grad

    result = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=bounds, options=dict(OPT_OPTIONS))
    check()
    theta = np.asarray(result.x, dtype=np.float64)
    finite = bool(np.isfinite(theta).all())
    loss, gradient = objective(theta) if finite else (None, None)
    in_bounds = finite and all(lo <= x <= hi for x, (lo, hi) in zip(theta, bounds))
    record = dict(a=float(theta[0]) if finite else None,
                  b=0.0 if source_only else (float(theta[1]) if finite else None),
                  converged=bool(result.success and result.status == 0 and in_bounds and result.nit <= 50),
                  optimizer_success=bool(result.success), status=int(result.status), message=str(result.message),
                  iterations=int(result.nit), function_evaluations=int(result.nfev), objective=loss,
                  gradient=gradient.tolist() if gradient is not None else None,
                  projected_gradient_inf=float(np.max(np.abs(projected_gradient(theta, gradient, bounds)))) if finite else None,
                  at_bounds=[bool(x == lo or x == hi) for x, (lo, hi) in zip(theta, bounds)] if finite else [],
                  options=dict(OPT_OPTIONS), regularizer=REG, source_only=source_only)
    if not record["converged"]:
        raise FitFailure("optimizer did not converge; no retries or partial-fold selection", record)
    return record


def leave_room_out(logp, native, shuffled, labels, scenes, splits=None, num_classes=57,
                   check=lambda: None, on_fold=lambda record: None):
    """All supervision is authorized bank supervision; only train slices reach fits."""
    logp = np.asarray(logp, dtype=np.float64)
    native, shuffled = np.asarray(native, dtype=np.float64), np.asarray(shuffled, dtype=np.float64)
    labels = np.asarray(labels)
    n = len(labels)
    require(logp.shape == native.shape == shuffled.shape == (n, num_classes), "OOF score axes mismatch")
    require(np.isfinite(logp).all(), "nonfinite source scores")
    splits = make_splits(scenes) if splits is None else splits
    require(np.array_equal(splits["room"], physical_rooms(scenes)), "split room/scene mismatch")
    center_main, center_shuffle = centered_scores(native), centered_scores(shuffled)
    oof = np.full((len(BRANCHES), n, num_classes), np.nan, dtype=np.float64)
    oof[0], oof[2] = logp, native
    counts = np.zeros(n, dtype=np.int64)
    records = []
    for fold, room in enumerate(splits["held_rooms"]):
        check()
        tr, te = fold_rows(splits, fold)
        record = dict(fold=int(fold), held_room=str(room), train_rows=len(tr), held_rows=len(te),
                      train_indices_sha256=array_sha(tr), held_indices_sha256=array_sha(te),
                      weights=None, fits={}, converged=False)
        try:
            weights, weight_info = training_weights(labels[tr], splits["room"][tr], num_classes)
            record["weights"] = weight_info
            for branch, centered, out_index in (("source_only", None, 1), ("main", center_main, 3), ("shuffled", center_shuffle, 4)):
                sigma = None if centered is None else training_scale(centered[tr], weights)
                train_external = None if centered is None else centered[tr] / sigma
                try:
                    fitted = fit_coefficients(logp[tr], train_external, labels[tr], weights, check)
                except FitFailure as error:
                    record["fits"][branch] = dict(error.record, sigma=sigma)
                    raise
                record["fits"][branch] = dict(fitted, sigma=sigma)
                scores = fitted["a"] * logp[te]
                if centered is not None:
                    scores = scores + fitted["b"] * centered[te] / sigma
                require(np.isfinite(scores).all(), "nonfinite held scores")
                if branch == "source_only":
                    require(np.array_equal(scores.argmax(1), logp[te].argmax(1)), "positive source scale changed argmax")
                oof[out_index, te] = scores
            record["converged"] = True
        except Exception as error:
            record["failure"] = str(error)
            on_fold(record)
            raise
        counts[te] += 1
        records.append(record)
        on_fold(record)
    require(np.all(counts == 1) and np.isfinite(oof).all(), "OOF incomplete or repeated predictions")
    predictions = oof.argmax(2).astype(np.int64)
    require(np.array_equal(predictions[0], predictions[1]), "source-only argmax not preserved")
    return oof, predictions, records


def aggregate_accuracy(labels, predictions, rooms, num_classes=57, num_base=12):
    labels, predictions, rooms = np.asarray(labels), np.asarray(predictions), np.asarray(rooms)
    require(0 < num_base < num_classes and labels.shape == predictions.shape == rooms.shape, "evaluation axes invalid")
    require(labels.dtype.kind in "iu" and predictions.dtype.kind in "iu" and
            np.array_equal(np.unique(labels), np.arange(num_classes)) and
            np.all((predictions >= 0) & (predictions < num_classes)), "invalid evaluation classes")
    room_names, room_ids = np.unique(rooms, return_inverse=True)
    cells, inverse, counts = np.unique(np.column_stack((labels, room_ids)), axis=0, return_inverse=True, return_counts=True)
    correct = predictions == labels
    cell_correct = np.bincount(inverse, weights=correct.astype(np.int64), minlength=len(cells)).astype(np.int64)
    accuracy = 100.0 * cell_correct / counts
    class_rooms = np.bincount(cells[:, 0], minlength=num_classes)
    class_accuracy = np.bincount(cells[:, 0], weights=accuracy, minlength=num_classes) / class_rooms
    base = float(class_accuracy[:num_base].mean()); novel = float(class_accuracy[num_base:].mean())
    harmonic = 0.0 if base + novel == 0 else 2 * base * novel / (base + novel)
    cm = np.bincount(labels * num_classes + predictions, minlength=num_classes ** 2).reshape(num_classes, num_classes)
    metrics = dict(B_A=base, N_A=novel, H_A=harmonic, micro_accuracy=float(100 * correct.mean()),
                   class_accuracy=class_accuracy.tolist(), class_points=np.bincount(labels, minlength=num_classes).tolist(),
                   class_room_counts=class_rooms.tolist(),
                   class_room_accuracy=[dict(class_id=int(c), room=str(room_names[r]), total=int(n),
                                             correct=int(k), accuracy=float(acc))
                                        for (c, r), n, k, acc in zip(cells, counts, cell_correct, accuracy)])
    return metrics, cm


def pair_changes(labels, source, prediction, rooms, num_classes):
    good_before, good_after = source == labels, prediction == labels
    corrected = ~good_before & good_after
    damaged = good_before & ~good_after
    wrong = ~good_before & ~good_after & (source != prediction)
    codes = np.zeros(len(labels), dtype=np.int8)
    codes[corrected], codes[damaged], codes[wrong] = 1, -1, 2
    report = dict(corrected=int(corrected.sum()), damaged=int(damaged.sum()),
                  net_corrected=int(corrected.sum() - damaged.sum()), wrong_to_wrong=int(wrong.sum()),
                  class_corrected=np.bincount(labels[corrected], minlength=num_classes).tolist(),
                  class_damaged=np.bincount(labels[damaged], minlength=num_classes).tolist(),
                  class_wrong_to_wrong=np.bincount(labels[wrong], minlength=num_classes).tolist(),
                  per_room={str(r): dict(corrected=int(corrected[rooms == r].sum()),
                                         damaged=int(damaged[rooms == r].sum()),
                                         net_corrected=int(corrected[rooms == r].sum() - damaged[rooms == r].sum()),
                                         wrong_to_wrong=int(wrong[rooms == r].sum())) for r in np.unique(rooms)})
    transition = np.bincount(source * num_classes + prediction, minlength=num_classes ** 2).reshape(num_classes, num_classes)
    return report, codes, transition


def fixed_gates(results, main_net):
    source, main, shuffled = results["source_only"], results["main"], results["shuffled"]
    changes = dict(novel_gain_pp=main["N_A"] - source["N_A"], harmonic_gain_pp=main["H_A"] - source["H_A"],
                   base_gain_pp=main["B_A"] - source["B_A"], shuffle_harmonic_gain_pp=main["H_A"] - shuffled["H_A"])
    gates = dict(novel_at_least_05=changes["novel_gain_pp"] >= 0.5,
                 harmonic_at_least_05=changes["harmonic_gain_pp"] >= 0.5,
                 base_at_least_minus03=changes["base_gain_pp"] >= -0.3,
                 shuffle_harmonic_at_least_03=changes["shuffle_harmonic_gain_pp"] >= 0.3,
                 actual_net_positive=main_net > 0)
    return changes, gates


def score_predictions(labels, predictions, rooms, num_classes=57, num_base=12):
    require(predictions.shape == (len(BRANCHES), len(labels)), "prediction axes invalid")
    require(np.array_equal(predictions[0], predictions[1]), "source calibration changed predictions")
    results, cms, codes, transitions = {}, [], [], []
    for branch, pred in zip(BRANCHES, predictions):
        metrics, cm = aggregate_accuracy(labels, pred, rooms, num_classes, num_base)
        change, flags, transition = pair_changes(labels, predictions[0], pred, rooms, num_classes)
        results[branch] = dict(metrics, changes=change, diagnostic_only=branch == "native_only")
        cms.append(cm); codes.append(flags); transitions.append(transition)
    deltas, gates = fixed_gates(results, results["main"]["changes"]["net_corrected"])
    passed = all(gates.values())
    summary = dict(results=results, comparison=deltas, performance_gates=gates, performance_gates_passed=passed,
                   decision="pending_independent_audit" if passed else "stop", independent_audit_passed=False,
                   method_success=False, formal_eligible=False, unlock_locked_validation=False,
                   metric_scope="class-then-physical-room balanced support accuracy; not full-scene IoU/HM",
                   oracle_reported=False, native_only_is_candidate=False)
    return summary, dict(cm=np.asarray(cms), pairchanges=np.asarray(codes), source_to_prediction=np.asarray(transitions))


def verify_cache(cache_path, seal_path, seal_sha, kind, check=lambda: None):
    cache_path, seal_path = Path(cache_path).resolve(), Path(seal_path).resolve()
    require(sha256(seal_path) == seal_sha, "cache seal hash mismatch")
    seal = read_json(seal_path)
    require(seal.get("schema_version") == 1 and seal.get("cache_kind") == kind, "cache seal schema/kind mismatch")
    require(seal.get("method_success") is False and seal.get("formal_eligible") is False, "cache cannot assert scientific eligibility")
    files = seal.get("files")
    require(isinstance(files, dict) and bool(files), "missing cache file map")
    require(not any(PurePosixPath(p).name in ("run.json", "progress.json", "summary.json", "manifest.json", seal_path.name) for p in files),
            "mutable status or recursive seal in cache file map")
    verify_files(seal_path.parent, files, check)
    relative = cache_path.relative_to(seal_path.parent).as_posix()
    require(relative in files, "cache NPZ not bound by seal")
    identity = seal.get("input_identity", {})
    expected = dict(control_memory_sha256=BANK_SHA, bank_manifest_sha256=MANIFEST_SHA)
    expected.update(SOURCE_IDENTITY if kind == "source" else NATIVE_IDENTITY)
    for key, value in expected.items():
        require(identity.get(key) == value, "frozen cache identity mismatch: " + key)
    if kind == "source":
        identity_hash = identity.get("identity_sha256")
        require(isinstance(identity_hash, str) and re.fullmatch(r"[0-9a-f]{64}", identity_hash), "source cache missing internal identity hash")
    fields = ("row_index", "scene", "point_id", "coord", "prob", "feat") if kind == "source" else (
        "row_index", "scene", "point_id", "coord", "scores", "shuffled_scores", "donor_id")
    with np.load(cache_path, allow_pickle=False) as archive:
        require(set(archive.files) == set(fields), "unexpected cache fields, including forbidden labels")
    arrays = load_npz(cache_path, fields)
    require(sha256(cache_path) == files[relative] and sha256(seal_path) == seal_sha, "cache changed while reading")
    return arrays, seal


def validate_source_receipt(cache_path, seal_path, seal, bank, check=lambda: None):
    """Source producer's final 478-file contract; no scene GT or score recompute."""
    root = Path(seal_path).resolve().parent
    require(Path(cache_path).resolve() == root / "source_support.npz", "source final filename mismatch")
    scenes = sorted(set(bank["scene"].tolist()))
    required = {"source_support.npz", "runtime.json", "input_identity.json", "model_state.json"}
    required.update("scenes/%s/%s" % (s, f) for s in scenes for f in ("source_rows.npz", "commit.json"))
    require(len(scenes) == 237 and len(required) == 478 and set(seal["files"]) == required, "source 478-artifact set incomplete")
    require(seal.get("status") == "sealed" and seal.get("complete_source_support") is True
            and seal.get("labels_read") is False and seal.get("calibration_executed") is False, "source receipt not sealed/label-free")
    manifest = read_json(root / "manifest.json")
    require(manifest.get("status") == "completed" and manifest.get("completed") is True
            and manifest.get("calibration_allowed") is True and manifest.get("cache_seal_sha256") == sha256(seal_path),
            "source manifest does not authorize sealed calibration")
    identity_hash = seal["input_identity"].get("identity_sha256")
    require(isinstance(identity_hash, str) and re.fullmatch(r"[0-9a-f]{64}", identity_hash)
            and json_sha(manifest["identity"]) == identity_hash == manifest["identity_sha256"], "source internal identity hash mismatch")
    state = read_json(root / "model_state.json")
    model_sha = SOURCE_IDENTITY["source_model_state_sha256"]
    require(state.get("before") == state.get("after") == model_sha
            and state.get("parameters_and_buffers_unchanged") is True, "source model-state evidence mismatch")
    provenance = read_json(root / "input_identity.json")
    require(provenance.get("all_inputs_unchanged") is True and provenance.get("scene_point_row_identity") is True
            and provenance.get("labels_read") is False, "source input identity evidence invalid")
    for scene in scenes:
        check()
        commit = read_json(root / ("scenes/%s/commit.json" % scene))
        rows = np.flatnonzero(bank["scene"] == scene)
        require(commit.get("status") == "committed" and commit.get("scene") == scene and commit.get("split") == "train"
                and commit.get("identity_sha256") == identity_hash and commit.get("labels_read") is False
                and commit.get("coord_bitwise_equal") is True and commit.get("same_forward") is True
                and commit.get("model_state_sha256") == model_sha, "source per-scene contract invalid: " + scene)
        require(np.array_equal(np.asarray(commit.get("bank_rows")), rows) and commit.get("selected_points") == len(rows),
                "source committed row mapping mismatch: " + scene)
        require(commit.get("source_rows_sha256") == seal["files"]["scenes/%s/source_rows.npz" % scene],
                "source per-scene rows hash mismatch")


def validate_native_receipt(cache_path, seal_path, seal, bank, check=lambda: None):
    """Native producer's fixed 485-file receipt; numerical A audit stays external."""
    root = Path(seal_path).resolve().parent
    require(Path(cache_path).resolve() == root / "native_support.npz", "native final filename mismatch")
    scenes = sorted(set(bank["scene"].tolist()))
    required = {"native_support.npz", "input_identity.json", "runtime.json", "model_state.json", "model_load.json",
                "checkpoint_auxiliary.npz", "text_embeddings.npz", "text_encoder.json", "native_operator_smoke.npz",
                "native_operator_smoke.json", "native_cost.json"}
    required.update("scenes/%s/%s" % (s, f) for s in scenes for f in ("native_rows.npz", "commit.json"))
    require(len(scenes) == 237 and len(required) == 485 and set(seal["files"]) == required, "native 485-artifact set incomplete")
    require(seal.get("status") == "sealed" and seal.get("complete_native_support") is True
            and seal.get("labels_read") is False and seal.get("calibration_executed") is False,
            "native receipt not sealed/label-free")
    manifest = read_json(root / "manifest.json")
    require(manifest.get("status") == "completed" and manifest.get("completed") is True
            and manifest.get("calibration_allowed") is True and manifest.get("cache_seal_sha256") == sha256(seal_path),
            "native manifest does not authorize sealed calibration")
    identity = seal["input_identity"]
    require(identity.get("code_sha256") == NATIVE_PRODUCER_SHA, "native producer code identity mismatch")
    for key, expected in dict(control_memory_sha256=BANK_SHA, bank_manifest_sha256=MANIFEST_SHA, **NATIVE_IDENTITY).items():
        require(identity.get(key) == expected, "native frozen identity mismatch: " + key)
    provenance = read_json(root / "input_identity.json")
    identity_hash = identity.get("identity_sha256")
    require(isinstance(identity_hash, str) and re.fullmatch(r"[0-9a-f]{64}", identity_hash)
            and json_sha(provenance["input_identity"]) == identity_hash == provenance.get("identity_sha256")
            and manifest.get("identity_sha256") == identity_hash
            and manifest.get("identity") == provenance["input_identity"], "native internal identity hash mismatch")
    expected_identity = dict(provenance["input_identity"], identity_sha256=identity_hash,
                             shuffle_scenes=provenance["shuffle_scenes"])
    require(identity == expected_identity and provenance.get("all_inputs_unchanged") is True
            and provenance.get("scene_point_row_identity") is True and provenance.get("coord_bitwise_equal") is True
            and provenance.get("labels_read") is False and provenance.get("source_p0_read") is False,
            "native input identity/shuffle evidence mismatch")
    state = read_json(root / "model_state.json")
    model_sha = identity.get("smoke_model_state_sha256")
    require(isinstance(model_sha, str) and re.fullmatch(r"[0-9a-f]{64}", model_sha)
            and state.get("before") == state.get("after") == model_sha
            and state.get("parameters_and_buffers_unchanged") is True, "native model-state evidence mismatch")
    # Validate only existing sealed producer fields, without opening geometry,
    # reconstructing scores, or requiring any new producer metadata.
    for scene in scenes:
        check()
        commit = read_json(root / ("scenes/%s/commit.json" % scene))
        rows = np.flatnonzero(bank["scene"] == scene)
        require(commit.get("scene") == scene and commit.get("status") == "committed" and commit.get("split") == "train"
                and commit.get("identity_sha256") == identity_hash and commit.get("labels_read") is False
                and commit.get("source_p0_read") is False and commit.get("coord_bitwise_equal") is True
                and commit.get("same_forward") is True and commit.get("model_unchanged") is True
                and commit.get("model_state_sha256") == model_sha and commit.get("forward_count") == 1,
                "native scene commit identity/scope mismatch: " + scene)
        require(np.array_equal(np.asarray(commit.get("bank_rows")), rows) and commit.get("selected_points") == len(rows),
                "native committed row mapping mismatch: " + scene)
        require(commit.get("native_rows_sha256") == seal["files"]["scenes/%s/native_rows.npz" % scene]
                and commit.get("shuffle") == identity["shuffle_scenes"][scene]
                and commit.get("whole_vectors_moved") is True and commit.get("score_equality_rejected") is False,
                "native scene row/shuffle contract mismatch: " + scene)


def validate_alignment(bank, source, native, num_rows=7135, num_classes=57):
    require(bank["coord"].shape == (num_rows, 3) and bank["coord"].dtype.kind == "f"
            and np.isfinite(bank["coord"]).all(), "invalid bank coordinates")
    require(bank["point_id"].shape == bank["scene"].shape == (num_rows,) and bank["point_id"].dtype.kind in "iu"
            and np.all(bank["point_id"] >= 0), "invalid bank identity")
    require(len(set(zip(bank["scene"].tolist(), bank["point_id"].tolist()))) == num_rows, "duplicate scene/point identity")
    for cache in (source, native):
        require(cache["row_index"].dtype.kind in "iu" and np.array_equal(cache["row_index"], np.arange(num_rows)), "cache row order mismatch")
        for key in ("scene", "point_id", "coord"):
            require(np.array_equal(cache[key], bank[key]), "exact bank/cache identity mismatch: " + key)
        require(cache["coord"].dtype == bank["coord"].dtype and cache["coord"].tobytes() == bank["coord"].tobytes(),
                "coordinates not byte-identical")
    require(source["prob"].shape == (num_rows, num_classes) and source["feat"].shape == (num_rows, 256)
            and np.isfinite(source["feat"]).all(), "source cache dimensions/finite")
    logp = source_log_probabilities(source["prob"])
    require(native["scores"].shape == native["shuffled_scores"].shape == (num_rows, num_classes)
            and np.isfinite(native["scores"]).all() and np.isfinite(native["shuffled_scores"]).all(), "native score dimensions/finite")
    donor = native["donor_id"]
    require(donor.shape == (num_rows,) and donor.dtype.kind in "iu" and np.all(donor >= 0)
            and np.all(donor != bank["point_id"]), "invalid/fixed-point donor IDs")
    physical_rooms(bank["scene"])
    return logp


def validate_donor_metadata(bank, native, identity):
    """Validate declared cache contract; no second full-scene Sattolo or inference."""
    scenes = identity.get("shuffle_scenes")
    require(isinstance(scenes, dict) and set(scenes) == set(bank["scene"].tolist()), "missing fullscene shuffle metadata")
    for scene, item in scenes.items():
        n = item.get("raw_points")
        require(isinstance(n, int) and not isinstance(n, bool) and n >= 2, "invalid fullscene point count")
        seed = int.from_bytes(hashlib.sha256(("20261107|N7|fullscene_derangement|train|" + scene).encode("utf-8")).digest()[:8], "big")
        require(item.get("seed") == seed and item.get("algorithm") == "Sattolo" and item.get("bit_generator") == "PCG64",
                "shuffle algorithm/seed mismatch")
        require(isinstance(item.get("numpy_version"), str) and bool(item["numpy_version"]), "shuffle NumPy version missing")
        require(isinstance(item.get("mapping_sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", item["mapping_sha256"]), "shuffle map hash missing")
        rows = bank["scene"] == scene
        require(np.all(bank["point_id"][rows] < n) and np.all(native["donor_id"][rows] < n), "donor/source outside fullscene")
        require(len(np.unique(native["donor_id"][rows])) == int(rows.sum()), "donor not injective within scan")


def read_bank_labels(path, expected_sha, rows=None):
    require(sha256(path) == expected_sha, "bank hash mismatch before label access")
    labels = load_npz(path, ("label",))["label"]
    require(labels.ndim == 1 and labels.dtype.kind in "iu", "invalid authorized bank label vector")
    require(sha256(path) == expected_sha, "bank changed during label access")
    return labels.copy() if rows is None else labels[rows].copy()


def seal_splits(output, bank, splits):
    output = Path(output)
    digest = save_npz(output / "split_indices.npz", **splits, row_index=np.arange(len(bank["scene"])),
                      scene=bank["scene"], point_id=bank["point_id"], coord=bank["coord"])
    write_json(output / "split_seal.json", dict(schema_version=1, labels_read=False,
               rule="all scans and all classes of one physical room held out; train is exact complement",
               files={"split_indices.npz": digest}))


def seal_predictions(output, input_hashes, n_rows, n_classes, n_folds, check=lambda: None):
    output = Path(output)
    names = ["input_identity.json", "split_indices.npz", "split_seal.json", "oof_predictions.npz"]
    names.extend("folds/fold_%03d.json" % i for i in range(n_folds))
    for i in range(n_folds):
        record = read_json(output / ("folds/fold_%03d.json" % i))
        require(record["converged"] and set(record["fits"]) == {"source_only", "main", "shuffled"}, "incomplete fold cannot seal")
        require(all(v["converged"] for v in record["fits"].values()), "nonconverged fit cannot seal")
    files = {}
    for name in names:
        check(); files[name] = sha256(output / name)
    value = dict(schema_version=1, branch_names=list(BRANCHES), n_rows=n_rows, n_classes=n_classes, n_folds=n_folds,
                 files=files, input_hashes=input_hashes, fit_used_authorized_training_labels=True,
                 held_labels_passed_to_fold_fit=False, evaluation_labels_read=False,
                 method_success=False, formal_eligible=False)
    write_json(output / "prediction_seal.json", value)
    return value


def evaluate_sealed(output, bank_path, bank_sha, num_classes=57, num_base=12, check=lambda: None):
    output = Path(output)
    seal = read_json(output / "prediction_seal.json")
    require(seal["schema_version"] == 1 and seal["branch_names"] == list(BRANCHES)
            and seal["n_classes"] == num_classes and seal["input_hashes"]["bank"] == bank_sha
            and seal.get("fit_used_authorized_training_labels") is True
            and seal.get("held_labels_passed_to_fold_fit") is False
            and seal.get("evaluation_labels_read") is False, "prediction seal identity/label boundary mismatch")
    required = {"input_identity.json", "split_indices.npz", "split_seal.json", "oof_predictions.npz"}
    required.update("folds/fold_%03d.json" % i for i in range(seal["n_folds"]))
    require(set(seal["files"]) == required, "prediction seal artifact set mismatch")
    verify_files(output, seal["files"], check)
    split_seal = read_json(output / "split_seal.json")
    require(split_seal.get("labels_read") is False
            and split_seal.get("files") == {"split_indices.npz": seal["files"]["split_indices.npz"]},
            "split seal missing or changed")
    split = load_npz(output / "split_indices.npz", ("room", "fold_index", "held_rooms", "train_indices", "train_offsets", "held_indices", "held_offsets"))
    require(split["room"].shape == split["fold_index"].shape == (seal["n_rows"],)
            and len(split["held_rooms"]) == seal["n_folds"]
            and np.array_equal(np.unique(split["fold_index"]), np.arange(seal["n_folds"]))
            and np.array_equal(split["room"], split["held_rooms"][split["fold_index"]]), "split fold/room inventory mismatch")
    data = load_npz(output / "oof_predictions.npz", ("scores", "predictions", "row_index", "branch_names"))
    require(data["scores"].shape == (len(BRANCHES), seal["n_rows"], num_classes)
            and np.isfinite(data["scores"]).all(), "sealed score axes/finite")
    require(data["branch_names"].tolist() == list(BRANCHES)
            and np.array_equal(data["row_index"], np.arange(seal["n_rows"]))
            and np.array_equal(data["predictions"], data["scores"].argmax(2)), "sealed prediction/index mismatch")
    for fold in range(seal["n_folds"]):
        tr, te = fold_rows(split, fold)
        record = read_json(output / ("folds/fold_%03d.json" % fold))
        require(record.get("converged") is True and record.get("held_room") == str(split["held_rooms"][fold])
                and record.get("train_indices_sha256") == array_sha(tr) and record.get("held_indices_sha256") == array_sha(te),
                "sealed fold identity/convergence mismatch")
        require(set(record["fits"]) == {"source_only", "main", "shuffled"}
                and all(fit.get("converged") is True for fit in record["fits"].values()), "sealed optimizer did not converge")
    check()
    # This is the first EVALUATION access to labels, after validating the full seal.
    # Earlier training access was legal and is explicitly recorded, not denied.
    labels = read_bank_labels(bank_path, bank_sha)
    require(len(labels) == seal["n_rows"], "evaluation bank row mismatch")
    summary, arrays = score_predictions(labels, data["predictions"], split["room"], num_classes, num_base)
    summary["prediction_seal_sha256"] = sha256(output / "prediction_seal.json")
    summary["label_access"] = dict(training_labels_used=True, split_sealed_before_training_label_load=True,
                                   each_fit_receives_train_labels_only=True, evaluator_labels_loaded_after_prediction_seal=True)
    return summary, arrays


def run(args, budget):
    output = Path(args.output)
    require(sha256(args.bank) == BANK_SHA and sha256(args.bank_manifest) == MANIFEST_SHA, "frozen bank/manifest hash mismatch")
    manifest = read_json(args.bank_manifest)
    require(manifest["control_memory_sha256"] == BANK_SHA and manifest["num_base"] == 12 and manifest["num_classes"] == 57,
            "frozen manifest class identity mismatch")
    bank = load_npz(args.bank, ("scene", "point_id", "coord"))  # label deliberately not opened yet
    source, source_seal = verify_cache(args.source_cache, args.source_seal, args.source_seal_sha256, "source", budget.check)
    native, native_seal = verify_cache(args.native_cache, args.native_seal, args.native_seal_sha256, "native", budget.check)
    logp = validate_alignment(bank, source, native)
    validate_source_receipt(args.source_cache, args.source_seal, source_seal, bank, budget.check)
    validate_native_receipt(args.native_cache, args.native_seal, native_seal, bank, budget.check)
    require(len(np.unique(bank["scene"])) == 237, "formal cache must contain 237 scans")
    splits = make_splits(bank["scene"], expected_rooms=191)
    validate_donor_metadata(bank, native, native_seal["input_identity"])
    input_hashes = {"bank": BANK_SHA, "bank_manifest": MANIFEST_SHA, "source_seal": args.source_seal_sha256,
                    "native_seal": args.native_seal_sha256, "source_cache": sha256(args.source_cache), "native_cache": sha256(args.native_cache)}
    identity = dict(input_hashes=input_hashes, source_cache_identity=source_seal["input_identity"],
                    native_cache_identity=native_seal["input_identity"],
                    rows=7135, scans=237, rooms=191, classes=57, num_base=12,
                    source_sha256=sha256(__file__), test_sha256=sha256(Path(__file__).with_name("test_fit_support.py")),
                    versions=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__),
                    parameters=dict(bounds=BOUNDS, optimizer=OPT_OPTIONS, regularizer=REG, cpu_threads=4),
                    source_recomputed_true_fragment_probabilities=True, fullscene_shuffle_recomputed_here=False,
                    exposure="source support exposed; RegionPLC16 shares teacher family; validation-best metadata; not blind")
    write_json(output / "input_identity.json", identity)
    seal_splits(output, bank, splits)
    labels = read_bank_labels(args.bank, BANK_SHA)
    require(labels.shape == (7135,) and np.array_equal(np.unique(labels), np.arange(57)), "formal bank labels/classes mismatch")

    def record_fold(record):
        write_json(output / ("folds/fold_%03d.json" % record["fold"]), record)
        write_json(output / "progress.json", dict(stage="support_room_oof", fold=record["fold"], total=191,
                   held_room=record["held_room"], converged=record["converged"], elapsed_seconds=budget.elapsed()), replace=True)

    scores, preds, records = leave_room_out(logp, native["scores"], native["shuffled_scores"], labels,
                                            bank["scene"], splits, 57, budget.check, record_fold)
    del labels
    budget.check()
    save_npz(output / "oof_predictions.npz", scores=scores, predictions=preds, branch_names=np.asarray(BRANCHES),
             row_index=np.arange(7135), scene=bank["scene"], point_id=bank["point_id"], room=splits["room"])
    for path, digest in ((args.bank, BANK_SHA), (args.bank_manifest, MANIFEST_SHA),
                         (args.source_cache, input_hashes["source_cache"]), (args.native_cache, input_hashes["native_cache"]),
                         (args.source_seal, args.source_seal_sha256), (args.native_seal, args.native_seal_sha256)):
        budget.check(); require(sha256(path) == digest, "input changed during fit")
    seal_predictions(output, input_hashes, 7135, 57, 191, budget.check)
    summary, evaluation = evaluate_sealed(output, args.bank, BANK_SHA, check=budget.check)
    evaluation_sha = save_npz(output / "evaluation.npz", **evaluation)
    summary.update(status="evaluated_pending_completion", completed=False, all_191_folds_converged=all(r["converged"] for r in records),
                   evaluation_sha256=evaluation_sha, input_hashes=input_hashes, parameters=identity["parameters"],
                   elapsed_seconds=budget.elapsed(), budget_seconds=budget.seconds,
                   limitations=[identity["exposure"], "base classes have only two rooms; affected folds train on one",
                                "fullscene shuffle retains scene-level semantics; selected subsets need not share distribution",
                                "support supervision calibrates two coefficients; not zero-training", "no full-support refit or next-stage launch"])
    # The caller captures diagnostics, then publishes terminal summary/run/progress
    # under one lock and verifies the deadline AFTER all writes. No success here.
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "bank-manifest", "source-cache", "source-seal", "source-seal-sha256",
                 "native-cache", "native-seal", "native-seal-sha256", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--budget-seconds", type=float, default=1200.0)
    args = parser.parse_args(argv)
    budget = Deadline(args.budget_seconds)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    terminal = TerminalState(output, budget)
    timer = threading.Timer(max(0.001, budget.seconds - budget.elapsed()), terminal.watchdog)
    timer.daemon = True
    try:
        terminal.start()
        timer.start()
        summary = terminal.complete(run(args, budget))
        print(json.dumps({k: summary[k] for k in ("status", "decision", "performance_gates", "elapsed_seconds")}, ensure_ascii=False))
        return 0
    except Exception as error:
        terminal.fail("timeout" if isinstance(error, TimeoutError) else "failed", error)
        print(type(error).__name__ + ": " + str(error), file=sys.stderr)
        return 1
    finally:
        timer.cancel()


if __name__ == "__main__":
    raise SystemExit(main())
