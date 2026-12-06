"""Fixed support IoU-HM selection over the sealed preprocessing grid."""
import hashlib
import importlib.util
import math
import os
from pathlib import Path

import numpy as np

_SHA256 = "19c9cbe3a2b6140ecbbf2de1d03009cc2dbab8a9218ea7c3ed86f278c7456b39"
_REMOTE = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/"
               "work2_feature_preprocess_20261108/code_v1/operators.py")
VARIANTS = ("raw", "l2", "cl2")
LAMBDAS = (0.01, 0.1, 1.0)
ALPHAS = (0.05, 0.1, 0.2, 0.4)
_TIE = 1e-12


def _load_preprocess():
    adjacent = Path(__file__).resolve().parent.parent / "feature_preprocess" / "operators.py"
    override = os.environ.get("FEATURE_PREPROCESS_CORE_PATH")
    path = Path(override) if override else (adjacent if adjacent.is_file() else _REMOTE)
    path = path.resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != _SHA256:
        raise RuntimeError("sealed feature-preprocess core SHA-256 mismatch: %s" % path)
    spec = importlib.util.spec_from_file_location("_sealed_feature_preprocess_operators", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load sealed feature-preprocess core: %s" % path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if hashlib.sha256(path.read_bytes()).hexdigest() != _SHA256:
        raise RuntimeError("sealed feature-preprocess core changed while loading: %s" % path)
    return module


preprocess = _load_preprocess()
calibration = preprocess.calibration


def metrics(cm):
    """Return percent metrics from a true-class by predicted-class count matrix."""
    counts = np.asarray(cm)
    if counts.shape != (57, 57) or counts.dtype.kind not in "iu" or np.any(counts < 0):
        raise ValueError("confusion matrix must be nonnegative integer [57,57]")
    values = counts.astype(np.float64)
    diagonal = np.diag(values)
    union = values.sum(axis=0) + values.sum(axis=1) - diagonal
    iou = np.divide(diagonal, union, out=np.zeros(57, dtype=np.float64), where=union != 0)
    base, novel = float(iou[:12].mean()), float(iou[12:].mean())
    total = float(values.sum())
    return {"base_iou": 100.0 * base, "novel_iou": 100.0 * novel,
            "hm": 100.0 * 2.0 * base * novel / (base + novel) if base + novel else 0.0,
            "accuracy": 100.0 * float(diagonal.sum()) / total if total else 0.0}


def _old_grid(selection):
    if not isinstance(selection, dict) or not isinstance(selection.get("grid"), list):
        raise ValueError("old selection must contain the complete global and variant grids")
    try:
        rebuilt = preprocess.select_global(selection.get("variants"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid old variant grids") from exc
    grid = selection["grid"]
    if len(grid) != 37:
        raise ValueError("old global grid must contain 37 candidates")
    keys = ("variant", "lambda_rel", "temperature", "alpha", "nll")
    expected = {(r["variant"], r["lambda_rel"], r["alpha"]): r for r in rebuilt["grid"]}
    seen = set()
    for row in grid:
        if not isinstance(row, dict) or any(k not in row for k in keys):
            raise ValueError("invalid old global candidate")
        try:
            key = (row["variant"], row["lambda_rel"], row["alpha"])
            ref = expected[key]
            if key in seen or row["temperature"] != ref["temperature"]:
                raise ValueError("old candidate identity or temperature mismatch")
            loss = row["nll"]
            if (isinstance(loss, (bool, np.bool_)) or not isinstance(loss, (int, float, np.integer, np.floating))
                    or not math.isfinite(loss) or abs(float(loss) - ref["nll"]) > 1e-10):
                raise ValueError("old candidate NLL mismatch")
            seen.add(key)
        except (KeyError, TypeError) as exc:
            raise ValueError("invalid old global candidate identity") from exc
    if seen != set(expected):
        raise ValueError("old candidate inventory mismatch")
    for variant in VARIANTS:
        for lam in LAMBDAS:
            temps = [r["temperature"] for r in grid if r["variant"] == variant and r["lambda_rel"] == lam]
            if len(temps) != 4 or any(t != temps[0] for t in temps):
                raise ValueError("old candidate temperatures disagree within a score grid")
    if selection.get("winner") != rebuilt["winner"]:
        raise ValueError("old NLL winner mismatch")
    for key in ("baseline_nll", "selected_nll", "improvement"):
        value = selection.get(key)
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
                or not math.isfinite(value) or abs(float(value) - rebuilt[key]) > 1e-10):
            raise ValueError("old NLL selection summary mismatch")
    return [{key: row[key] for key in keys} for row in grid]


def select_support(p0, scores_by_variant, labels, rooms, old_selection):
    """Re-evaluate the sealed 37 candidates without any fitting or query data."""
    p = np.asarray(p0)
    if (p.ndim != 2 or p.shape[1] != 57 or p.shape[0] == 0 or p.dtype != np.float32
            or not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1)
            or np.any(np.abs(p.sum(axis=1, dtype=np.float64) - 1.0) > 1e-5)):
        raise ValueError("p0 must be finite normalized float32 [N,57]")
    y = np.asarray(labels)
    r = np.asarray(rooms)
    if (y.shape != (len(p),) or y.dtype.kind not in "iu" or np.any(y < 0) or np.any(y >= 57)
            or r.shape != (len(p),) or r.dtype.kind not in "USiu"
            or (r.dtype.kind in "US" and np.any(r == ""))):
        raise ValueError("invalid support labels or physical rooms")
    for cls in range(57):
        if len(np.unique(r[y == cls])) < 2:
            raise ValueError("every class must span at least two physical rooms")
    if not isinstance(scores_by_variant, dict) or set(scores_by_variant) != set(VARIANTS):
        raise ValueError("scores must contain raw, l2 and cl2")
    scores = {}
    for variant in VARIANTS:
        group = scores_by_variant[variant]
        if not isinstance(group, dict) or set(group) != set(LAMBDAS):
            raise ValueError("each variant must contain the three fixed lambdas")
        scores[variant] = {}
        for lam in LAMBDAS:
            value = np.asarray(group[lam])
            if value.shape != p.shape or value.dtype != np.float64 or not np.isfinite(value).all():
                raise ValueError("scores must be finite float64 [N,57]")
            scores[variant][lam] = value
    grid = _old_grid(old_selection)
    weights = calibration.training_weights(y, r)
    matrices = np.empty((37, 57, 57), dtype=np.int64)
    probabilities = []
    prediction_hashes = []
    for i, row in enumerate(grid):
        mixed = (p.copy() if row["variant"] is None else
                 calibration.newmix(p, scores[row["variant"]][row["lambda_rel"]],
                                    row["temperature"], row["alpha"]))
        loss = calibration.nll(mixed, y, weights)
        if abs(loss - row["nll"]) > 1e-10:
            raise ValueError("old NLL mismatch for candidate %d" % i)
        prob = mixed.astype(np.float32, copy=False)
        pred = np.argmax(prob, axis=1).astype(np.uint8)
        matrices[i] = np.bincount(y.astype(np.int64) * 57 + pred.astype(np.int64),
                                  minlength=57 * 57).reshape(57, 57)
        row["support_metrics"] = metrics(matrices[i])
        probabilities.append(prob)
        prediction_hashes.append(hashlib.sha256(pred.tobytes()).hexdigest())
    source_index = next(i for i, row in enumerate(grid) if row["variant"] is None)
    source_hm = grid[source_index]["support_metrics"]["hm"]
    maximum = max(row["support_metrics"]["hm"] for row in grid)
    if maximum - source_hm <= _TIE:
        selected = source_index
    else:
        selected = min((i for i, row in enumerate(grid) if row["variant"] is not None
                        and row["support_metrics"]["hm"] >= maximum - _TIE),
                       key=lambda i: (VARIANTS.index(grid[i]["variant"]), grid[i]["alpha"],
                                      -grid[i]["lambda_rel"]))
    return {"grid": grid, "winner": grid[selected].copy(), "candidate_confusion": matrices,
            "hm_prob": probabilities[selected].copy(),
            "source_metrics": grid[source_index]["support_metrics"].copy(),
            "selected_metrics": grid[selected]["support_metrics"].copy(),
            "improvement_hm": grid[selected]["support_metrics"]["hm"] - source_hm,
            "candidate_prediction_sha256": prediction_hashes,
            "temperature_fit_count": 0, "oof_fit_count": 0}
