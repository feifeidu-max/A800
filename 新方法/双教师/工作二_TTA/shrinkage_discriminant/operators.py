"""Raw-feature shared within-class shrinkage discriminant operators."""
import hashlib
import importlib.util
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

RHOS = (0.01, 0.1, 1.0)
VARIANTS = ("shrinkage", "isotropic")
_ALPHAS = (0.05, 0.1, 0.2, 0.4)
_SHA256 = "c7b34aafe9052b95abc27827980380b3a6541284efbc8ecccd3012b233020c44"
_REMOTE = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/"
               "work2_score_calibration_20261108/code_v1/operators.py")


def _load_calibration():
    adjacent = Path(__file__).resolve().parent.parent / "score_calibration" / "operators.py"
    override = os.environ.get("SCORE_CALIBRATION_CORE_PATH")
    path = Path(override) if override else (adjacent if adjacent.is_file() else _REMOTE)
    path = path.resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != _SHA256:
        raise RuntimeError("sealed score-calibration core SHA-256 mismatch: %s" % path)
    spec = importlib.util.spec_from_file_location("_sealed_score_calibration_operators", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load sealed score-calibration core: %s" % path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if hashlib.sha256(path.read_bytes()).hexdigest() != _SHA256:
        raise RuntimeError("sealed score-calibration core changed while loading: %s" % path)
    return module


calibration = _load_calibration()
_core = calibration._core


def _array(features):
    x = np.asarray(features)
    if x.ndim != 2 or x.shape[1] != 256 or x.dtype.kind != "f":
        raise ValueError("features must be floating [N,256]")
    return x.astype(np.float64, copy=False)


def query_valid(features):
    """Return the raw-feature validity mask; callers implement source fallback."""
    x = _array(features)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        norms = np.linalg.norm(x, axis=1)
    return np.isfinite(x).all(axis=1) & np.isfinite(norms) & (norms > 0)


def _support(features, labels, rooms):
    x = _array(features)
    if not len(x) or not query_valid(x).all():
        raise ValueError("support features must be nonempty, finite and nonzero")
    return x, _core._labels(labels, len(x)), _core._rooms(rooms, len(x))


def _rho(rho):
    if isinstance(rho, (bool, np.bool_)) or not isinstance(rho, (int, float, np.integer, np.floating)) or rho not in RHOS:
        raise ValueError("rho must be 0.01, 0.1, or 1")
    return float(rho)


def _system(x, labels, rooms, target):
    weights = calibration.training_weights(labels, rooms)
    if all(np.array_equal(x[labels == cls], np.broadcast_to(x[labels == cls][0], x[labels == cls].shape))
           for cls in range(57)):
        raise ValueError("within-class covariance must have positive trace")
    tensor = torch.as_tensor(x, dtype=torch.float64, device=target)
    y = torch.as_tensor(labels, dtype=torch.long, device=target)
    w = torch.as_tensor(weights, dtype=torch.float64, device=target)
    mu = torch.zeros((57, 256), dtype=torch.float64, device=target)
    mu.index_add_(0, y, tensor * w[:, None])
    mu = mu * 57.0
    delta = tensor - mu.index_select(0, y)
    sw = delta.T @ (delta * w[:, None])
    sw = (sw + sw.T) * 0.5
    tau = float((torch.trace(sw) / 256).item())
    if not math.isfinite(tau) or tau <= 0 or not bool(torch.isfinite(mu).all()) or not bool(torch.isfinite(sw).all()):
        raise ValueError("within-class covariance must be finite with positive trace")
    return mu, sw, tau


def _solve(mu, sw, tau, rho):
    rho = _rho(rho)
    system = (1.0 - rho) * sw + rho * tau * torch.eye(256, dtype=torch.float64, device=sw.device)
    rhs = mu.T
    b = torch.linalg.solve(system, rhs)
    residual = float((torch.linalg.vector_norm(system @ b - rhs) /
                      torch.clamp(torch.linalg.vector_norm(rhs), min=1e-30)).item())
    bias = -0.5 * torch.sum(mu * b.T, dim=1)
    if not bool(torch.isfinite(b).all()) or not bool(torch.isfinite(bias).all()) or not math.isfinite(residual) or residual > 1e-8:
        raise ValueError("invalid solution or solve relative residual exceeds 1e-8")
    return b, bias, residual


def fit_oof(features, labels, rooms, device="cpu", on_solve=None, check=None):
    """Recompute weights and statistics after each whole-room exclusion."""
    x, y, r = _support(features, labels, rooms)
    if on_solve is not None and not callable(on_solve):
        raise ValueError("on_solve must be callable or None")
    if check is not None and not callable(check):
        raise ValueError("check must be callable or None")
    for cls in range(57):
        if len(np.unique(r[y == cls])) < 2:
            raise ValueError("every class must span at least two physical rooms")
    target = _core._device(device)
    folds = np.unique(r)
    names = folds.astype(str)
    if len(np.unique(names)) != len(folds):
        raise ValueError("room IDs must remain distinct as Unicode")
    scores = {rho: np.empty((len(x), 57), dtype=np.float64) for rho in RHOS}
    means = np.empty((len(folds), 57, 256), dtype=np.float64)
    counts = np.empty(len(folds), dtype=np.int64)
    taus = np.empty(len(folds), dtype=np.float64)
    residuals = np.empty((len(folds), len(RHOS)), dtype=np.float64)
    count = 0
    with torch.no_grad():
        for i, room in enumerate(folds):
            if check is not None:
                check()
            keep = r != room
            mu, sw, tau = _system(x[keep], y[keep], r[keep], target)
            held = torch.as_tensor(x[~keep], dtype=torch.float64, device=target)
            means[i], counts[i], taus[i] = mu.cpu().numpy(), int(keep.sum()), tau
            for j, rho in enumerate(RHOS):
                if check is not None:
                    check()
                started = time.perf_counter()
                b, bias, residual = _solve(mu, sw, tau, rho)
                if target.type == "cuda":
                    torch.cuda.synchronize(target)
                seconds = time.perf_counter() - started
                count += 1
                residuals[i, j] = residual
                if on_solve is not None:
                    on_solve({"room": str(names[i]), "rho": rho, "tau": tau,
                              "relative_residual": residual, "train_count": int(counts[i]),
                              "seconds": seconds})
                scores[rho][~keep] = (held @ b + bias).cpu().numpy()
    if any(not np.isfinite(value).all() for value in scores.values()):
        raise ValueError("OOF scores must be finite")
    return {"scores_by_rho": scores, "fold_rooms": names, "fold_mu": means,
            "fold_train_count": counts, "fold_tau": taus, "fold_residual": residuals,
            "fit_count": count}


def fit_final(features, labels, rooms, rho, device="cpu"):
    """Fit one final model from all supplied authorized support rows."""
    rho = _rho(rho)
    x, y, r = _support(features, labels, rooms)
    target = _core._device(device)
    with torch.no_grad():
        mu, sw, tau = _system(x, y, r, target)
        b, bias, residual = _solve(mu, sw, tau, rho)
    return {"B": b.cpu().numpy(), "bias": bias.cpu().numpy(), "mu": mu.cpu().numpy(),
            "tau": tau, "rho": rho, "residual": residual, "fitted": True}


def predict_scores(features, state, device="cpu", batch_size=1024):
    """Apply one fixed FP64 model to valid raw query rows."""
    x = _array(features)
    if not query_valid(x).all():
        raise ValueError("query features must be finite and nonzero")
    if not isinstance(state, dict) or state.get("fitted") is not True:
        raise ValueError("state must be fitted")
    b, bias = np.asarray(state.get("B")), np.asarray(state.get("bias"))
    if (b.shape != (256, 57) or b.dtype != np.float64 or not np.isfinite(b).all()
            or bias.shape != (57,) or bias.dtype != np.float64 or not np.isfinite(bias).all()):
        raise ValueError("B and bias must be finite FP64 [256,57] and [57]")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    target = _core._device(device)
    out = np.empty((len(x), 57), dtype=np.float64)
    with torch.no_grad():
        bt = torch.as_tensor(b, dtype=torch.float64, device=target)
        bias_t = torch.as_tensor(bias, dtype=torch.float64, device=target)
        for start in range(0, len(x), batch_size):
            stop = min(start + batch_size, len(x))
            out[start:stop] = (torch.as_tensor(x[start:stop], dtype=torch.float64, device=target) @ bt + bias_t).cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError("scores must be finite")
    return out


def _winner(grid, baseline):
    minimum = min(row["nll"] for row in grid)
    if baseline - minimum <= 1e-12:
        return grid[0]
    return min((row for row in grid[1:] if row["nll"] <= minimum + 1e-12),
               key=lambda row: (row["alpha"], -row["rho"]))


def select_support(p0, scores_by_rho, labels, rooms, on_temperature=None):
    """Fit three temperatures and select the fixed local and global grids."""
    if on_temperature is not None and not callable(on_temperature):
        raise ValueError("on_temperature must be callable or None")
    if not isinstance(scores_by_rho, dict) or set(scores_by_rho) != set(RHOS):
        raise ValueError("scores_by_rho must contain the three fixed rho values")
    arrays = {rho: calibration._scores(scores_by_rho[rho]) for rho in RHOS}
    if any(value.shape != arrays[RHOS[0]].shape for value in arrays.values()):
        raise ValueError("OOF score shapes must agree")
    weights = calibration.training_weights(labels, rooms)
    y, weights = calibration._labels_weights(labels, weights, len(arrays[RHOS[0]]))
    baseline = calibration.nll(p0, y, weights)
    source = {"rho": None, "temperature": None, "alpha": 0.0, "nll": baseline}
    grid = [source]
    temperatures = {}
    timings = []
    for rho in RHOS:
        started = time.perf_counter()
        summary = calibration.fit_temperature(arrays[rho], y, weights)
        event = {"rho": rho, "temperature": summary["temperature"],
                 "inverse_temperature": summary["inverse_temperature"],
                 "seconds": time.perf_counter() - started, "boundary": summary["boundary"],
                 "iterations": summary["iterations"]}
        temperatures[rho] = summary
        timings.append(event)
        if on_temperature is not None:
            on_temperature(dict(event))
        for alpha in _ALPHAS:
            mixed = calibration.newmix(p0, arrays[rho], summary["temperature"], alpha)
            grid.append({"rho": rho, "temperature": summary["temperature"], "alpha": alpha,
                         "nll": calibration.nll(mixed, y, weights)})
    variants = {}
    for name, rhos in (("shrinkage", RHOS[:2]), ("isotropic", RHOS[2:])):
        local_grid = [source.copy()] + [row.copy() for row in grid[1:] if row["rho"] in rhos]
        chosen = _winner(local_grid, baseline)
        prob = (np.asarray(p0).copy() if chosen["rho"] is None else
                calibration.newmix(p0, arrays[chosen["rho"]], chosen["temperature"], chosen["alpha"]))
        variants[name] = {"rho": chosen["rho"], "temperature": chosen["temperature"],
                          "alpha": chosen["alpha"], "baseline_nll": baseline,
                          "selected_nll": chosen["nll"], "improvement": baseline - chosen["nll"],
                          "grid": local_grid, "oof_prob": prob}
    global_grid = [dict(source, variant=None)] + [dict(row, variant="isotropic" if row["rho"] == 1.0 else "shrinkage") for row in grid[1:]]
    winner = _winner(global_grid, baseline).copy()
    if winner["variant"] is not None:
        local = variants[winner["variant"]]
        if any(winner[key] != local[key] for key in ("rho", "temperature", "alpha")) or winner["nll"] != local["selected_nll"]:
            raise ValueError("global winner does not match local winner")
    return {"variants": variants, "winner": winner, "grid": global_grid,
            "baseline_nll": baseline, "selected_nll": winner["nll"],
            "improvement": baseline - winner["nll"], "temp_by_rho": temperatures,
            "temperature_fit_count": len(timings), "timings": timings}
