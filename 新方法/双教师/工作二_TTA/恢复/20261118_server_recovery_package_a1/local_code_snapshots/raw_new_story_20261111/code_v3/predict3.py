"""Stage 2 predict: apply the base readout, the stability gate and its controls.

Every branch is a fixed function of the sealed base readout, the sealed perturbed
heads and the query features. No query label is read, and only hard labels plus
aggregate stability statistics are written.
"""
import importlib.util
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V2 = ROOT / "code_v2"
BUNDLE = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/"
              "work2_raw_four_settings_20261109/bundle_v1")
RAW = BUNDLE / "scannetpp_raw"
for path in (str(HERE), str(V2), str(RAW)):
    if path not in sys.path:
        sys.path.insert(0, path)

import branches2 as br  # noqa: E402
import ctx3 as ctxmod  # noqa: E402

need = ctxmod.need


def _mod(name, base):
    spec = importlib.util.spec_from_file_location("_dr3_" + name, str(base / (name + ".py")))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sealed(ctx, common, folder, expected, stage):
    need(folder is not None and expected is not None, "sealed input required")
    folder = Path(folder).resolve()
    seal = common.verify_seal(folder, expected)
    need(seal.get("stage") == stage and seal.get("key") == ctx["key"] and seal.get("seed") == ctx["seed"],
         "%s seal identity" % stage)
    need(seal.get("inputs", {}).get("checkpoint_sha256") == ctx["entry"]["checkpoint_sha256"],
         "%s checkpoint identity" % stage)
    return folder, seal


def _dist(scores, temperature):
    centered = br.centering_max(np.asarray(scores, dtype=np.float64))
    exponent = np.exp(centered / float(temperature))
    return exponent / exponent.sum(axis=1, keepdims=True, dtype=np.float64)


def _mix_alpha(p0, dist, alpha):
    a = np.asarray(alpha, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    mixed = (1.0 - a) * p0 + a * dist
    return mixed / mixed.sum(axis=1, keepdims=True, dtype=np.float64)


def _gate_branches(p0, feat, valid, base_matrix, heads, temperature, alpha, alpha_const,
                   source, adapted):
    """Return {branch: labels} and stability statistics for one perturbation mode.

    All controls act only on the source/adapted conflict set; outside it every
    branch keeps the adapted label, so differences are attributable to the gate.
    """
    rows = np.flatnonzero(valid)
    conflict = source != adapted
    mixing = rows[conflict[rows]]
    count = np.zeros(len(p0), dtype=np.int32)
    ensemble_sum = None
    if len(mixing):
        for matrix in heads:
            dist = _dist(feat[mixing] @ matrix, temperature)
            count[mixing] += (_mix_alpha(p0[mixing], dist, alpha).argmax(1) == adapted[mixing])
            ensemble_sum = dist if ensemble_sum is None else ensemble_sum + dist
    ratio = np.ones(len(p0), dtype=np.float64)
    if len(rows):
        ratio[rows] = count[rows].astype(np.float64) / float(len(heads))

    out = {}
    for name in ("gate", "ensemble", "half", "const", "src"):
        out[name] = adapted.copy()
    if len(mixing):
        base_dist = _dist(feat[mixing] @ base_matrix, temperature)
        p0c = p0[mixing]
        eff = alpha * ratio[mixing]
        out["gate"][mixing] = _mix_alpha(p0c, base_dist, eff).argmax(1)
        out["ensemble"][mixing] = _mix_alpha(p0c, ensemble_sum / float(len(heads)), alpha).argmax(1)
        out["half"][mixing] = _mix_alpha(p0c, base_dist, 0.5 * alpha).argmax(1)
        out["const"][mixing] = _mix_alpha(p0c, base_dist, alpha_const).argmax(1)
        alpha_h = alpha * (1.0 - p0c[np.arange(len(mixing)), source[mixing]])
        mixed = (1.0 - alpha_h)[:, None] * p0c + alpha_h[:, None] * base_dist
        out["src"][mixing] = (mixed / mixed.sum(axis=1, keepdims=True)).argmax(1)
    stats = dict(conflict=int(np.count_nonzero(conflict[rows])) if len(rows) else 0,
                 ratio_mean=float(ratio[rows].mean()) if len(rows) else 0.0,
                 ratio_conflict_mean=float(ratio[mixing].mean()) if len(mixing) else 0.0,
                 ratio_zero=int(np.count_nonzero(ratio[mixing] == 0.0)) if len(mixing) else 0,
                 ratio_one=int(np.count_nonzero(ratio[mixing] == 1.0)) if len(mixing) else 0,
                 ratio_hist=[int(np.count_nonzero(np.abs(ratio[mixing] - edge) < 1e-9))
                             for edge in np.linspace(0.0, 1.0, len(heads) + 1)] if len(mixing) else [],
                 alpha_eff_mean=float((alpha * ratio[mixing]).mean()) if len(mixing) else 0.0)
    return out, stats



def run(ctx, common):
    out = ctx["out"]
    fit_dir, fit_seal = _sealed(ctx, common, ctx["fit_dir"], ctx["fit_seal"], "fit")
    dump_dir, dump_seal = _sealed(ctx, common, ctx["dump_dir"], ctx["dump_seal"], "dump")
    gates = common.read_json(fit_dir / "gates.json")
    temperature = float(gates["temperature"])
    alpha = float(gates["alpha"])
    alpha_const = float(gates["alpha_const"])
    modes = list(gates["spec"]["modes"])
    with np.load(str(fit_dir / "models.npz"), allow_pickle=False) as z:
        models = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
    classes = int(ctx["entry"]["num_classes"])

    names = ["source", "zero_increment", "raw22"]
    for mode in modes:
        names += ["gate_" + mode, "ensemble_" + mode, "half_" + mode,
                  "const_" + mode, "src_" + mode]

    records, diag = [], {}
    for scene in ctx["scenes"]:
        rel = "dump/" + scene + ".npz"
        need(rel in dump_seal["files"], "dump member missing: " + scene)
        with np.load(str(dump_dir / rel), allow_pickle=False) as z:
            feat = np.asarray(z["feat"], dtype=np.float64)
            p0 = np.asarray(z["p0"], dtype=np.float64)
            ids = np.asarray(z["point_id"])
        need(ids.dtype == np.int64 and np.array_equal(ids, np.arange(len(ids), dtype=np.int64)),
             "raw point axis mismatch")
        need(feat.shape == (len(ids), br.DIM) and p0.shape == (len(ids), classes), "dump shape")
        valid = np.isfinite(feat).all(axis=1)
        ix = np.flatnonzero(valid)
        valid[ix] &= np.linalg.norm(feat[ix], axis=1) > 0

        source = p0.argmax(1).astype(np.int16)
        adapted = source.copy()
        rows = np.flatnonzero(valid)
        if len(rows):
            prob = br.mix(p0[rows], feat[rows] @ models["B_base"], temperature, alpha)
            adapted[rows] = prob.argmax(1).astype(np.int16)
        branches = {"source": source, "zero_increment": source.copy(), "raw22": adapted}
        scene_stats = {}
        for mode in modes:
            heads = models["heads_" + mode]
            part, stats = _gate_branches(p0, feat, valid, models["B_base"], heads, temperature,
                                         alpha, alpha_const, source, adapted)
            branches["gate_" + mode] = part["gate"]
            branches["ensemble_" + mode] = part["ensemble"]
            branches["half_" + mode] = part["half"]
            branches["const_" + mode] = part["const"]
            branches["src_" + mode] = part["src"]
            scene_stats[mode] = stats
        diag[scene] = scene_stats
        pred = np.stack([branches[name] for name in names]).astype(np.int16)
        need(pred.shape == (len(names), len(ids)) and np.array_equal(pred[0], pred[1]),
             "branch stack invalid")
        (out / "predictions").mkdir(parents=True, exist_ok=True)
        common.write_npz(out / "predictions" / (scene + ".npz"), dict(pred=pred, point_id=ids))
        records.append(dict(scene=scene, points=int(len(ids)), invalid=int((~valid).sum()),
                            branch_predictions=int(pred.shape[0]),
                            sha256=common.sha(out / "predictions" / (scene + ".npz"))))
        print("predicted %s points=%d" % (scene, len(ids)), flush=True)

    common.write_json(out / "branches.json", dict(
        branches=names, modes=modes, temperature=temperature, alpha=alpha,
        alpha_const=alpha_const, fit_seal_sha256=ctx["fit_seal"],
        dump_seal_sha256=ctx["dump_seal"], scenes=records,
        stability_by_scene=diag, query_gt_loaded=False, full_probability_saved=False))
    files = ["branches.json"] + ["predictions/%s.npz" % row["scene"] for row in records]
    return files, dict(branches=len(names), scenes=len(records),
                       fit_seal_sha256=ctx["fit_seal"], query_gt_loaded=False)


def main(argv=None):
    parser = ctxmod.parser()
    parser.add_argument("--fit-dir", required=True)
    parser.add_argument("--fit-seal", required=True)
    parser.add_argument("--dump-dir", required=True)
    parser.add_argument("--dump-seal", required=True)
    args = parser.parse_args(argv)
    ctx = ctxmod.build(args)
    ctx.update(fit_dir=args.fit_dir, fit_seal=args.fit_seal,
               dump_dir=args.dump_dir, dump_seal=args.dump_seal)
    common = _mod("common", RAW)
    started = time.monotonic()
    try:
        files, extra = run(ctx, common)
        common.write_json(ctx["out"] / "cost.json", dict(elapsed=time.monotonic() - started, **extra))
        files = list(files) + ["cost.json"]
        common.seal_result(ctx, files, extra)
        print("stage2 predict complete branches=%d scenes=%d" % (extra["branches"], extra["scenes"]))
        return 0
    except BaseException as error:
        try:
            if (ctx["out"] / "seal.json").exists():
                (ctx["out"] / "seal.json").unlink()
            ctxmod.write_json(ctx["out"] / "terminal.json", dict(
                status="failed", stage="predict", error_type=type(error).__name__,
                error=str(error), traceback=traceback.format_exc()), replace=True)
        except BaseException:
            pass
        raise


if __name__ == "__main__":
    raise SystemExit(main())
