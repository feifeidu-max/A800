"""Stage 2 fit: perturbed heads on top of the sealed stage-1 base readout.

The base lambda/T/alpha are taken from the sealed stage-1 `raw22` selection and are
never re-selected here. Perturbed heads keep each class's total fitting weight and
change only the relative influence of the declared perturbation units.

Also estimates the support-side average stability used by the constant-alpha
control; that estimate is a support statistic, not a query statistic.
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
import branches3 as bx  # noqa: E402
import ctx3 as ctxmod  # noqa: E402

need = ctxmod.need


def _mod(name, base):
    spec = importlib.util.spec_from_file_location("_dr3_" + name, str(base / (name + ".py")))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_npz(folder, seal, name, keys):
    need(name in seal["files"], "seal lacks " + name)
    with np.load(str(Path(folder) / name), allow_pickle=False) as z:
        need(set(z.files) == set(keys), name + " schema")
        return {key: z[key] for key in z.files}


def _stable_ratio(p0, feat, heads, temperature, alpha, base_matrix):
    """Fraction of perturbed heads that return the adapted top-1, per row."""
    adapted = br.mix(p0, feat @ base_matrix, temperature, alpha)
    target = adapted.argmax(1)
    source = p0.argmax(1)
    count = np.zeros(len(p0), dtype=np.int32)
    for matrix in heads:
        prob = br.mix(p0, feat @ matrix, temperature, alpha)
        count += (prob.argmax(1) == target).astype(np.int32)
    ratio = count.astype(np.float64) / float(len(heads))
    conflict = source != target
    ratio[~conflict] = 1.0
    return ratio, conflict


def run(ctx, common, support):
    out = ctx["out"]
    need(ctx.get("support_dir") and ctx.get("support_seal"), "support dir and seal required")
    need(ctx.get("base_dir") and ctx.get("base_seal"), "sealed stage-1 fit required")
    folder = Path(ctx["support_dir"]).resolve()
    seal = common.verify_seal(folder, ctx["support_seal"])
    need(seal.get("stage") == "support" and seal.get("key") == ctx["key"], "support seal identity")
    need(seal.get("inputs", {}).get("checkpoint_sha256") == ctx["entry"]["checkpoint_sha256"],
         "support checkpoint identity")
    base_dir = Path(ctx["base_dir"]).resolve()
    base_seal = common.verify_seal(base_dir, ctx["base_seal"])
    need(base_seal.get("stage") == "fit" and base_seal.get("key") == ctx["key"], "base fit identity")

    bank = _load_npz(folder, seal, "bank.npz",
                     {"scene", "point_id", "coord", "feat", "label", "room", "p0"})
    x = np.asarray(bank["feat"], dtype=np.float64)
    y = np.asarray(bank["label"], dtype=np.int64)
    g = np.asarray(bank["room"])
    coords = np.asarray(bank["coord"], dtype=np.float64)
    scene_ids = np.asarray(bank["scene"]).astype(str)
    point_ids = np.asarray(bank["point_id"])
    p0 = np.asarray(bank["p0"], dtype=np.float64)
    classes = int(ctx["entry"]["num_classes"])
    need(x.shape[1] == br.DIM and p0.shape == (len(y), classes), "support shapes")

    spec = ctxmod.read_json(ROOT / "plans_v3" / ctxmod.SPEC)
    need(isinstance(spec, dict) and spec.get("schema_version") == 1, "stage-2 spec")
    draws = int(spec["draws"])
    salt = str(spec["salt"])
    need(1 <= draws <= 64, "declared draw count out of range")

    variants = common.read_json(base_dir / "variants.json")
    base_name = str(spec["base_variant"])
    need(base_name in variants["results"], "declared base variant missing")
    base_entry = variants["results"][base_name]
    sel = base_entry["selection"]
    need(sel["alpha"] > 0 and "matrix" in base_entry["final"], "base variant did not use the readout")
    lam_rel = float(sel["lambda_rel"])
    temperature = float(sel["temperature"])
    alpha = float(sel["alpha"])
    with np.load(str(base_dir / "models.npz"), allow_pickle=False) as z:
        base_matrix = np.asarray(z[base_entry["final"]["matrix"]], dtype=np.float64)
    need(base_matrix.shape == (br.DIM, classes), "base matrix shape")

    models = {"B_base": base_matrix}
    gates = {}
    started = time.time()
    for mode in spec["modes"]:
        units = bx.unit_ids(mode, y, g, coords, scene_ids, point_ids, classes)
        w = br.weights(y, g, classes, "class_room")
        heads, rows = bx.head_stack(x, y, w, lam_rel, classes, units, salt, draws, ctx["seed"])
        models["heads_" + mode] = heads.astype(np.float32)
        gates[mode] = dict(draws=draws, units=int(len(np.unique(units))),
                           weight_cv=rows[0]["weight_cv"], kish=rows[0]["kish"],
                           lambda_rel=lam_rel, residual_max=max(r["residual"] for r in rows),
                           multiplier_units=rows[0]["units"])

    const_mode = str(spec["constant_mode"])
    need(const_mode in spec["modes"], "constant-control mode not in declared modes")
    fold_ids = support.make_fold_ids(bank, ctx["entry"]["shot"])
    folds = np.asarray(g) if fold_ids is None else np.asarray(fold_ids)
    weight_eval = br.weights(y, g, classes, "class_room")
    numerator = 0.0
    denominator = 0.0
    conflict_points = 0
    for fold in np.unique(folds):
        keep = folds != fold
        held = np.flatnonzero(~keep)
        if not len(held):
            continue
        w_train = br.weights(y[keep], g[keep], classes, "class_room")
        targets = np.eye(classes, dtype=np.float64)[y[keep]]
        b_fold, _, _ = bx.head(x[keep], y[keep], targets, w_train, lam_rel, classes)
        units_train = bx.unit_ids(const_mode, y[keep], g[keep], coords[keep], scene_ids[keep],
                                  point_ids[keep], classes)
        heads, _ = bx.head_stack(x[keep], y[keep], w_train, lam_rel, classes, units_train,
                                 salt + "|oof", draws, ctx["seed"])
        ratio, conflict = _stable_ratio(p0[held], x[held], heads, temperature, alpha, b_fold)
        numerator += float((weight_eval[held] * ratio).sum())
        denominator += float(weight_eval[held].sum())
        conflict_points += int(np.count_nonzero(conflict))
    need(denominator > 0, "empty support evaluation")
    alpha_const = alpha * (numerator / denominator)

    elapsed = time.time() - started
    common.write_npz(out / "models.npz", models)
    common.write_json(out / "gates.json", dict(
        spec=spec, base_variant=base_name, lambda_rel=lam_rel, temperature=temperature,
        alpha=alpha, alpha_const=alpha_const,
        support_oof=dict(weighted_ratio=numerator / denominator,
                         alpha_const=alpha_const,
                         conflict_points=conflict_points,
                         support_points=int(len(y)),
                         folds=int(len(np.unique(folds))),
                         fold_strategy="physical_group_loo" if fold_ids is None
                         else "authorized_support_point_split"),
        modes=gates, elapsed_seconds=elapsed,
        base_fit_seal_sha256=ctx["base_seal"], support_seal_sha256=ctx["support_seal"],
        query_gt_loaded=False))
    return ["models.npz", "gates.json"], dict(
        base_variant=base_name, draws=draws, modes=list(spec["modes"]),
        alpha_const=alpha_const, elapsed_seconds=elapsed, query_gt_loaded=False)


def main(argv=None):
    parser = ctxmod.parser()
    parser.add_argument("--support-dir", required=True)
    parser.add_argument("--support-seal", required=True)
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--base-seal", required=True)
    args = parser.parse_args(argv)
    ctx = ctxmod.build(args)
    ctx.update(support_dir=args.support_dir, support_seal=args.support_seal,
               base_dir=args.base_dir, base_seal=args.base_seal)
    common = _mod("common", RAW)
    support = _mod("support", RAW)
    started = time.monotonic()
    try:
        files, extra = run(ctx, common, support)
        common.write_json(ctx["out"] / "cost.json", dict(elapsed=time.monotonic() - started, **extra))
        files = list(files) + ["cost.json"]
        common.seal_result(ctx, files, extra)
        print("stage2 fit complete modes=%d draws=%d elapsed=%.1fs" % (
            len(extra["modes"]), extra["draws"], extra["elapsed_seconds"]))
        return 0
    except BaseException as error:
        try:
            if (ctx["out"] / "seal.json").exists():
                (ctx["out"] / "seal.json").unlink()
            ctxmod.write_json(ctx["out"] / "terminal.json", dict(
                status="failed", stage="fit", error_type=type(error).__name__,
                error=str(error), traceback=traceback.format_exc()), replace=True)
        except BaseException:
            pass
        raise


if __name__ == "__main__":
    raise SystemExit(main())
