"""Stage fit: fit every declared readout variant on one sealed support bank.

Only support rows are used. Selection always uses support out-of-fold scores; a
positive alpha refits the readout once on the full support. Query labels are never
touched, and no query feature is read here.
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
BUNDLE = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/"
              "work2_raw_four_settings_20261109/bundle_v1")
RAW = BUNDLE / "scannetpp_raw"
for path in (str(HERE), str(RAW)):
    if path not in sys.path:
        sys.path.insert(0, path)

import branches2 as br  # noqa: E402
import ctx2 as ctxmod  # noqa: E402

need = ctxmod.need


def _mod(name, base):
    spec = importlib.util.spec_from_file_location("_dr_" + name, str(base / (name + ".py")))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_npz(folder, seal, name, keys):
    need(name in seal["files"], "support seal lacks " + name)
    with np.load(str(Path(folder) / name), allow_pickle=False) as z:
        need(set(z.files) == set(keys), name + " schema")
        return {key: z[key] for key in z.files}


def _prototype_oof(x, y, g, classes, kind, folds):
    scores = np.empty((len(x), classes), dtype=np.float64)
    for fold in np.unique(folds):
        keep = folds != fold
        means = br.prototype_bank(x[keep], y[keep], g[keep], classes, kind)
        held = np.flatnonzero(~keep)
        scores[held] = br.prototype_scores(x[held], means)
    return scores


def run(ctx, common, support):
    out = ctx["out"]
    need(ctx.get("support_dir") and ctx.get("support_seal"), "support dir and seal required")
    folder = Path(ctx["support_dir"]).resolve()
    seal = common.verify_seal(folder, ctx["support_seal"])
    need(seal.get("stage") == "support" and seal.get("key") == ctx["key"], "support seal identity")
    need(seal.get("inputs", {}).get("checkpoint_sha256") == ctx["entry"]["checkpoint_sha256"],
         "support checkpoint identity")
    bank = _load_npz(folder, seal, "bank.npz",
                     {"scene", "point_id", "coord", "feat", "label", "room", "p0"})
    x = np.asarray(bank["feat"], dtype=np.float64)
    y = np.asarray(bank["label"], dtype=np.int64)
    g = np.asarray(bank["room"])
    classes = int(ctx["entry"]["num_classes"])
    need(x.shape[1] == br.DIM, "feature dimension")
    fold_ids = support.make_fold_ids(bank, ctx["entry"]["shot"])
    folds = np.asarray(g) if fold_ids is None else np.asarray(fold_ids)
    p0 = np.asarray(bank["p0"], dtype=np.float64)
    need(p0.shape == (len(y), classes), "support probability shape")

    spec = ctxmod.read_json(ROOT / "plans_v2" / ctxmod.SPEC)
    need(isinstance(spec, dict) and spec.get("schema_version") == 1, "variant spec")
    need(spec.get("eval_weight_rule") == "class_room", "declared evaluation weight changed")
    num_base = int(ctx["entry"]["num_base"])

    results, models = {}, {}
    started = time.time()
    for variant in spec["variants"]:
        name, kind = variant["name"], variant["type"]
        need(name not in results, "duplicate variant name")
        sel_kind = variant.get("select", "class_room")
        need(sel_kind in ("class_room", "uniform"), "unknown selection weight")

        if kind == "prototype":
            rule = variant["weight"]
            alphas = br.GRIDS[variant["alphas"]]
            scores = _prototype_oof(x, y, g, classes, rule, folds)
            by_system = {("proto", lam): scores.copy() for lam in br.LAMBDAS}
            sel = br.select_multi(p0, by_system, y, g, classes, alphas, sel_kind)
            models["means_" + name] = br.prototype_bank(x, y, g, classes, rule)
            final = dict(kind="prototype", means="means_" + name, weight=rule)

        elif kind == "ridge":
            rule = variant["weight"]
            alphas = br.GRIDS[variant["alphas"]]
            fit = br.oof(x, y, g, classes, rule, folds)
            by_system = {("ridge", lam): fit["scores"][lam] for lam in br.LAMBDAS}
            sel = br.select_multi(p0, by_system, y, g, classes, alphas, sel_kind)
            final = dict(kind="ridge", weight=rule, lambda_abs=None, residual=None,
                         fold_count=int(len(np.unique(folds))),
                         fold_strategy=fit["fold_strategy"])
            if sel["alpha"] > 0:
                gram, rhs, trace = br.system(x, y, g, classes, rule)
                b, lam_abs, residual = br.solve(gram, rhs, trace, sel["lambda_rel"])
                models["B_" + name] = b
                final.update(lambda_abs=lam_abs, residual=residual, matrix="B_" + name)

        elif kind == "calibrated":
            sel = br.select_calibrated(p0, y, g, classes, num_base,
                                       tuple(float(t) for t in variant["taus"]),
                                       tuple(float(d) for d in variant["deltas"]), sel_kind)
            final = dict(kind="calibrated", num_base=num_base,
                         tau=sel["tau"], delta=sel["delta"])

        else:
            raise ValueError("unknown variant type: " + str(kind))
        results[name] = dict(variant=variant, selection=sel, final=final)

    derived = []
    for item in spec.get("derived", []):
        source = results[item["from"]]
        if source["selection"]["alpha"] <= 0 or "matrix" not in source["final"]:
            derived.append(dict(name=item["name"], status="identical_to_source",
                                from_variant=item["from"]))
            continue
        final = dict(source["final"])
        final["temperature_override"] = float(item["temperature"])
        final["derived_from"] = item["from"]
        results[item["name"]] = dict(variant=dict(type="derived", **{
            k: v for k, v in item.items() if k != "name"}),
            selection=dict(source["selection"]), final=final)
        derived.append(dict(name=item["name"], status="derived", from_variant=item["from"]))

    elapsed = time.time() - started
    common.write_json(out / "variants.json", dict(
        support_seal_sha256=ctx["support_seal"], spec_name=ctxmod.SPEC, spec=spec,
        results=results, derived=derived,
        fold_count=int(len(np.unique(folds))),
        fold_strategy="physical_group_loo" if fold_ids is None else "authorized_support_point_split",
        support_points=int(len(y)), support_rooms=int(len(np.unique(g))),
        num_base=num_base, num_classes=classes,
        elapsed_seconds=elapsed, query_gt_loaded=False))
    common.write_npz(out / "models.npz", models)
    return ["variants.json", "models.npz"], dict(
        support_seal_sha256=ctx["support_seal"], variants=len(results),
        elapsed_seconds=elapsed, query_gt_loaded=False)


def main(argv=None):
    parser = ctxmod.parser()
    parser.add_argument("--support-dir", required=True)
    parser.add_argument("--support-seal", required=True)
    args = parser.parse_args(argv)
    ctx = ctxmod.build(args)
    ctx.update(support_dir=args.support_dir, support_seal=args.support_seal)
    common = _mod("common", RAW)
    support = _mod("support", RAW)
    started = time.monotonic()
    try:
        files, extra = run(ctx, common, support)
        common.write_json(ctx["out"] / "cost.json", dict(elapsed=time.monotonic() - started, **extra))
        files = list(files) + ["cost.json"]
        common.seal_result(ctx, files, extra)
        print("fit complete variants=%d elapsed=%.1fs" % (extra["variants"], extra["elapsed_seconds"]))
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
