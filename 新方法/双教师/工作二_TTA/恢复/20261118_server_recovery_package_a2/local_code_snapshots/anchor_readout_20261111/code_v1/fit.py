"""CPU stage: fit every declared readout variant on one sealed support bank.

Variant types
  ridge         weighted ridge on authorized support only
  prototype     class means under the same evidence rule
  anchor_mix    consensus anchors added as extra weighted supervision (control)
  anchor_struct consensus anchors shape only the ridge penalty

Selection always uses support out-of-fold scores. A positive alpha refits the
readout once on the full support. Anchors never enter the selection likelihood as
ground truth.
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
BUNDLE = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_raw_four_settings_20261109/bundle_v1")
RAW = BUNDLE / "scannetpp_raw"
for path in (str(HERE), str(RAW), str(BUNDLE)):
    if path not in sys.path:
        sys.path.insert(0, path)

import branches as br  # noqa: E402
import ctx as ctxmod  # noqa: E402

need = ctxmod.need


def _mod(name):
    spec = importlib.util.spec_from_file_location("_ar2_" + name, str(RAW / (name + ".py")))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_npz(folder, seal, name, keys):
    need(name in seal["files"], "support seal lacks " + name)
    with np.load(str(Path(folder) / name), allow_pickle=False) as z:
        need(set(z.files) == set(keys), name + " schema")
        return {key: z[key] for key in z.files}


def _alphas(name):
    need(name in ("A13", "A22"), "unknown alpha grid")
    return br.A13 if name == "A13" else br.A22


def _prototype_oof(x, y, g, classes, kind, folds):
    scores = np.empty((len(x), classes), dtype=np.float64)
    for fold in np.unique(folds):
        keep = folds != fold
        means = br.prototype_bank(x[keep], y[keep], g[keep], classes, kind)
        held = np.flatnonzero(~keep)
        scores[held] = br.prototype_scores(x[held], means)
    return scores


def run(ctx, common, support, spec_name):
    out = ctx["out"]
    folder, seal = _verify_support(ctx, common)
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

    spec_path = ROOT / "plans_v1" / spec_name
    bind_spec(ctx, spec_path)
    spec = ctxmod.read_json(spec_path)
    need(isinstance(spec, dict) and spec.get("schema_version") == 1, "variant spec")
    eval_kind = spec.get("eval_weight_rule", "class_room")
    need(eval_kind == "class_room", "evaluation weights must stay class_room")

    anchor = None
    if any(v["type"].startswith("anchor_") for v in spec["variants"]):
        anchor = _load_anchors(ctx, common)

    results, models = {}, {}
    started = time.time()
    for variant in spec["variants"]:
        name, kind, rule = variant["name"], variant["type"], variant["weight"]
        alphas = _alphas(variant["alphas"])
        need(name not in results, "duplicate variant name")

        if kind == "prototype":
            scores = _prototype_oof(x, y, g, classes, rule, folds)
            by_system = {("proto", lam): scores.copy() for lam in br.LAMBDAS}
            sel = br.select_multi(p0, by_system, y, g, classes, alphas, eval_kind)
            models["means_" + name] = br.prototype_bank(x, y, g, classes, rule)
            final = dict(kind="prototype", means="means_" + name)

        elif kind == "ridge":
            fit = br.oof(x, y, g, classes, rule, folds)
            by_system = {("ridge", lam): fit["scores"][lam] for lam in br.LAMBDAS}
            sel = br.select_multi(p0, by_system, y, g, classes, alphas, eval_kind)
            final = dict(kind="ridge", lambda_abs=None, residual=None)
            if sel["alpha"] > 0:
                gram, rhs, trace = br.system(x, y, g, classes, rule)
                b, lam_abs, residual = br.solve(gram, rhs, trace, sel["lambda_rel"])
                models["B_" + name] = b
                final.update(lambda_abs=lam_abs, residual=residual, matrix="B_" + name)

        elif kind == "anchor_mix":
            betas = tuple(float(b) for b in variant["betas"])
            fit = br.oof_anchor_mix(x, y, g, classes, rule, folds,
                                    anchor["feat"], anchor["label"], anchor["parent"],
                                    anchor["conf"], betas=betas)
            sel = br.select_multi(p0, fit["scores"], y, g, classes, alphas, eval_kind)
            final = dict(kind="anchor_mix", betas=list(betas), lambda_abs=None, residual=None)
            if sel["alpha"] > 0:
                beta = float(sel["system"][1:])
                s_gram, s_rhs, _ = br.system(x, y, g, classes, rule)
                a_gram, a_rhs = br.anchor_system(anchor["feat"], anchor["label"],
                                                 anchor["parent"], anchor["conf"], classes)
                gram = (1.0 - beta) * s_gram + beta * a_gram
                rhs = (1.0 - beta) * s_rhs + beta * a_rhs
                b, lam_abs, residual = br.solve(gram, rhs, float(np.trace(gram)), sel["lambda_rel"])
                models["B_" + name] = b
                final.update(beta=beta, lambda_abs=lam_abs, residual=residual, matrix="B_" + name)

        elif kind == "anchor_struct":
            etas = tuple(float(e) for e in variant["etas"])
            matrix, used = br.structure_matrix(anchor["feat"], anchor["label"],
                                               anchor["parent"], anchor["conf"], classes)
            by_system, penalties = {}, {}
            for eta in etas:
                penalty, ok = br.structure_penalty(matrix, eta, br.DIM)
                need(ok, "structure matrix has zero trace")
                penalties["e%.3f" % eta] = dict(used_classes=used, eta=eta)
                fit = br.oof(x, y, g, classes, rule, folds, penalty=penalty)
                for lam in br.LAMBDAS:
                    by_system[("e%.3f" % eta, lam)] = fit["scores"][lam]
            sel = br.select_multi(p0, by_system, y, g, classes, alphas, eval_kind)
            final = dict(kind="anchor_struct", etas=list(etas),
                         used_classes=used, penalties=penalties,
                         lambda_abs=None, residual=None)
            if sel["alpha"] > 0:
                eta = float(sel["system"][1:])
                penalty, _ = br.structure_penalty(matrix, eta, br.DIM)
                gram, rhs, trace = br.system(x, y, g, classes, rule)
                b, lam_abs, residual = br.solve(gram, rhs, trace, sel["lambda_rel"], penalty)
                models["B_" + name] = b
                final.update(eta=eta, lambda_abs=lam_abs, residual=residual, matrix="B_" + name)
        else:
            raise ValueError("unknown variant type: " + str(kind))

        results[name] = dict(variant=variant, selection=sel, final=final)

    elapsed = time.time() - started
    common.write_json(out / "variants.json", dict(
        support_seal_sha256=ctx["support_seal"], spec_name=spec_name, spec=spec,
        results=results, fold_count=int(len(np.unique(folds))),
        fold_strategy="physical_group_loo" if fold_ids is None else "authorized_support_point_split",
        support_points=int(len(y)), support_rooms=int(len(np.unique(g))),
        anchor=dict(points=int(len(anchor["label"])), classes=int(len(np.unique(anchor["label"]))),
                    parents=int(len(np.unique(anchor["parent"])))) if anchor else None,
        elapsed_seconds=elapsed, query_gt_loaded=False))
    common.write_npz(out / "models.npz", models)
    return ["variants.json", "models.npz"], dict(
        support_seal_sha256=ctx["support_seal"], variants=len(results),
        elapsed_seconds=elapsed, query_gt_loaded=False)


def bind_spec(ctx, path):
    manifest = ctxmod.read_json(ROOT / "plans_v1" / "manifest.json")
    key = "variants_stage1_sha256" if "stage1" in path.name else "variants_stage2_sha256"
    need(key in manifest, "manifest lacks " + key)
    ctxmod.bind(path, manifest[key])


def _load_anchors(ctx, common):
    need(ctx.get("anchor_dir") and ctx.get("anchor_seal"), "anchor bank seal required")
    folder = Path(ctx["anchor_dir"]).resolve()
    seal = common.verify_seal(folder, ctx["anchor_seal"])
    need(seal.get("stage") == "anchors" and seal.get("key") == ctx["key"], "anchor seal identity")
    need(seal.get("inputs", {}).get("checkpoint_sha256") == ctx["entry"]["checkpoint_sha256"],
         "anchor checkpoint identity")
    data = _load_npz(folder, seal, "anchor_bank.npz",
                     {"feat", "label", "conf", "parent", "scene", "point_id"})
    return dict(feat=np.asarray(data["feat"], dtype=np.float64),
                label=np.asarray(data["label"], dtype=np.int64),
                parent=np.asarray(data["parent"]), conf=np.asarray(data["conf"], dtype=np.float64))


def _verify_support(ctx, common):
    need(ctx.get("support_dir") and ctx.get("support_seal"), "support dir and seal required")
    folder = Path(ctx["support_dir"]).resolve()
    seal = common.verify_seal(folder, ctx["support_seal"])
    need(seal.get("stage") == "support" and seal.get("key") == ctx["key"], "support seal identity")
    need(seal.get("inputs", {}).get("checkpoint_sha256") == ctx["entry"]["checkpoint_sha256"],
         "support checkpoint identity")
    return folder, seal


def main(argv=None):
    parser = ctxmod.parser()
    parser.add_argument("--support-dir")
    parser.add_argument("--support-seal")
    parser.add_argument("--anchor-dir")
    parser.add_argument("--anchor-seal")
    parser.add_argument("--spec", default="variants_stage1.json")
    args = parser.parse_args(argv)
    ctx = ctxmod.build(args)
    ctx.update(support_dir=args.support_dir, support_seal=args.support_seal,
               anchor_dir=args.anchor_dir, anchor_seal=args.anchor_seal)
    common = _mod("common")
    support = _mod("support")
    started = time.monotonic()
    try:
        files, extra = run(ctx, common, support, args.spec)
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
