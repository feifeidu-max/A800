"""Stage predict: apply every fitted variant to the sealed D12 feature dump.

Reads the sealed fit and the sealed dump, writes one int16 hard-label row per
branch. Source and zero_increment are the first two rows so the independent
evaluator can verify the source copy without recomputation.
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


def _sealed(ctx, common, folder, expected, stage):
    need(folder is not None and expected is not None, "sealed input required")
    folder = Path(folder).resolve()
    seal = common.verify_seal(folder, expected)
    need(seal.get("stage") == stage and seal.get("key") == ctx["key"] and seal.get("seed") == ctx["seed"],
         "%s seal identity" % stage)
    need(seal.get("inputs", {}).get("checkpoint_sha256") == ctx["entry"]["checkpoint_sha256"],
         "%s checkpoint identity" % stage)
    return folder, seal


def run(ctx, common):
    out = ctx["out"]
    fit_dir, fit_seal = _sealed(ctx, common, ctx["fit_dir"], ctx["fit_seal"], "fit")
    dump_dir, dump_seal = _sealed(ctx, common, ctx["dump_dir"], ctx["dump_seal"], "dump")
    variants = common.read_json(fit_dir / "variants.json")
    names = ["source", "zero_increment"] + sorted(variants["results"])
    with np.load(str(fit_dir / "models.npz"), allow_pickle=False) as z:
        models = {k: z[k] for k in z.files}
    classes = int(ctx["entry"]["num_classes"])
    num_base = int(ctx["entry"]["num_base"])

    records = []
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
        rows = [source, source.copy()]
        for name in sorted(variants["results"]):
            entry = variants["results"][name]
            sel, final = entry["selection"], entry["final"]
            if final.get("kind") == "calibrated":
                prob = br.calibrated_prob(p0, final["tau"], final["delta"], num_base)
                rows.append(prob.argmax(1).astype(np.int16))
                continue
            if sel["alpha"] == 0 or not np.any(valid):
                rows.append(source.copy())
                continue
            pred = source.copy()
            if "matrix" in final:
                b = models[final["matrix"]]
                need(b.shape == (br.DIM, classes), "model shape")
                scores = feat[valid] @ b
            else:
                scores = br.prototype_scores(feat[valid], models[final["means"]])
            temperature = final.get("temperature_override", sel["temperature"])
            prob = br.mix(p0[valid], scores, temperature, sel["alpha"])
            pred[valid] = prob.argmax(1).astype(np.int16)
            rows.append(pred)
        pred = np.stack(rows)
        need(pred.shape == (len(names), len(ids)) and np.array_equal(pred[0], pred[1]),
             "branch stack invalid")
        (out / "predictions").mkdir(parents=True, exist_ok=True)
        common.write_npz(out / "predictions" / (scene + ".npz"),
                         dict(pred=pred.astype(np.int16, copy=False), point_id=ids))
        records.append(dict(scene=scene, points=int(len(ids)), invalid=int((~valid).sum()),
                            branch_predictions=int(pred.shape[0]),
                            sha256=common.sha(out / "predictions" / (scene + ".npz"))))
        print("predicted %s points=%d" % (scene, len(ids)), flush=True)

    common.write_json(out / "branches.json", dict(
        branches=names, variant_names=sorted(variants["results"]),
        fit_seal_sha256=ctx["fit_seal"], dump_seal_sha256=ctx["dump_seal"],
        scenes=records, query_gt_loaded=False, full_probability_saved=False))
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
        print("predict complete branches=%d scenes=%d" % (extra["branches"], extra["scenes"]))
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
