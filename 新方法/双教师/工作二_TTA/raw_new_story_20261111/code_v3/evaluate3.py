"""Stage 2 evaluate: independent evaluation of the gate and its controls.

Prediction seals are verified first; query GT is read afterwards and is never
reused for fitting or selection.
"""
import importlib.util
import io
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

import ctx3 as ctxmod  # noqa: E402

need = ctxmod.need


def _mod(name, base):
    spec = importlib.util.spec_from_file_location("_dr3_" + name, str(base / (name + ".py")))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _feature_io(dataset):
    if dataset == "sc200":
        return _mod("feature_io", BUNDLE / "joint_inference")
    return _mod("feature_io", RAW)


def _sealed(ctx, common, folder, expected):
    need(folder is not None and expected is not None, "sealed predictions required")
    folder = Path(folder).resolve()
    seal = common.verify_seal(folder, expected)
    need(seal.get("stage") == "predict" and seal.get("key") == ctx["key"], "prediction seal identity")
    return folder, seal


def confusion(target, pred, classes):
    target = np.asarray(target)
    pred = np.asarray(pred)
    need(target.shape == pred.shape and np.all((target >= -1) & (target < classes))
         and np.all((pred >= 0) & (pred < classes)), "invalid target/prediction")
    valid = target >= 0
    flat = target[valid].astype(np.int64) * classes + pred[valid].astype(np.int64)
    return np.bincount(flat, minlength=classes * classes).reshape(classes, classes).astype(np.int64)


def summarize(matrix, num_base=12):
    cm = np.asarray(matrix)
    tp = np.diag(cm).astype(np.float64)
    union = cm.sum(axis=0, dtype=np.float64) + cm.sum(axis=1, dtype=np.float64) - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union != 0)
    base, novel = float(iou[:num_base].mean() * 100), float(iou[num_base:].mean() * 100)
    hm = 2 * base * novel / (base + novel) if base + novel else 0.0
    total = float(cm.sum(dtype=np.float64))
    return dict(base_iou=base, novel_iou=novel, hm=hm,
                accuracy=float(tp.sum() / total * 100) if total else 0.0,
                miou=float(iou.mean() * 100), class_iou=(iou * 100).tolist())


def run(ctx, common):
    out = ctx["out"]
    pred_dir, pred_seal = _sealed(ctx, common, ctx["pred_dir"], ctx["pred_seal"])
    branch_table = common.read_json(pred_dir / "branches.json")
    names = list(branch_table["branches"])
    classes = int(ctx["entry"]["num_classes"])
    num_base = int(ctx["entry"]["num_base"])
    fio = _feature_io(ctx["entry"]["dataset"])
    label_name = "segment200.npy" if ctx["entry"]["dataset"] == "sc200" else "segment.npy"

    matrices = np.zeros((len(names), classes, classes), dtype=np.int64)
    count_source_ok = np.zeros((len(names), classes), dtype=np.int64)
    count_branch_ok = np.zeros((len(names), classes), dtype=np.int64)
    fixed = np.zeros(len(names), dtype=np.int64)
    broken = np.zeros(len(names), dtype=np.int64)
    changed = np.zeros(len(names), dtype=np.int64)
    identities = {}
    for scene in ctx["scenes"]:
        rel = "predictions/" + scene + ".npz"
        need(rel in pred_seal["files"], "sealed prediction missing: " + scene)
        path = pred_dir / rel
        raw_bytes = path.read_bytes()
        need(common.sha(path) == pred_seal["files"][rel], "prediction changed after seal")
        with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as z:
            pred = np.asarray(z["pred"])
            ids = np.asarray(z["point_id"])
        need(pred.dtype == np.int16 and pred.shape[0] == len(names)
             and np.array_equal(ids, np.arange(len(ids), dtype=np.int64)), "prediction array invalid")
        gt_path = Path(ctx["entry"]["data_root"]) / "val" / scene / label_name
        labels = fio.mask_raw_labels(np.load(io.BytesIO(gt_path.read_bytes()), allow_pickle=False),
                                     range(classes), fio.RAW_CLASS_IDS)
        need(len(labels) == len(ids), "GT/prediction point count differs")
        identities[scene] = dict(path=str(gt_path.resolve()), sha256=common.sha(gt_path),
                                 raw_points=int(len(labels)),
                                 evaluated_points=int(np.count_nonzero(labels >= 0)))
        valid = labels >= 0
        truth = labels[valid]
        source = pred[0][valid]
        source_ok = source == truth
        for index, name in enumerate(names):
            matrices[index] += confusion(labels, pred[index], classes)
            branch = pred[index][valid]
            branch_ok = branch == truth
            count_source_ok[index] += np.bincount(truth[source_ok], minlength=classes)
            count_branch_ok[index] += np.bincount(truth[branch_ok], minlength=classes)
            changed[index] += int(np.count_nonzero(branch != source))
            fixed[index] += int(np.count_nonzero((~source_ok) & branch_ok))
            broken[index] += int(np.count_nonzero(source_ok & (~branch_ok)))

    results = {name: summarize(matrices[index], num_base) for index, name in enumerate(names)}
    source = results["source"]
    extra = {}
    for index, name in enumerate(names):
        extra[name] = dict(delta_hm=results[name]["hm"] - source["hm"],
                           delta_base=results[name]["base_iou"] - source["base_iou"],
                           delta_novel=results[name]["novel_iou"] - source["novel_iou"],
                           changed=int(changed[index]), fixed=int(fixed[index]),
                           broken=int(broken[index]),
                           net=int(fixed[index] - broken[index]),
                           class_source_correct=[int(v) for v in count_source_ok[index]],
                           class_branch_correct=[int(v) for v in count_branch_ok[index]])
    common.write_json(out / "metrics.json", dict(
        branches=names, results=results, deltas_vs_source=extra,
        policy=dict(pooled_confusion=True, union_zero_iou=0, num_base=num_base,
                    note="single inference RNG; equal weight across RNGs is applied later"),
        stability=branch_table.get("stability_by_scene"),
        gate_parameters=dict(temperature=branch_table.get("temperature"),
                             alpha=branch_table.get("alpha"),
                             alpha_const=branch_table.get("alpha_const")),
        gt_identity=identities, prediction_seal_sha256=ctx["pred_seal"], query_gt_loaded=True))
    np.savez_compressed(str(out / "confusion.npz"), matrices=matrices,
                        branches=np.asarray(names))
    files = ["metrics.json", "confusion.npz"]
    return files, dict(branches=len(names), scenes=len(ctx["scenes"]),
                       prediction_seal_sha256=ctx["pred_seal"])


def main(argv=None):
    parser = ctxmod.parser()
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--pred-seal", required=True)
    args = parser.parse_args(argv)
    ctx = ctxmod.build(args)
    ctx.update(pred_dir=args.pred_dir, pred_seal=args.pred_seal)
    common = _mod("common", RAW)
    started = time.monotonic()
    try:
        files, extra = run(ctx, common)
        common.write_json(ctx["out"] / "cost.json", dict(elapsed=time.monotonic() - started, **extra))
        files = list(files) + ["cost.json"]
        common.seal_result(ctx, files, extra)
        print("stage2 evaluate complete branches=%d scenes=%d" % (extra["branches"], extra["scenes"]))
        return 0
    except BaseException as error:
        try:
            if (ctx["out"] / "seal.json").exists():
                (ctx["out"] / "seal.json").unlink()
            ctxmod.write_json(ctx["out"] / "terminal.json", dict(
                status="failed", stage="evaluate", error_type=type(error).__name__,
                error=str(error), traceback=traceback.format_exc()), replace=True)
        except BaseException:
            pass
        raise


if __name__ == "__main__":
    raise SystemExit(main())
