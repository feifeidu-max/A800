"""GPU stages: build an authorized support bank, or dump query features once.

Both stages use the same audited extractor as the sealed 2026-11-09 pipeline.
Dumping stores full 256-d features and source probabilities for the frozen
development scenes only, so every later readout variant runs on CPU without
touching a GPU again. Query ground truth is never read.
"""
import argparse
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

import ctx as ctxmod  # noqa: E402
import run as rawrun  # noqa: E402


def _mod(name):
    spec = importlib.util.spec_from_file_location("_ar_" + name, str(RAW / (name + ".py")))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


need = rawrun.need


def _state(ex):
    digest = ex.sha256_model()
    need(isinstance(digest, str) and len(digest) == 64, "invalid model digest")
    need(ex.model is not None and not ex.model.training
         and all(not p.requires_grad for p in ex.model.parameters()), "model must stay frozen")
    return digest


def _group_factory(io, ctx):
    return lambda scene: io.physical_group(ctx, scene)


def run_support(ctx, common, support, io, terminal):
    out = ctx["out"]
    ex, _ = rawrun._extractor(ctx)
    before = _state(ex)
    parents = [io.physical_group(ctx, scene) for scene in ctx["entry"]["query_scenes"]]
    plan = support.make_support_plan(ex, _group_factory(io, ctx), ctx["seed"], query_parents=parents)
    total = len(plan["scenes"])
    terminal.progress(0, total, None)

    def scene_done(event):
        terminal.progress(terminal.completed + 1, total, event.get("scene"))

    bank, manifest = support.build(ex, plan, _group_factory(io, ctx), ctx["seed"], on_scene=scene_done)
    need(_state(ex) == before, "source model state changed")
    common.write_npz(out / "bank.npz", bank)
    common.write_json(out / "plan.json", plan)
    common.write_json(out / "support_manifest.json", manifest)
    common.write_json(out / "identity.json", dict(
        inputs=common.input_identity(ctx), model_state_sha256=before, seed=ctx["seed"]))
    files = ["bank.npz", "plan.json", "support_manifest.json", "identity.json"]
    extra = dict(model_state_sha256=before, model_state_tensor_count=len(ex.model.state_dict()),
                 support_points=int(len(bank["label"])),
                 support_rooms=int(len(np.unique(bank["room"]))),
                 scope=ctx["scope"])
    return files, extra


def run_dump(ctx, common, op, terminal):
    out = ctx["out"]
    ex, _ = rawrun._extractor(ctx)
    state = _state(ex)
    records = []
    terminal.progress(0, len(ctx["scenes"]), None)
    for index, scene in enumerate(ctx["scenes"]):
        extracted = ex.extract_scene(scene, split="val")
        need(_state(ex) == state, "source model state changed during dump")
        ids, feat, p0 = rawrun._query_arrays(extracted, ctx["entry"]["num_classes"])
        (out / "dump").mkdir(parents=True, exist_ok=True)
        common.write_npz(out / "dump" / (scene + ".npz"),
                         dict(feat=feat.astype(np.float32, copy=False),
                              p0=p0.astype(np.float32, copy=False),
                              point_id=ids.astype(np.int64, copy=False)))
        records.append(dict(scene=scene, points=int(len(ids)),
                            feat_sha256=common.sha(out / "dump" / (scene + ".npz"))))
        terminal.progress(index + 1, len(ctx["scenes"]), scene)
        print("dumped %s points=%d" % (scene, len(ids)), flush=True)
    need(_state(ex) == state, "source model state changed after dump")
    common.write_json(out / "dump_manifest.json", dict(
        scenes=records, model_state_sha256=state, scope=ctx["scope"],
        query_gt_loaded=False, full_features_saved=True,
        note="development-scope features only; predictions are sealed separately"))
    files = ["dump_manifest.json"] + ["dump/%s.npz" % row["scene"] for row in records]
    return files, dict(model_state_sha256=state, scenes=len(records),
                       points=sum(row["points"] for row in records), scope=ctx["scope"])


def run_anchors(ctx, common, io, terminal):
    """Extract frozen-student features at selected consensus-anchor points."""
    import anchors as anc
    out = ctx["out"]
    folder = Path(ctx["support_dir"]).resolve()
    seal = common.verify_seal(folder, ctx["support_seal"])
    need(seal.get("stage") == "support" and seal.get("key") == ctx["key"], "support seal identity")
    with np.load(str(folder / "bank.npz"), allow_pickle=False) as z:
        support_rooms = np.unique(z["room"]).tolist()
    entry = ctx["entry"]
    val_parents = {io.physical_group(ctx, s) for s in entry["query_scenes"]}
    excluded = set(val_parents) | {str(r) for r in support_rooms}
    dataset = entry["dataset"]
    cap = 128 if dataset == "sc200" else 64
    plan, summary = anc.select(entry["anchor_path"], dataset, entry["num_classes"],
                               entry["num_base"], excluded, scene_cap=cap)
    common.write_json(out / "anchor_plan.json", dict(
        summary=summary, plan=[dict(scene=r["scene"], parent=r["parent"],
                                    picks={str(k): len(v[0]) for k, v in r["picks"].items()})
                               for r in plan]))
    ex, _ = rawrun._extractor(ctx)
    state = _state(ex)
    feats, labels, confs, parents, scenes, pids = [], [], [], [], [], []
    terminal.progress(0, len(plan), None)
    for index, row in enumerate(plan):
        scene = row["scene"]
        extracted = ex.extract_scene(scene, split="train")
        need(_state(ex) == state, "source model state changed during anchor extraction")
        feat = np.asarray(extracted["feat"])
        with np.load(anc.scene_files(entry["anchor_path"])[scene], allow_pickle=False) as z:
            n_anchor = int(z["anchor"].size)
        need(len(feat) == n_anchor, "anchor array length differs from extracted train point axis: " + scene)
        for cls, (rows, conf) in row["picks"].items():
            feats.append(feat[rows])
            labels.append(np.full(len(rows), cls, dtype=np.int16))
            confs.append(conf.astype(np.float16))
            parents.append(np.full(len(rows), row["parent"]))
            scenes.append(np.full(len(rows), scene))
            pids.append(rows.astype(np.int64))
        terminal.progress(index + 1, len(plan), scene)
        print("anchors %s points=%d" % (scene, sum(len(v[0]) for v in row["picks"].values())), flush=True)
    need(_state(ex) == state, "source model state changed after anchor extraction")
    if not feats:
        raise ValueError("no anchor points selected")
    bank = dict(feat=np.concatenate(feats).astype(np.float32, copy=False),
                label=np.concatenate(labels), conf=np.concatenate(confs),
                parent=np.concatenate(parents), scene=np.concatenate(scenes),
                point_id=np.concatenate(pids))
    common.write_npz(out / "anchor_bank.npz", bank)
    common.write_json(out / "anchor_identity.json", dict(
        model_state_sha256=state, support_seal_sha256=ctx["support_seal"],
        anchor_dir=entry["anchor_path"], points=int(len(bank["label"])),
        parents=int(len(np.unique(bank["parent"]))),
        classes=int(len(np.unique(bank["label"])))))
    files = ["anchor_plan.json", "anchor_bank.npz", "anchor_identity.json"]
    return files, dict(points=int(len(bank["label"])), scenes=len(plan),
                       coverage=summary["coverage_by_class"], model_state_sha256=state)


def main(argv=None):
    parser = ctxmod.parser()
    parser.add_argument("--support-dir")
    parser.add_argument("--support-seal")
    args = parser.parse_args(argv)
    ctx = ctxmod.build(args)
    ctx.update(support_dir=args.support_dir, support_seal=args.support_seal)
    common = _mod("common")
    terminal = rawrun.Terminal(ctx)
    started = time.monotonic()
    try:
        runtime = _mod("runtime")
        import torch
        need(ctx["stage"] in ("support", "dump", "anchors"), "wrong module for stage")
        with runtime.runtime_scope(torch, terminal, physical_gpu=ctx["physical_gpu"]):
            io = _mod("source_io")
            op = _mod("operators")
            support = _mod("support")
            if ctx["stage"] == "support":
                files, extra = run_support(ctx, common, support, io, terminal)
            elif ctx["stage"] == "anchors":
                files, extra = run_anchors(ctx, common, io, terminal)
            else:
                files, extra = run_dump(ctx, common, op, terminal)
        need(not terminal.secondary, "runtime restoration failure")
        common.write_json(ctx["out"] / "runtime.json", terminal.runtime)
        common.write_json(ctx["out"] / "cost.json",
                          dict(terminal.cost, elapsed=time.monotonic() - started))
        files = list(files) + ["runtime.json", "cost.json"]
        common.seal_result(ctx, files, extra)
        print("stage=%s complete" % ctx["stage"], flush=True)
        return 0
    except BaseException as error:
        try:
            if (ctx["out"] / "seal.json").exists():
                (ctx["out"] / "seal.json").unlink()
            ctxmod.write_json(ctx["out"] / "terminal.json", dict(
                status="failed", stage=ctx["stage"], error_type=type(error).__name__,
                error=str(error), traceback=traceback.format_exc()), replace=True)
        except BaseException:
            pass
        raise


if __name__ == "__main__":
    raise SystemExit(main())
