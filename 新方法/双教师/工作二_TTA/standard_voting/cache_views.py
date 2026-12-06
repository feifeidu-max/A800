#!/usr/bin/env python3
"""Cache two independent, label-free development views from the frozen source.

This is two *additional* forwards, not a formal two-source-seed evaluation.
The existing 20261106 source cache is neither opened nor regenerated here.
"""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import traceback

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "4"
sys.dont_write_bytecode = True
import numpy as np

ROOT = Path("/duqifei/duqifei/fewshot/HOP3D")
EXTRACTOR = ROOT / "dual_teacher_v4/work2_joint_20261106/code/feature_io.py"
CONFIG = ROOT / "dual_teacher_v4/work2/cfg_regis1.py"
CHECKPOINT = Path("/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth")
HELPER = ROOT / "dual_teacher_v4/work2_native_semantics_20261107/code/cache_source.py"
PLAN_SHA = "fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a"
EXTRACTOR_SHA = "1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360"
CONFIG_SHA = "4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2"
CHECKPOINT_SHA = "9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65"
MODEL_SHA = "a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b"
HELPER_SHA = "59a23039291654b3b1987eea60c7282b5986bd816cbe3404a68b394f0b7bec21"
REGISTRATION_SHA = "b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945"
BANK_MANIFEST_SHA = "ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42"
SOURCE_SHA = {
    "pointcept/datasets/scannet.py": "22e0866f25174b5c9fea75fcb62c97911ced16a4369c70d8956f1c5165387934",
    "pointcept/datasets/defaults.py": "8fa1174d41d00960496f7087718557e73f77acb28719ce257a2b581fb51a76f3",
    "pointcept/datasets/transform.py": "96102149811374dd7420c2d588d25aa5f4da9269605d627f1cb3f9bbbfb362f7",
    "pointcept/datasets/utils.py": "5b28af152dd072088162583902ba7594611c6e4ca8fe277728787e76379cae6e",
    "pointcept/models/default.py": "1e3b44e4ffc9404e02cccd5999584ebac2997bd7e8a3574a48488d64fb90128b",
    "pointcept/engines/test.py": "7fd9f152a3e272a04bbc8052bcddeda13bd6655802148ae8028538e7c8a71084",
    "pointcept/datasets/preprocessing/scannet/meta_data/scannet200_constants.py": "868ee0946d7aa382526d858fe89377a567da2761518bfffa9194d0253187f362",
}
SCENES, PLAN_SEED, SEED, WALL = 12, 20261106, 20261107, 1800
GEOMETRY = ("coord", "color", "normal")
VIEWS = (("repeat0", 0), ("rotate90", 0.5))


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value, exclusive=False):
    path = Path(path)
    target = path if exclusive else path.with_name(path.name + ".tmp")
    with target.open("x" if exclusive else "w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    if not exclusive:
        os.replace(target, path)
    return sha(path)


def bind(path, expected):
    actual = sha(path)
    require(actual == expected, "input SHA mismatch: " + str(path))
    return actual


def module_at(path, digest, name):
    bind(path, digest)
    spec = importlib.util.spec_from_file_location(name, str(path))
    require(spec is not None and spec.loader is not None, "cannot load fixed source module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validate_plan(plan):
    require(plan.get("schema_version") == 1 and plan.get("partition") == "validation_development"
            and plan.get("split") == "val" and plan.get("source_seed") == PLAN_SEED
            and plan.get("num_classes") == 57 and plan.get("num_base") == 12
            and plan.get("bank_manifest_sha256") == BANK_MANIFEST_SHA
            and plan.get("excluded_support_room_count") == 191, "fixed plan identity mismatch")
    require(plan.get("labels_read") is False and plan.get("selection_used_labels") is False
            and plan.get("selection_used_predictions") is False, "plan selection boundary mismatch")
    scenes = plan.get("scenes")
    require(isinstance(scenes, list) and len(scenes) == SCENES, "fixed plan needs twelve scenes")
    names, rooms = [], []
    for item in scenes:
        scene = item.get("scene", "")
        require(re.fullmatch(r"scene\d{4}_\d{2}", scene) is not None, "invalid scene identity")
        require(item.get("physical_room") == scene[:9], "physical-room mismatch")
        geometry = item.get("geometry", {})
        require(set(geometry) == set(GEOMETRY), "plan must contain only three geometry assets")
        for key in GEOMETRY:
            entry = geometry[key]
            expected_path = Path(plan["data_root"]) / "val" / scene / (key + ".npy")
            require(Path(entry["path"]) == expected_path and re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]),
                    "plan geometry path or SHA invalid")
        names.append(scene)
        rooms.append(scene[:9])
    require(names == sorted(names) and len(set(names)) == len(set(rooms)) == SCENES,
            "scenes must be sorted with unique physical rooms")
    require(not (set(rooms) & set(plan.get("excluded_locked_rooms", []))), "locked room in plan")
    return scenes


def scene_seed(scene):
    return int(json_sha([SEED, "val", scene])[:8], 16)


@contextmanager
def one_view(dataset, compose_type, angle):
    """Temporarily replace the instance list, never its config or source module."""
    require(angle in (0, 0.5), "unsupported view angle")
    original = dataset.aug_transform
    require(isinstance(original, list) and len(original) == 1, "expected one original Compose")
    recipe = [dict(type="RandomRotateTargetAngle", angle=[angle], axis="z", center=[0, 0, 0], p=1)]
    replacement = compose_type(recipe)
    require(replacement.cfg == recipe and len(replacement.transforms) == 1
            and type(replacement.transforms[0]).__name__ == "RandomRotateTargetAngle",
            "unexpected official rotation construction")
    try:
        dataset.aug_transform = [replacement]
        yield
    finally:
        dataset.aug_transform = original


def validate_scene(extracted, raw_coord, scene):
    require(set(extracted) == {"point_id", "coord", "feat", "prob", "timings", "checks"},
            "extractor returned unexpected fields")
    ids, coord, feat, prob = (extracted[k] for k in ("point_id", "coord", "feat", "prob"))
    raw_coord = np.asarray(raw_coord)
    n = len(raw_coord)
    require(raw_coord.dtype == np.float32 and raw_coord.shape == (n, 3)
            and n > 0 and np.isfinite(raw_coord).all(), "raw coord invalid or not float32")
    require(ids.dtype == np.int64 and np.array_equal(ids, np.arange(n, dtype=np.int64)), "point IDs not raw axis")
    require(coord.dtype == np.float32 and coord.shape == (n, 3) and coord.tobytes() == raw_coord.tobytes(),
            "coord not bitwise identical to original float32 geometry")
    require(feat.dtype == np.float32 and feat.shape == (n, 256) and np.isfinite(feat).all(), "invalid source feature")
    require(prob.dtype == np.float32 and prob.shape == (n, 57) and np.isfinite(prob).all()
            and np.all((prob >= 0) & (prob <= 1)) and np.allclose(prob.sum(1), 1, rtol=0, atol=1e-5),
            "invalid source probability")
    checks = extracted["checks"]
    require(checks.get("same_forward") is True and checks.get("query_gt_loaded") is False
            and checks.get("point_id_is_raw_row") is True and checks.get("amp") is False
            and checks.get("scene_seed") == scene_seed(scene) and checks.get("raw_points") == n
            and checks.get("original_mapping") in ("inverse", "identity")
            and checks.get("min_point_visits", 0) >= 1
            and checks.get("max_point_visits", 0) >= checks["min_point_visits"], "source scene contract mismatch")
    require(extracted["timings"].get("fragments", 0) > 0, "missing fragment count")
    return ids, prob


def imported_source_paths(modules):
    loaded = {}
    for name, mod in modules:
        if name == "pointcept" or name.startswith("pointcept."):
            origin = getattr(mod, "__file__", None)
            if origin is not None:
                path = Path(origin).resolve()
                require(ROOT.resolve() in path.parents, "pointcept import escaped fixed checkout")
                loaded[name] = str(path)
            else:
                paths = [Path(path).resolve() for path in getattr(mod, "__path__", [])]
                require(paths and all(ROOT.resolve() in path.parents for path in paths),
                        "pointcept namespace escaped fixed checkout or has no origin")
                loaded[name] = dict(namespace_paths=[str(path) for path in paths])
    return loaded


def load_source(args):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "7", "worker requires only physical GPU7")
    require(not any(n == "pcseg" or n.startswith("pcseg.") or n == "softgroup_ops"
                    or n == "clip_tokenizer" or n.startswith("pointcept") for n in sys.modules),
            "fresh source process required")
    require(Path(args.extractor).resolve() == EXTRACTOR.resolve() and Path(args.config).resolve() == CONFIG.resolve()
            and Path(args.checkpoint).resolve() == CHECKPOINT.resolve(), "source paths must match fixed source")
    helper = module_at(HELPER, HELPER_SHA, "_standard_voting_source_helper")
    io = module_at(args.extractor, EXTRACTOR_SHA, "_standard_voting_frozen_source_io")
    extractor = io.FrozenExtractor(args.config, args.checkpoint, device="cuda:0", seed=SEED)
    require(extractor.root.resolve() == ROOT.resolve() and extractor.config_sha256 == CONFIG_SHA
            and extractor.checkpoint_sha256 == CHECKPOINT_SHA and extractor.support_manifest["sha256"] == REGISTRATION_SHA,
            "source config/checkpoint/registration mismatch")
    require(extractor.source_sha256 == SOURCE_SHA and extractor.class_names == list(io.CLASS_NAMES)
            and extractor.num_classes == 57 and extractor.num_base == 12 and extractor.shot == 5 and extractor.regis == 1,
            "source code/class-space mismatch")
    import torch
    torch.set_num_threads(4)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "exactly one visible GPU7 required")
    torch.cuda.set_device(0)
    initial = helper.state_snapshot(torch)
    require(extractor.sha256_model() == MODEL_SHA and helper.state_snapshot(torch) == initial,
            "source model or construction RNG/backend differs")
    from pointcept.datasets.transform import Compose
    loaded = imported_source_paths(list(sys.modules.items()))
    runtime = dict(python=sys.version, executable=sys.executable, numpy=np.__version__, torch=torch.__version__,
                   cuda=torch.version.cuda, module_paths=loaded, model_state_sha256=MODEL_SHA,
                   rng_backend_initial=initial, source_seed=SEED, plan_source_seed=PLAN_SEED,
                   scene_seed_rule="sha256(canonical JSON [20261107,val,scene]) first eight hex digits",
                   labels_read=False, query_gt_loaded=False)
    return extractor, torch, helper, Compose, runtime


def execute(args, out, progress, check):
    check(); bind(args.scene_plan, args.scene_plan_sha256); check()
    plan = read_json(args.scene_plan)
    scenes = validate_plan(plan)
    data_root = Path(plan["data_root"]).resolve()
    require(out != data_root and out not in data_root.parents and data_root not in out.parents,
            "output overlaps geometry data root")
    inputs = {str(Path(args.scene_plan).resolve()): args.scene_plan_sha256,
              str(Path(args.extractor).resolve()): EXTRACTOR_SHA, str(Path(args.config).resolve()): CONFIG_SHA,
              str(Path(args.checkpoint).resolve()): CHECKPOINT_SHA, str(Path(args.protocol).resolve()): args.protocol_sha256,
              str(Path(__file__).resolve()): args.worker_sha256, str(HELPER.resolve()): HELPER_SHA,
              str((data_root / "sc200_regis_5_10.txt").resolve()): REGISTRATION_SHA}
    for relative, digest in SOURCE_SHA.items():
        inputs[str((ROOT / relative).resolve())] = digest
    for item in scenes:
        for key in GEOMETRY:
            entry = item["geometry"][key]
            path = str(Path(entry["path"]).resolve())
            require(path not in inputs, "geometry overlaps immutable code or metadata")
            inputs[path] = entry["sha256"]
    for path, digest in inputs.items():
        check(); bind(path, digest); check()
    progress("load_source", 0)
    extractor, torch, helper, compose_type, runtime = load_source(args)
    require(extractor.data_root.resolve() == data_root, "plan/source data root differs")
    require(Path(extractor.support_manifest["path"]).resolve() == (data_root / "sc200_regis_5_10.txt").resolve(),
            "registration path differs")
    initial = helper.state_snapshot(torch)
    # Match the original extractor's first dataset construction under its scene RNG.
    with extractor._rng(scene_seed(scenes[0]["scene"])):
        dataset = extractor._dataset("val")
    require(helper.state_snapshot(torch) == initial and extractor.sha256_model() == MODEL_SHA,
            "dataset construction changed source state")
    original_aug = dataset.aug_transform
    require(isinstance(original_aug, list) and len(original_aug) == 1, "unexpected original dataset augmentations")
    write_json(out / "runtime.json", runtime, exclusive=True)
    records = []
    for index, item in enumerate(scenes):
        scene, geometry = item["scene"], item["geometry"]
        before = {k: bind(geometry[k]["path"], geometry[k]["sha256"]) for k in GEOMETRY}
        raw_coord = np.load(geometry["coord"]["path"], allow_pickle=False)
        require(raw_coord.dtype == np.float32, "raw coord invalid or not float32")
        raw_coord_sha = hashlib.sha256(raw_coord.tobytes()).hexdigest()
        probs, view_records, ids = [], {}, None
        for view_index, (view, angle) in enumerate(VIEWS):
            progress("extract_view", index * 2 + view_index, scene=scene, view=view)
            started = time.monotonic()
            with one_view(dataset, compose_type, angle):
                state_before = helper.state_snapshot(torch)
                model_before = extractor.sha256_model()
                require(model_before == MODEL_SHA and helper.state_snapshot(torch) == state_before,
                        "view initial RNG/backend/model changed")
                torch.cuda.reset_peak_memory_stats(0)
                extracted = extractor.extract_scene(scene, split="val")
                torch.cuda.synchronize(0); check()
                next_ids, prob = validate_scene(extracted, raw_coord, scene)
                state_after = helper.state_snapshot(torch)
                model_after = extractor.sha256_model()
                require(state_after == state_before and model_after == MODEL_SHA
                        and helper.state_snapshot(torch) == state_after, "view RNG/backend/model changed")
                if ids is None:
                    ids = next_ids.copy()
                else:
                    require(np.array_equal(ids, next_ids), "view point IDs differ")
                probs.append(prob.copy())
                view_records[view] = dict(angle_pi=angle, source_seed=SEED, scene_seed=scene_seed(scene),
                    extractor_checks=extracted["checks"], extractor_timings=extracted["timings"],
                    wall_seconds=time.monotonic()-started, model_state_before=model_before, model_state_after=model_after,
                    rng_backend_before=state_before, rng_backend_after=state_after,
                    peak_allocated_bytes=int(torch.cuda.max_memory_allocated(0)),
                    peak_reserved_bytes=int(torch.cuda.max_memory_reserved(0)), coord_bitwise_equal=True)
            require(dataset.aug_transform is original_aug, "dataset augmentation was not restored")
            del extracted, prob
            progress("view_extracted", index * 2 + view_index + 1, scene=scene, view=view)
        after = {k: bind(geometry[k]["path"], geometry[k]["sha256"]) for k in GEOMETRY}
        stage = out / ".partial" / scene
        stage.mkdir(parents=True, exist_ok=False)
        name = "views_" + scene + ".npz"
        with (stage / name).open("xb") as stream:
            np.savez(stream, scene=np.asarray(scene), point_id=ids, prob=np.stack(probs),
                     views=np.asarray([name for name, _ in VIEWS]))
        check()
        digest = sha(stage / name)
        commit = dict(status="committed", scene=scene, physical_room=item["physical_room"], split="val",
                      sha256=digest, n_points=len(ids), coord_sha256=geometry["coord"]["sha256"],
                      coord_float32_sha256=raw_coord_sha, geometry_sha256_before=before, geometry_sha256_after=after,
                      views=view_records, labels_read=False, query_gt_loaded=False, fit_count=0)
        write_json(stage / "commit.json", commit, exclusive=True); check()
        commits = out / "commits"
        commits.mkdir(exist_ok=True)
        target, commit_target = out / name, commits / (scene + ".json")
        require(not target.exists() and not commit_target.exists(), "scene destination already exists")
        os.replace(stage / name, target)
        os.replace(stage / "commit.json", commit_target)
        records.append(dict(scene=scene, path=name, sha256=digest, n_points=len(ids),
                            commit_path="commits/" + scene + ".json", commit_sha256=sha(commit_target)))
        check(); progress("scene_committed", (index + 1) * 2, scene=scene)
        del raw_coord, probs, ids
    final_state = helper.state_snapshot(torch)
    require(dataset.aug_transform is original_aug and final_state == initial and extractor.sha256_model() == MODEL_SHA
            and helper.state_snapshot(torch) == final_state, "final source RNG/backend/model changed")
    for path, digest in inputs.items():
        check(); bind(path, digest); check()
    files = {"runtime.json": sha(out / "runtime.json")}
    for record in records:
        for path_key, sha_key in (("path", "sha256"), ("commit_path", "commit_sha256")):
            relative = record[path_key]
            digest = sha(out / relative)
            require(digest == record[sha_key], "committed artifact changed")
            files[relative] = digest; check()
    require(len(records) == SCENES and len(files) == 1 + 2 * SCENES, "incomplete scene cache cannot seal")
    identity = dict(scene_plan_sha256=args.scene_plan_sha256, protocol_sha256=args.protocol_sha256,
                    worker_sha256=args.worker_sha256, extractor_sha256=EXTRACTOR_SHA, config_sha256=CONFIG_SHA,
                    checkpoint_sha256=CHECKPOINT_SHA, helper_sha256=HELPER_SHA, registration_sha256=REGISTRATION_SHA,
                    source_code_sha256=SOURCE_SHA, model_state_sha256=MODEL_SHA, source_seed=SEED,
                    scene_plan_source_seed=PLAN_SEED, views=[name for name, _ in VIEWS],
                    angles_pi=[angle for _, angle in VIEWS], normalization="independent_per_view_original_point")
    seal = dict(schema_version=1, status="sealed", cache_kind="standard_two_view_source",
                views=identity["views"], scene_count=SCENES, scene_records=records, files=files,
                input_identity=identity, input_identity_sha256=json_sha(identity), immutable_inputs_sha256=inputs,
                model_state_before=MODEL_SHA, model_state_after=MODEL_SHA, rng_backend_before=initial,
                rng_backend_after=final_state, labels_read=False, query_gt_loaded=False, fit_count=0,
                formal_eligible=False, method_success=False)
    check(); seal_sha = write_json(out / "cache_seal.json", seal, exclusive=True); check()
    return dict(scene_count=SCENES, view_count=len(VIEWS), fit_count=0, query_gt_loaded=False,
                labels_read=False, cache_seal_sha256=seal_sha, formal_eligible=False,
                disclosure="two additional development forwards; not a formal two-source-seed evaluation")


class BudgetExceeded(RuntimeError):
    pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene-plan", "scene-plan-sha256", "extractor", "extractor-sha256", "config", "config-sha256",
                 "checkpoint", "checkpoint-sha256", "protocol", "protocol-sha256", "worker-sha256", "out-dir"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args(argv)
    for value, expected in ((args.scene_plan_sha256, PLAN_SHA), (args.extractor_sha256, EXTRACTOR_SHA),
                            (args.config_sha256, CONFIG_SHA), (args.checkpoint_sha256, CHECKPOINT_SHA)):
        require(value == expected, "fixed CLI SHA differs")
    require(all(re.fullmatch(r"[0-9a-f]{64}", x) for x in (args.protocol_sha256, args.worker_sha256)), "invalid CLI SHA")
    out = Path(args.out_dir).resolve()
    for raw in (args.scene_plan, args.extractor, args.config, args.checkpoint, args.protocol, __file__, str(HELPER)):
        path = Path(raw).resolve()
        require(out != path and out not in path.parents and path not in out.parents, "output overlaps an immutable input")
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), "OUT nonempty; no overwrite or resume")
    started = time.monotonic(); lock = threading.RLock(); done = threading.Event(); success_verified = threading.Event()
    state = dict(status="running", phase="start", index=0, total=SCENES * 2, completed=False, labels_read=False,
                 query_gt_loaded=False, fit_count=0, physical_gpu=7, cpu_threads=4, wall_seconds=WALL, pid=os.getpid())

    def check():
        if time.monotonic() - started >= WALL:
            raise BudgetExceeded("two-view source cache wall budget exhausted")

    def progress(phase, index, **extra):
        with lock:
            check(); state.update(phase=phase, index=index, elapsed_seconds=time.monotonic()-started, **extra)
            write_json(out / "run.json", state); write_json(out / "progress.json", state); check()
            print("[VIEW-CACHE]", phase, index, "/", SCENES * 2, extra.get("scene", ""), extra.get("view", ""), flush=True)

    def fail(status, error):
        with lock:
            state.update(status=status, completed=False, error=error, elapsed_seconds=time.monotonic()-started)
            for name in ("run.json", "progress.json", "summary.json"):
                write_json(out / name, state)

    def watchdog():
        while not done.wait(.1):
            try:
                check()
            except BudgetExceeded as error:
                with lock:
                    if success_verified.is_set():
                        return
                    try:
                        fail("budget_exhausted", str(error))
                    finally:
                        os._exit(2)

    monitor = threading.Thread(target=watchdog, daemon=True); monitor.start()
    try:
        progress("start", 0)
        result = execute(args, out, progress, check)
        with lock:
            check(); state.update(result, status="completed", completed=True, phase="finished", index=SCENES * 2,
                                  elapsed_seconds=time.monotonic()-started)
            write_json(out / "summary.json", state); write_json(out / "progress.json", state)
            write_json(out / "run.json", state); check(); success_verified.set()
        return 0
    except BudgetExceeded as error:
        fail("budget_exhausted", str(error)); return 2
    except Exception as error:
        detail = traceback.format_exc(); print(detail, file=sys.stderr, flush=True)
        state["traceback"] = detail; fail("failed", type(error).__name__ + ": " + str(error)); return 1
    finally:
        done.set(); monitor.join(timeout=1)


if __name__ == "__main__":
    sys.exit(main())
