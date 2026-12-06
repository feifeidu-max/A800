#!/usr/bin/env python3
"""N11-C full legal-support cache; frozen B capture reused, no labels or fitting."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import traceback
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[_name] = "4"
sys.dont_write_bytecode = True
import numpy as np
PROJECTED_SHA = "ca5e240efd50bd7370e7992f4b7c1382d248181ef7f562263831c09e6289f275"
SUMMARY_SHA = "9fbb4e88aa94b905bb4b52c1d1b784e51e260c5e79bb16833d42f690a7bb1fcc"
SEAL_SHA = "7dcec74d0efb95113843aa0e38a4db4e374ffae0b49675f06e0d9d9fd3b144d5"
AUDIT_SHA = "a7757a29c835ffe55bbd8ef6b51531e5b1755d244de49008d88d5d51b833762a"
VERIFIER_SHA = "1a4b26159421c8b690cbcbe80b6d9bd9e8c4796b560b753d7e81162fe0a8b45b"
BUDGET, MAX_NPZ_BYTES, MIN_FREE_BYTES = 3600, 3 * 1024**3, 8 * 1024**3
SCANS, POINTS = 237, 7135


def need(ok, message):
    if not bool(ok): raise ValueError(message)


def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))


def expected_files(scenes, root_files):
    return set(root_files) | {"scenes/%s/%s" % (scene, name) for scene in scenes for name in ("projected.npz", "parity.json", "seal.json")}


def resource_gate(out, startup=False):
    if startup: need(shutil.disk_usage(out).free >= MIN_FREE_BYTES, "output disk requires at least 8GiB free")
    size = sum(p.stat().st_size for p in out.rglob("*.npz"))
    need(size <= MAX_NPZ_BYTES, "all-NPZ cache exceeds hard 3GiB limit; stop without truncation")
    return size


def engineering_gate(folder, audit_path, p, helper, bind):
    bind(folder / "summary.json", SUMMARY_SHA); bind(folder / "seal.json", SEAL_SHA); bind(audit_path, AUDIT_SHA)
    summary, seal, audit = read(folder / "summary.json"), read(folder / "seal.json"), read(audit_path)
    need(audit["passed"] is True and audit["summary_sha256"] == SUMMARY_SHA and audit["seal_sha256"] == SEAL_SHA and audit["verifier_sha256"] == VERIFIER_SHA, "fixed independent B audit required")
    need(set(audit["scenes"]) == set(p.SCENES) and summary["engineering_cache_passed"] is True and summary["completed"] is True and summary["labels_read"] is False, "B completion/scenes/labels gate")
    need(summary["seal_sha256"] == SEAL_SHA and summary["artifact_sha256"] == seal["files"] and set(seal["files"]) == expected_files(p.SCENES, p.ROOT_FILES), "B exact eleven-artifact seal")
    verified = {key.replace("\\", "/").rstrip("/"): value for key, value in audit["verified_sha256"].items()}
    old_root = audit["out_dir"].replace("\\", "/").rstrip("/")
    for name, digest in dict(seal["files"], **{"summary.json": SUMMARY_SHA, "seal.json": SEAL_SHA}).items():
        need(verified.get(old_root + "/" + name) == digest, "audit artifact identity differs")
        bind(folder / name, digest)
    old_basis = audit["basis_dir"].replace("\\", "/").rstrip("/")
    need(verified.get(old_basis + "/span_arrays.npz") == p.ARRAY_SHA and verified.get(old_basis + "/span_report.json") == p.REPORT_SHA, "audit basis identity")
    runtime, state, identity = (read(folder / name) for name in ("runtime.json", "state.json", "input_identity.json"))
    need(runtime["source_model_state"] == state["model_before"] == state["model_after"] == helper.MODEL_SHA and state["rng_backend_before"] == state["rng_backend_after"], "B model/RNG changed")
    need(runtime["seed"] == helper.SEED and runtime["basis_arrays_sha256"] == p.ARRAY_SHA and runtime["basis_report_sha256"] == p.REPORT_SHA, "B seed/basis mismatch")
    digests = set(identity["input_sha256"].values())
    need({p.SMOKE_SHA, p.HELPER_SHA, p.ADAPTER_SHA, helper.CONFIG_SHA, helper.CHECKPOINT_SHA, helper.EXTRACTOR_SHA, helper.BANK_SHA, helper.CONTROL_SHA} <= digests, "B source/helper identities differ")
    return summary, seal, audit, runtime, state


def equal_arrays(path, expected):
    with np.load(path, allow_pickle=False) as z:
        need(set(z.files) == set(expected), "saved head/basis fields differ")
        for key, value in expected.items(): need(z[key].dtype == value.dtype and z[key].shape == value.shape and z[key].tobytes() == value.tobytes(), "saved head/basis bytes differ: " + key)


def copy_verified(source, target, digest, p, out):
    need(not target.exists() and p.sha(source) == digest, "reuse source changed or destination exists")
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, target.open("xb") as dst: shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
    need(p.sha(target) == digest, "copied artifact SHA mismatch"); resource_gate(out)


def check_rows(path, row, identity, keys):
    rows = np.asarray(row["bank_rows"], np.int64); ids = identity["point_id"][rows]
    with np.load(path, allow_pickle=False) as z:
        need(set(z.files) == keys, "scene twelve-field NPZ schema")
        actual, points, counts = (z[key] for key in ("selected_bank_row_index", "selected_point_id", "selected_visit_count"))
        need(actual.dtype == points.dtype == np.int64 and actual.tobytes() == rows.tobytes() and points.tobytes() == ids.tobytes() and np.all(counts >= 1), "selected bank row identity/visits")
        vr, vp = z["bank_row_index"], z["point_id"]
        need(vr.dtype == vp.dtype == np.int64 and vr.shape == vp.shape and np.all(np.isin(vr, rows)), "visit rows outside authorization")
        locations = {int(value): i for i, value in enumerate(rows)}
        ordinal = np.array([locations[int(value)] for value in vr], np.int64)
        need(np.array_equal(vp, ids[ordinal]) and np.array_equal(np.bincount(ordinal, minlength=len(rows)), counts), "visit raw identity/count mismatch")
    return rows.tolist()


def execute(args, out, terminal, p, smoke):
    started = time.perf_counter(); inputs = {}
    def bind(path, expected=None):
        path = Path(path).resolve(); digest = p.sha(path)
        need(expected is None or digest == expected, "input SHA mismatch: " + str(path))
        need(str(path) not in inputs or inputs[str(path)] == digest, "input changed: " + str(path))
        inputs[str(path)] = digest; return digest
    terminal.progress("bind_C_inputs", 0, SCANS)
    for path, digest in ((args.projected_helper, PROJECTED_SHA), (args.source_helper, p.HELPER_SHA), (args.smoke_helper, p.SMOKE_SHA), (args.adapter, p.ADAPTER_SHA)): bind(path, digest)
    bind(__file__); helper = p.load_module(Path(args.source_helper), "_n11_C_source", p.HELPER_SHA)
    bank, engineering = Path(args.bank_dir), Path(args.engineering_dir)
    bind(bank / "manifest.json", helper.BANK_SHA); bind(bank / "control_memory.npz", helper.CONTROL_SHA)
    manifest = read(bank / "manifest.json"); need(manifest["status"] == "completed" and manifest["control_memory_sha256"] == helper.CONTROL_SHA, "frozen bank completion")
    identity = helper.read_bank_identity(bank / "control_memory.npz")
    plan = sorted(helper.plan_rows(identity, manifest), key=lambda row: row["scene"])
    need(len(plan) == SCANS and len({row["scene"] for row in plan}) == SCANS, "237 unique authorized scenes required")
    all_rows = [value for row in plan for value in row["bank_rows"]]
    need(sorted(all_rows) == list(range(POINTS)), "7135 bank rows must be covered exactly once")
    basis = p.load_basis(Path(args.basis_dir), bind)
    summary, old_seal, audit, old_runtime, old_state = engineering_gate(engineering, Path(args.engineering_audit), p, helper, bind)
    extractor, torch, runtime = helper.load_extractor(manifest)
    io = p.load_module(helper.EXTRACTOR, "_n11_C_feature_io", helper.EXTRACTOR_SHA)
    adapter = p.load_module(Path(args.adapter), "_n11_C_capture", p.ADAPTER_SHA).LastLayerCapture(extractor.model)
    for path, digest in ((helper.CONFIG, helper.CONFIG_SHA), (helper.CHECKPOINT, helper.CHECKPOINT_SHA), (helper.EXTRACTOR, helper.EXTRACTOR_SHA), (extractor.support_manifest["path"], helper.REGISTRATION_SHA)): bind(path, digest)
    for relative, digest in manifest["source_sha256"].items(): bind(helper.ROOT / relative, digest)
    before = helper.state_snapshot(torch); need(extractor.sha256_model() == helper.MODEL_SHA, "initial model mismatch")
    need(before["backend"] == old_state["rng_backend_before"]["backend"] and runtime["scene_seed_rule"] == old_runtime["scene_seed_rule"], "B/C backend or scene seed policy differs")
    head = {name: tensor.detach().cpu().contiguous().numpy().copy() for name, tensor in extractor.model.state_dict().items() if name.startswith(("classifier.", "classifier_n.")) or name in ("base_proto", "novel_proto")}
    equal_arrays(engineering / "head_state.npz", head); equal_arrays(engineering / "basis.npz", {key + "_basis": value for key, value in basis.items()})
    for name in ("head_state.npz", "basis.npz"): copy_verified(engineering / name, out / name, old_seal["files"][name], p, out)
    weights = dict(base=head["classifier.4.weight"], novel=head["classifier_n.4.weight"])
    runtime.update(stage="full_support_cache", engineering_only=True, scenes=[row["scene"] for row in plan], basis_arrays_sha256=p.ARRAY_SHA,
                   basis_report_sha256=p.REPORT_SHA, projected_helper_sha256=PROJECTED_SHA, source_helper_sha256=p.HELPER_SHA, adapter_sha256=p.ADAPTER_SHA,
                   model_definition=old_runtime["model_definition"], full_512_equivalence_claimed=False)
    terminal.publish("runtime.json", runtime); results = []; artifacts = {}; completed_rows = []; reused = {}
    for index, row in enumerate(plan):
        scene = row["scene"]; terminal.progress(scene + ":start", index, SCANS)
        if scene in p.SCENES:
            clock = time.perf_counter(); proof = read(engineering / "scenes" / scene / "parity.json")
            need(proof["passed"] is True and proof["labels_read"] is False and proof["model_before"] == proof["model_after"] == helper.MODEL_SHA and proof["rng_before"] == proof["rng_after"], "B scene proof identity")
            need(proof["raw_points"] == row["raw_points"] and proof["support_centers"] == len(row["bank_rows"]) and proof["geometry_before"] == proof["geometry_after"], "B geometry/center inventory mismatch")
            for key, digest in proof["geometry_before"].items(): bind(extractor.data_root / "train" / scene / (key + ".npy"), digest)
            scene_files = {}
            for name in ("projected.npz", "parity.json", "seal.json"):
                relative = "scenes/%s/%s" % (scene, name); digest = old_seal["files"][relative]
                copy_verified(engineering / relative, out / relative, digest, p, out); scene_files[relative] = digest
            origin = dict(engineering_dir=str(engineering.resolve()), summary_sha256=SUMMARY_SHA, seal_sha256=SEAL_SHA, audit_sha256=AUDIT_SHA, producer_projected_sha256=PROJECTED_SHA)
            reused[scene] = origin
            result = dict(scene=scene, reused_from=origin, source_forward_executed_this_run=False, selected_visits=proof["selected_visits"],
                          support_centers=proof["support_centers"], original_producer_costs=proof["costs"], reuse_seconds=time.perf_counter() - clock, artifact_sha256=scene_files)
        else:
            result = p.capture_scene(row, identity, extractor, adapter, torch, io, helper, smoke, basis, weights, out, terminal, bind)
            result.update(reused_from=None, source_forward_executed_this_run=True)
        size = resource_gate(out); completed_rows.extend(check_rows(out / "scenes" / scene / "projected.npz", row, identity, p.NPZ_KEYS))
        artifacts.update(result["artifact_sha256"]); results.append(result)
        terminal.progress(scene + ":committed", index + 1, SCANS)
    need(sorted(completed_rows) == list(range(POINTS)) and len(results) == SCANS, "final bank coverage incomplete or duplicated")
    need(helper.state_snapshot(torch) == before and extractor.sha256_model() == helper.MODEL_SHA, "final source state/RNG changed")
    for path, digest in list(inputs.items()): bind(path, digest)
    terminal.publish("state.json", dict(model_before=helper.MODEL_SHA, model_after=helper.MODEL_SHA, rng_backend_before=before, rng_backend_after=helper.state_snapshot(torch), parameters_and_buffers_unchanged=True))
    terminal.publish("input_identity.json", dict(input_sha256=inputs, all_inputs_unchanged=True, bank_geometry_only=True, labels_read=False,
                     scenes=[row["scene"] for row in plan], reused_from=reused, basis_sha256=p.ARRAY_SHA, point_rows_exactly_once=POINTS))
    artifacts.update({name: p.sha(out / name) for name in p.ROOT_FILES})
    need(len(artifacts) == 716 and set(artifacts) == expected_files([row["scene"] for row in plan], p.ROOT_FILES), "exact 716 artifacts required")
    for name, digest in artifacts.items(): need(p.sha(out / name) == digest, "completed artifact changed")
    need({path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file()} == set(artifacts) | {"run.json", "progress.json"}, "unexpected output files")
    size = resource_gate(out)
    terminal.publish("seal.json", dict(status="sealed", files=artifacts, full_cache_completed=True, calibration_allowed=False, engineering_only=True, labels_read=False, reused_from=reused))
    return dict(stage="full_support_cache", full_cache_completed=True, calibration_allowed=False, method_success=False, labels_read=False, formal_eligible=False,
                artifact_sha256=artifacts, seal_sha256=p.sha(out / "seal.json"), scene_results=results, reused_from=reused, scenes_completed=SCANS,
                new_forward_scenes=SCANS-len(reused), support_centers=POINTS, all_npz_bytes=size, max_npz_bytes=MAX_NPZ_BYTES,
                total_seconds=time.perf_counter()-started, wall_seconds=BUDGET, full_512_equivalence_claimed=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bank-dir", "source-helper", "adapter", "smoke-helper", "basis-dir", "projected-helper", "engineering-dir", "engineering-audit", "out-dir"): parser.add_argument("--" + key, required=True)
    args = parser.parse_args(argv); need(os.environ.get("CUDA_VISIBLE_DEVICES") == "7", "GPU7 only")
    out = Path(args.out_dir).resolve(); protected = [Path(value).resolve() for key, value in vars(args).items() if key != "out_dir"] + [Path(__file__).resolve()]
    need(all(out != value and out not in value.parents and value not in out.parents for value in protected), "OUT overlaps frozen input/code")
    out.mkdir(parents=True, exist_ok=True); need(not any(out.iterdir()), "fresh OUT required; no overwrite/resume")
    need(shutil.disk_usage(out).free >= MIN_FREE_BYTES, "output disk requires at least 8GiB free")
    import importlib.util
    spec = importlib.util.spec_from_file_location("_n11_C_smoke", str(args.smoke_helper)); smoke = importlib.util.module_from_spec(spec)
    need(__import__("hashlib").sha256(Path(args.smoke_helper).read_bytes()).hexdigest() == "e8d614c72a38d6480b529b518ae4452a46ea6cc7bd487ab27888f249a1a3e536", "fixed smoke SHA")
    sys.modules[spec.name] = smoke; spec.loader.exec_module(smoke)
    class Terminal(smoke.Terminal):
        def check(self):
            if time.monotonic()-self.started >= self.seconds: raise smoke.BudgetExceeded("3600s full-support cache budget exhausted")
        def publish(self, name, value):
            if name.endswith("/seal.json"): resource_gate(self.out)
            super().publish(name, value)
        def expire(self):
            with self.lock:
                if not self.success_verified:
                    try: self.fail("budget_exhausted", "3600s full-support cache budget exhausted")
                    finally: os._exit(2)
    terminal = Terminal(out, BUDGET); terminal.state.update(full_cache_completed=False, calibration_allowed=False, formal_eligible=False)
    terminal.progress("start", 0, SCANS); timer = threading.Timer(BUDGET, terminal.expire); timer.daemon=True; timer.start()
    try:
        p = smoke.module(Path(args.projected_helper), "_n11_C_projected", PROJECTED_SHA)
        terminal.finish(execute(args, out, terminal, p, smoke)); return 0
    except smoke.BudgetExceeded:
        terminal.fail("budget_exhausted", traceback.format_exc()); return 2
    except Exception:
        terminal.fail("failed", traceback.format_exc()); return 1
    finally: timer.cancel()


if __name__ == "__main__": sys.exit(main())
