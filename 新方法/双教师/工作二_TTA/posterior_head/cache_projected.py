#!/usr/bin/env python3
"""Fixed N11 two-scene projected engineering cache; no GT, fit or full-cache mode."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[_name] = "4"
sys.dont_write_bytecode = True
import numpy as np
SMOKE_SHA = "e8d614c72a38d6480b529b518ae4452a46ea6cc7bd487ab27888f249a1a3e536"
HELPER_SHA = "59a23039291654b3b1987eea60c7282b5986bd816cbe3404a68b394f0b7bec21"
ADAPTER_SHA = "e51bb494d93e94bbbabde4a72bc37705d37d6cebf59380c4283a528e09848e31"
ARRAY_SHA = "d7248ada32499b9e4c593c709f3cfc294b4da8008648084e8ff95edfbdf87de5"
REPORT_SHA = "1d0c641bec493acfd9c3044ee3e71ebf3916013b9ce9bae92c008c633de1066b"
SCENES = ("scene0152_02", "scene0078_02")
ROOT_FILES = ("runtime.json", "state.json", "input_identity.json", "head_state.npz", "basis.npz")
NPZ_KEYS = frozenset(("projected_base", "projected_novel", "source_logits", "bank_row_index", "fragment_index", "point_id", "local_index", "visit_count", "selected_bank_row_index", "selected_point_id", "selected_visit_count", "source_prob"))
BUDGET = 600


def require(ok, message):
    if not bool(ok): raise ValueError(message)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""): result.update(block)
    return result.hexdigest()


def load_module(path, name, digest):
    require(sha(path) == digest, "fixed code SHA mismatch")
    spec = importlib.util.spec_from_file_location(name, str(path)); result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result; spec.loader.exec_module(result); return result


def load_basis(folder, bind):
    bind(folder / "span_arrays.npz", ARRAY_SHA); bind(folder / "span_report.json", REPORT_SHA)
    report = json.loads((folder / "span_report.json").read_text(encoding="utf-8"))
    require(report["status"] == "completed" and report["arrays_sha256"] == ARRAY_SHA, "incomplete fixed span report")
    with np.load(folder / "span_arrays.npz", allow_pickle=False) as z:
        basis = {kind: z[kind + "_basis"].copy() for kind in ("base", "novel")}
    for kind, rank in (("base", 2), ("novel", 90)):
        value = basis[kind]
        require(value.dtype == np.float64 and value.shape == (rank, 256) and np.isfinite(value).all(), "basis dtype/shape/finite")
        require(np.max(np.abs(value @ value.T - np.eye(rank))) <= 1e-10, "basis orthonormal error exceeds 1e-10")
    return basis


def softmax(logits):
    e = np.exp(logits - logits.max(axis=1, keepdims=True)); return e / e.sum(axis=1, keepdims=True)


def logit_parity(actual, expected):
    require(actual.shape == expected.shape and actual.ndim == 2 and actual.shape[1] == 57 and np.isfinite(actual).all() and np.isfinite(expected).all(), "projection logit schema/finite")
    error = np.abs(actual.astype(np.float64) - expected.astype(np.float64)); m = len(actual)
    result = dict(maxabs=float(error.max()) if m else 0., elementwise_close=bool(np.all(error <= 1e-5 + 1e-5 * np.abs(expected))),
                  argmaxdiff=int(np.count_nonzero(actual.argmax(1) != expected.argmax(1))) if m else 0,
                  softmaxmaxabs=float(np.max(np.abs(softmax(actual.astype(np.float64)) - softmax(expected.astype(np.float64))))) if m else 0., atol=1e-5, rtol=1e-5)
    result["passed"] = result["elementwise_close"] and result["argmaxdiff"] == 0 and result["softmaxmaxabs"] <= 1e-5
    require(result["passed"], "projected float32 back-source parity failed: " + str(result)); return result


def project_hidden(base_hidden, novel_hidden, source_logits, basis, weights):
    m = len(source_logits); stored, metrics, actual_logits, projected_logits = {}, {}, [], []
    for kind, count, h in (("base", 12, base_hidden), ("novel", 45, novel_hidden)):
        require(h.shape == (m, count, 256) and h.dtype == np.float32 and np.isfinite(h).all(), "selected actual hidden schema")
        value = h.astype(np.float64); coeff = value @ basis[kind].T
        quant = coeff.astype(np.float32); reconstructed = coeff @ basis[kind]
        residue = float(np.linalg.norm(value - reconstructed, axis=-1).max()) if m else 0.
        quant_error = float(np.linalg.norm(coeff - quant.astype(np.float64), axis=-1).max()) if m else 0.
        stored["projected_" + kind] = quant
        metrics[kind] = dict(actual_to_span_normresidual_max=residue, coefficient_quantization_norm_max=quant_error,
                            parameter_radius=10., residual_logit_error_bound_at_radius10=10 * residue,
                            quantization_logit_error_bound_at_radius10=10 * quant_error,
                            interpretation="Cauchy-Schwarz diagnostics only; not full-512 posterior equivalence")
        w = np.asarray(weights[kind], dtype=np.float64).reshape(256)
        actual_logits.append(value @ w); projected_logits.append(quant.astype(np.float64) @ (basis[kind] @ w))
    require(source_logits.shape == (m, 57) and source_logits.dtype == np.float32 and np.isfinite(source_logits).all(), "captured source logits schema")
    metrics["actual_source_weight"] = logit_parity(np.concatenate(actual_logits, axis=1), source_logits)
    metrics["quantized_projected_source_weight"] = logit_parity(np.concatenate(projected_logits, axis=1), source_logits)
    zero = np.concatenate((np.zeros((m, 12), np.float32), np.zeros((m, 45), np.float32)), axis=1)
    anchored_zero = source_logits + zero
    require(anchored_zero.tobytes() == source_logits.tobytes(), "eta0 does not preserve captured z0 exactly")
    metrics["eta0_exact"] = True
    return stored, metrics


def scene_plan(identity, manifest, helper):
    all_rows = helper.plan_rows(identity, manifest)
    first = min(all_rows, key=lambda x: (-x["raw_points"], x["scene"]))
    second = min(all_rows, key=lambda x: (-len(x["bank_rows"]), x["scene"]))
    require((first["scene"], second["scene"]) == SCENES, "fixed engineering scene selection changed")
    require((first["raw_points"], len(first["bank_rows"]), second["raw_points"], len(second["bank_rows"])) == (424636, 32, 85615, 379), "fixed engineering scene sizes changed")
    return [first, second]


def capture_scene(row, identity, extractor, adapter, torch, io, helper, smoke, basis, weights, out, terminal, bind):
    from pointcept.datasets.utils import collate_fn
    clock_scene = time.perf_counter(); scene = row["scene"]; folder = out / "scenes" / scene; folder.mkdir(parents=True)
    rows = np.asarray(row["bank_rows"], np.int64); ids = identity["point_id"][rows]
    paths = {key: extractor.data_root / "train" / scene / (key + ".npy") for key in ("coord", "color", "normal")}
    geometry_before = {key: bind(path) for key, path in paths.items()}
    state_before = helper.state_snapshot(torch); model_before = extractor.sha256_model()
    require(model_before == helper.MODEL_SHA, "scene initial model identity")
    proof = dict(scene=scene, fragments=[], passed=False, model="z=z0+B_eta, source-anchored restricted model", labels_read=False)
    proof_name = "scenes/%s/parity.json" % scene; terminal.publish(proof_name, proof)
    costs = dict(prepare_seconds=0., source_capture_seconds=0., replay_seconds=0., projection_seconds=0., aggregation_seconds=0., proof_io_seconds=0., npz_io_seconds=0.)
    pieces = []; torch.cuda.reset_peak_memory_stats(0)
    with extractor._rng(io.stable_seed(helper.SEED, "train", scene)):
        started = time.perf_counter(); dataset = extractor._dataset("train")
        prepared = dataset.prepare_test_data(dataset.scene_to_idx[scene]); n = smoke.check_placeholder(prepared)
        raw_coord = dataset.raw_coord; fragments = prepared.pop("fragment_list")
        require(n == len(raw_coord) == row["raw_points"], "raw point count changed")
        require(raw_coord[ids].dtype == identity["coord"].dtype and raw_coord[ids].tobytes() == identity["coord"][rows].tobytes(), "bank/raw coordinates differ")
        full = np.zeros((n, 57), np.float32); count = np.zeros(n, np.int32)
        selected = np.zeros((len(ids), 57), np.float32); visits = np.zeros(len(ids), np.int32)
        costs["prepare_seconds"] = time.perf_counter() - started
        with torch.no_grad():
            for fi, fragment in enumerate(fragments):
                terminal.progress(scene + ":source", fi, len(fragments))
                batch = io.query_model_input(collate_fn([fragment])); index = batch["index"].cpu().numpy()
                require(index.ndim == 1 and len(index) > 0 and np.all((index >= 0) & (index < n)), "fragment original index range")
                raw, local, bankloc = smoke.intersection(index, ids)
                item = dict(fragment_index=fi, N=len(index), M=len(local), status="source_started", point_id=raw.tolist(), local_index=local.tolist())
                proof["fragments"].append(item); terminal.publish(proof_name, proof)
                batch = {key: value.to(extractor.device, non_blocking=True) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
                torch.cuda.synchronize(0); started = time.perf_counter()
                with adapter.capture(local, token_count=len(index)) as rec: official = extractor.model(batch)
                torch.cuda.synchronize(0); costs["source_capture_seconds"] += time.perf_counter() - started
                require(rec.calls == dict(base=1, novel=1, model=1) and np.array_equal(rec.local_rows, local) and rec.N == len(index), "capture hooks/identity")
                logits = official["seg_logits"]; require(torch.equal(rec.source_logits, logits[torch.as_tensor(local.copy(), device=logits.device)]), "captured selected logits mismatch")
                item.update(status="captured", calls=dict(rec.calls)); terminal.publish(proof_name, proof)
                replay_state = helper.state_snapshot(torch); started = time.perf_counter()
                try:
                    replay = adapter.replay(rec); item["replay_parity"] = smoke.parity(torch, rec.source_logits, replay["logits"])
                except Exception:
                    item.update(status="replay_failed", adapter_parity=adapter.last_parity); terminal.publish(proof_name, proof); raise
                torch.cuda.synchronize(0); costs["replay_seconds"] += time.perf_counter() - started
                require(helper.state_snapshot(torch) == replay_state, "replay RNG/backend changed")
                started = time.perf_counter(); z0 = rec.source_logits.cpu().numpy().copy()
                try:
                    projected, report = project_hidden(rec.base_hidden.cpu().numpy(), rec.novel_hidden.cpu().numpy(), z0, basis, weights)
                except Exception:
                    item.update(status="projection_failed"); terminal.publish(proof_name, proof); raise
                costs["projection_seconds"] += time.perf_counter() - started; started = time.perf_counter()
                probability = torch.softmax(logits, -1).float().cpu().numpy()
                require(probability.shape == (len(index), 57) and np.isfinite(probability).all(), "official softmax schema")
                full[index] += probability; count[index] += 1
                selected[bankloc] += torch.softmax(rec.source_logits, -1).cpu().numpy(); visits[bankloc] += 1
                part = dict(**projected, source_logits=z0, bank_row_index=rows[bankloc], fragment_index=np.full(len(local), fi, np.int32),
                            point_id=raw, local_index=local, visit_count=visits[bankloc].copy())
                pieces.append(part); costs["aggregation_seconds"] += time.perf_counter() - started
                item.update(status="verified", projection=report, payload_sha256={key: hashlib.sha256(value.tobytes()).hexdigest() for key, value in part.items()})
                started = time.perf_counter(); terminal.publish(proof_name, proof); costs["proof_io_seconds"] += time.perf_counter() - started
                terminal.progress(scene + ":verified", fi + 1, len(fragments))
                del rec, replay, official, logits, probability, projected, part, batch, z0
        expected, aggregate = smoke.selected_aggregate(full, count, selected, visits, ids)
    require(helper.state_snapshot(torch) == state_before and extractor.sha256_model() == model_before, "scene RNG/backend/model changed")
    arrays = {key: np.concatenate([part[key] for part in pieces], axis=0) for key in pieces[0]}
    arrays.update(selected_bank_row_index=rows, selected_point_id=ids.copy(), selected_visit_count=visits, source_prob=expected)
    require(set(arrays) == NPZ_KEYS, "fixed projected NPZ fields")
    started = time.perf_counter(); helper.save_npz(folder / "projected.npz", arrays); costs["npz_io_seconds"] = time.perf_counter() - started
    geometry_after = {key: bind(path, geometry_before[key]) for key, path in paths.items()}
    costs.update(total_seconds=time.perf_counter() - clock_scene, peak_allocated_bytes=torch.cuda.max_memory_allocated(0), peak_reserved_bytes=torch.cuda.max_memory_reserved(0),
                 saved_npz_bytes=(folder / "projected.npz").stat().st_size, projected_array_bytes=arrays["projected_base"].nbytes + arrays["projected_novel"].nbytes,
                 captured_actualhidden_equivalent_bytes=int(visits.sum()) * 58368)
    proof.update(passed=True, raw_points=n, support_centers=len(ids), selected_visits=int(visits.sum()), fragments_count=len(fragments),
                 raw_count_min=int(count.min()), raw_count_max=int(count.max()), aggregate=aggregate, geometry_before=geometry_before, geometry_after=geometry_after,
                 model_before=model_before, model_after=model_before, rng_before=state_before, rng_after=helper.state_snapshot(torch), costs=costs,
                 eta0_exact=True, full_512_equivalence_claimed=False)
    terminal.publish(proof_name, proof)
    files = {name: sha(folder / name) for name in ("projected.npz", "parity.json")}
    terminal.publish("scenes/%s/seal.json" % scene, dict(status="sealed", files=files, scene=scene, engineering_only=True, labels_read=False))
    terminal.progress(scene + ":sealed", len(fragments), len(fragments))
    return dict(scene=scene, selected_visits=int(visits.sum()), support_centers=len(ids), costs=costs,
                artifact_sha256={"scenes/%s/%s" % (scene, name): sha(folder / name) for name in ("projected.npz", "parity.json", "seal.json")})


def execute(args, out, terminal, smoke):
    started = time.perf_counter(); inputs = {}
    def bind(path, expected=None):
        path = Path(path).resolve(); digest = sha(path)
        require(expected is None or digest == expected, "input SHA mismatch: " + str(path))
        require(str(path) not in inputs or inputs[str(path)] == digest, "input changed: " + str(path))
        inputs[str(path)] = digest; return digest
    terminal.progress("bind_fixed_inputs", 0, 2)
    bind(args.smoke_helper, SMOKE_SHA); bind(args.source_helper, HELPER_SHA); bind(args.adapter, ADAPTER_SHA)
    helper = smoke.module(Path(args.source_helper), "_n11_projected_source", HELPER_SHA); bank = Path(args.bank_dir)
    bind(bank / "manifest.json", helper.BANK_SHA); bind(bank / "control_memory.npz", helper.CONTROL_SHA)
    manifest = helper.read_json(bank / "manifest.json")
    require(manifest["status"] == "completed" and manifest["control_memory_sha256"] == helper.CONTROL_SHA and manifest["model_sha256_before"] == manifest["model_sha256_after"] == helper.MODEL_SHA, "frozen bank identity")
    identity = helper.read_bank_identity(bank / "control_memory.npz"); plan = scene_plan(identity, manifest, helper)
    basis = load_basis(Path(args.basis_dir), bind); extractor, torch, runtime = helper.load_extractor(manifest)
    io = smoke.module(helper.EXTRACTOR, "_n11_projected_feature_io", helper.EXTRACTOR_SHA)
    adapter = smoke.module(Path(args.adapter), "_n11_projected_capture", ADAPTER_SHA).LastLayerCapture(extractor.model)
    bind(helper.CONFIG, helper.CONFIG_SHA); bind(helper.CHECKPOINT, helper.CHECKPOINT_SHA); bind(helper.EXTRACTOR, helper.EXTRACTOR_SHA)
    bind(extractor.support_manifest["path"], helper.REGISTRATION_SHA)
    for path, digest in manifest["source_sha256"].items(): bind(helper.ROOT / path, digest)
    before = helper.state_snapshot(torch); require(extractor.sha256_model() == helper.MODEL_SHA, "initial source model")
    head = {key: value.detach().cpu().contiguous().numpy().copy() for key, value in extractor.model.state_dict().items() if key.startswith(("classifier.", "classifier_n.")) or key in ("base_proto", "novel_proto")}
    require(all(head[key + ".4.weight"].shape == (1, 256) for key in ("classifier", "classifier_n")), "final linear weights shape")
    weights = dict(base=head["classifier.4.weight"], novel=head["classifier_n.4.weight"])
    helper.save_npz(out / "head_state.npz", head); helper.save_npz(out / "basis.npz", {key + "_basis": value for key, value in basis.items()})
    runtime.update(stage="engineering", scenes=list(SCENES), basis_arrays_sha256=ARRAY_SHA, basis_report_sha256=REPORT_SHA,
                   model_definition="z(eta)=captured_source_logits+B_eta; source-anchored restricted model", full_512_equivalence_claimed=False)
    terminal.publish("runtime.json", runtime); initialization = time.perf_counter() - started
    results = [capture_scene(row, identity, extractor, adapter, torch, io, helper, smoke, basis, weights, out, terminal, bind) for row in plan]
    require(helper.state_snapshot(torch) == before and extractor.sha256_model() == helper.MODEL_SHA, "final source state/RNG changed")
    for path, digest in list(inputs.items()): bind(path, digest)
    terminal.publish("state.json", dict(model_before=helper.MODEL_SHA, model_after=helper.MODEL_SHA, rng_backend_before=before, rng_backend_after=helper.state_snapshot(torch), parameters_and_buffers_unchanged=True))
    terminal.publish("input_identity.json", dict(input_sha256=inputs, all_inputs_unchanged=True, bank_geometry_only=True, labels_read=False, scenes=list(SCENES), basis_sha256=ARRAY_SHA))
    artifacts = {name: sha(out / name) for name in ROOT_FILES}
    for record in results: artifacts.update(record["artifact_sha256"])
    require(len(artifacts) == 11, "complete two-scene eleven-file seal required")
    actual = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    require(actual == set(artifacts) | {"run.json", "progress.json"}, "unexpected output artifact set")
    terminal.publish("seal.json", dict(status="sealed", files=artifacts, stage="engineering", engineering_only=True, labels_read=False, formal_eligible=False, calibration_allowed=False))
    return dict(stage="engineering", engineering_cache_passed=True, full_cache_allowed=False, calibration_allowed=False, method_success=False, labels_read=False,
                artifact_sha256=artifacts, seal_sha256=sha(out / "seal.json"), scene_results=results, initialization_seconds=initialization,
                total_seconds=time.perf_counter() - started, wall_seconds=BUDGET, full_512_equivalence_claimed=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bank-dir", "source-helper", "adapter", "smoke-helper", "basis-dir", "out-dir"): parser.add_argument("--" + key, required=True)
    parser.add_argument("--stage", choices=("engineering", "full"), default="engineering"); args = parser.parse_args(argv)
    require(args.stage == "engineering", "full stage not implemented or authorized")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "7", "GPU7 only")
    out = Path(args.out_dir).resolve()
    protected = [Path(getattr(args, key)).resolve() for key in ("bank_dir", "source_helper", "adapter", "smoke_helper", "basis_dir")] + [Path(__file__).resolve()]
    require(all(out != p and out not in p.parents and p not in out.parents for p in protected), "OUT overlaps frozen input/code")
    out.mkdir(parents=True, exist_ok=True); require(not any(out.iterdir()), "fresh OUT required; no overwrite/resume")
    smoke = load_module(Path(args.smoke_helper), "_n11_fixed_smoke", SMOKE_SHA)
    class Terminal(smoke.Terminal):
        def check(self):
            if time.monotonic() - self.started >= self.seconds: raise smoke.BudgetExceeded("600s engineering cache budget exhausted")
        def expire(self):
            with self.lock:
                if not self.success_verified:
                    try: self.fail("budget_exhausted", "600s engineering cache budget exhausted")
                    finally: os._exit(2)
    terminal = Terminal(out, BUDGET); terminal.progress("start", 0, 2)
    timer = threading.Timer(BUDGET, terminal.expire); timer.daemon = True; timer.start()
    try:
        terminal.finish(execute(args, out, terminal, smoke)); return 0
    except smoke.BudgetExceeded:
        terminal.fail("budget_exhausted", traceback.format_exc()); return 2
    except Exception:
        terminal.fail("failed", traceback.format_exc()); return 1
    finally: timer.cancel()


if __name__ == "__main__": sys.exit(main())
