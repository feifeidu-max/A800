#!/usr/bin/env python3
"""N11-A engineering-only actual-head capture; no GT, fit or accuracy evaluation."""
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
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_key] = "4"
sys.dont_write_bytecode = True
import numpy as np
HELPER_SHA = "59a23039291654b3b1987eea60c7282b5986bd816cbe3404a68b394f0b7bec21"
ADAPTER_SHA = "e51bb494d93e94bbbabde4a72bc37705d37d6cebf59380c4283a528e09848e31"
FILES = ("runtime.json", "state.json", "parity.json", "selected_activations.npz", "input_identity.json", "head_state.npz")


def require(ok, message):
    if not ok: raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def module(path, name, expected):
    require(sha(path) == expected, "frozen helper/adapter SHA mismatch")
    spec = importlib.util.spec_from_file_location(name, str(path)); result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result; spec.loader.exec_module(result)
    return result


def intersection(index, point_ids):
    require(index.ndim == point_ids.ndim == 1 and index.dtype.kind in "iu" and point_ids.dtype == np.int64, "raw ID dtype/layout")
    require(len(np.unique(index)) == len(index) and len(np.unique(point_ids)) == len(point_ids), "duplicate raw ID")
    raw, local, bank = np.intersect1d(index, point_ids, assume_unique=True, return_indices=True)
    return raw.astype(np.int64), local.astype(np.int64), bank.astype(np.int64)


def parity(torch, expected, actual):
    require(expected.shape == actual.shape and expected.ndim == 2 and expected.shape[1] == 57, "replay layout")
    require(expected.dtype == actual.dtype == torch.float32 and bool(torch.isfinite(actual).all()) and bool(torch.isfinite(expected).all()), "replay finite/dtype")
    error = (actual - expected).abs(); m = len(actual)
    soft = (torch.softmax(actual, -1) - torch.softmax(expected, -1)).abs()
    result = dict(maxabs=float(error.max()) if m else 0., argmaxdiff=int((actual.argmax(1) != expected.argmax(1)).sum()) if m else 0,
                  softmaxmaxabs=float(soft.max()) if m else 0., elementwise_close=bool(torch.allclose(actual, expected, rtol=1e-5, atol=1e-5)), rtol=1e-5, atol=1e-5)
    result["passed"] = result["elementwise_close"] and result["argmaxdiff"] == 0 and result["softmaxmaxabs"] <= 1e-5
    require(result["passed"], "hard selected replay parity failed: " + str(result))
    return result


def check_placeholder(prepared):
    segment = np.asarray(prepared.pop("segment"))
    require(segment.ndim == 1 and np.all(segment == -1), "non-placeholder transform labels")
    if "origin_segment" in prepared: require(np.all(np.asarray(prepared.pop("origin_segment")) == -1), "non-placeholder origin labels")
    inverse = prepared.get("inverse")
    require(inverse is None or np.array_equal(inverse, np.arange(len(segment))), "unaudited nonidentity inverse")
    return len(segment)


def selected_aggregate(full, count, selected, visits, ids):
    require(count.min() >= 1 and np.all(visits >= 1) and np.array_equal(count[ids], visits), "incomplete raw/selected coverage")
    full /= full.sum(1, keepdims=True); selected /= selected.sum(1, keepdims=True)
    expected = full[ids].copy(); error = float(np.max(np.abs(expected - selected)))
    require(np.allclose(expected, selected, rtol=0, atol=1e-6) and np.array_equal(expected.argmax(1), selected.argmax(1)), "selected p0 aggregate differs from full source")
    return expected, dict(maxabs=error, atol=1e-6, rtol=0., argmaxdiff=0, passed=True)


class BudgetExceeded(RuntimeError): pass


class Terminal:
    def __init__(self, out, seconds):
        self.out, self.seconds, self.started = out, seconds, time.monotonic()
        self.lock = threading.RLock(); self.success_verified = False
        self.state = dict(status="running", completed=False, smoke_passed=False, engineering_only=True, accuracy_evaluated=False,
                          phase="start", index=0, total=1, pid=os.getpid(), physical_gpu=7, cpu_threads=4, next_task=False)
    def check(self):
        if time.monotonic() - self.started >= self.seconds: raise BudgetExceeded("180s smoke wall budget exhausted")
    def publish(self, name, value):
        with self.lock:
            self.check(); require(self.state["status"] == "running", "publish after terminal")
            write_json(self.out / name, value); self.check()
    def progress(self, phase, index, total):
        with self.lock:
            self.check(); self.state.update(phase=phase, index=index, total=total, elapsed_seconds=time.monotonic() - self.started)
            for name in ("run.json", "progress.json"): write_json(self.out / name, self.state)
            self.check(); print("[CAPTURE] %s %d/%d" % (phase, index, total), flush=True)
    def fail(self, status, detail):
        with self.lock:
            self.success_verified = False
            self.state.update(status=status, completed=False, smoke_passed=False, error=detail, elapsed_seconds=time.monotonic() - self.started)
            errors = []
            for name in ("summary.json", "run.json", "progress.json"):
                try: write_json(self.out / name, self.state)
                except Exception as error: errors.append(name + ": " + str(error))
            if errors: self.state["terminal_write_errors"] = errors
    def finish(self, result):
        with self.lock:
            self.check(); final = dict(self.state, **result)
            final.update(status="completed", completed=True, smoke_passed=True, phase="finished", elapsed_seconds=time.monotonic() - self.started)
            for name in ("summary.json", "run.json", "progress.json"): write_json(self.out / name, final)
            self.check(); self.state.update(final); self.success_verified = True
    def expire(self):
        with self.lock:
            if not self.success_verified:
                try: self.fail("budget_exhausted", "180s smoke wall budget exhausted")
                finally: os._exit(2)


def execute(args, out, terminal):
    started = time.perf_counter(); inputs = {}
    def bind(path, expected=None):
        path = Path(path).resolve(); digest = sha(path)
        require(expected is None or digest == expected, "input SHA mismatch: " + str(path))
        require(str(path) not in inputs or inputs[str(path)] == digest, "input changed: " + str(path))
        inputs[str(path)] = digest; return digest
    terminal.progress("bind_frozen_inputs", 0, 1)
    helper_path, adapter_path, bank = (Path(x).resolve() for x in (args.source_helper, args.adapter, args.bank_dir))
    bind(helper_path, HELPER_SHA); bind(adapter_path, ADAPTER_SHA)
    helper = module(helper_path, "_n11_source_helper", HELPER_SHA)
    bind(bank / "manifest.json", helper.BANK_SHA); bind(bank / "control_memory.npz", helper.CONTROL_SHA)
    manifest = helper.read_json(bank / "manifest.json")
    require(manifest["status"] == "completed" and manifest["control_memory_sha256"] == helper.CONTROL_SHA, "incomplete bank")
    require(manifest["model_sha256_before"] == manifest["model_sha256_after"] == helper.MODEL_SHA, "bank model identity")
    identity = helper.read_bank_identity(bank / "control_memory.npz"); row = helper.plan_rows(identity, manifest)[0]
    require(row["scene"] == "scene0000_00", "fixed first bank scene changed")
    rows = np.asarray(row["bank_rows"], dtype=np.int64); ids = identity["point_id"][rows]
    terminal.progress("load_frozen_source", 0, 1)
    extractor, torch, runtime = helper.load_extractor(manifest)
    bind(helper.CONFIG, helper.CONFIG_SHA); bind(helper.CHECKPOINT, helper.CHECKPOINT_SHA); bind(helper.EXTRACTOR, helper.EXTRACTOR_SHA)
    bind(extractor.support_manifest["path"], helper.REGISTRATION_SHA)
    for relative, digest in manifest["source_sha256"].items(): bind(helper.ROOT / relative, digest)
    adapter = module(adapter_path, "_n11_last_layer_adapter", ADAPTER_SHA).LastLayerCapture(extractor.model)
    from pointcept.datasets.utils import collate_fn
    io = module(helper.EXTRACTOR, "_n11_feature_io", helper.EXTRACTOR_SHA)
    paths = {key: extractor.data_root / "train" / row["scene"] / (key + ".npy") for key in ("coord", "color", "normal")}
    geometry_before = {key: bind(path) for key, path in paths.items()}
    before = helper.state_snapshot(torch); model_before = extractor.sha256_model()
    require(model_before == helper.MODEL_SHA, "initial model parameters/buffers mismatch")
    runtime.update(adapter_sha256=ADAPTER_SHA, helper_sha256=HELPER_SHA, engineering_only=True, geometry_only=True)
    terminal.publish("runtime.json", runtime)
    head = {name: value.detach().cpu().contiguous().numpy().copy() for name, value in extractor.model.state_dict().items()
            if name.startswith(("classifier.", "classifier_n.")) or name in ("base_proto", "novel_proto")}
    require(head["classifier.4.weight"].shape == head["classifier_n.4.weight"].shape == (1, 256), "last linear weight layout")
    helper.save_npz(out / "head_state.npz", head)
    proof = dict(schema_version=1, fragments=[], aggregate=None, passed=False)
    pieces = []; source_seconds = replay_seconds = aggregate_seconds = io_seconds = 0.
    initialization_seconds = time.perf_counter() - started; torch.cuda.reset_peak_memory_stats(0)
    with extractor._rng(io.stable_seed(helper.SEED, "train", row["scene"])):
        terminal.progress("prepare_official_fragments", 0, 1)
        dataset = extractor._dataset("train"); prepared = dataset.prepare_test_data(dataset.scene_to_idx[row["scene"]])
        n = check_placeholder(prepared); raw_coord = dataset.raw_coord; fragments = prepared.pop("fragment_list")
        require(n == len(raw_coord) == row["raw_points"], "scene raw point identity")
        require(raw_coord[ids].dtype == identity["coord"].dtype and raw_coord[ids].tobytes() == identity["coord"][rows].tobytes(), "bank/raw coordinate bytes differ")
        full = np.zeros((n, 57), np.float32); count = np.zeros(n, np.int32)
        selected = np.zeros((len(ids), 57), np.float32); visits = np.zeros(len(ids), np.int32)
        with torch.no_grad():
            for fi, fragment in enumerate(fragments):
                terminal.progress("source_capture", fi, len(fragments))
                batch = io.query_model_input(collate_fn([fragment])); index = batch["index"].cpu().numpy()
                require(index.ndim == 1 and len(index) > 0 and np.all((index >= 0) & (index < n)), "fragment raw index range")
                raw, local, bankloc = intersection(index, ids)
                item = dict(fragment_index=fi, N=len(index), M=len(local), status="source_started", local_rows=local.tolist(), point_id=raw.tolist(), bank_row_index=rows[bankloc].tolist())
                proof["fragments"].append(item); terminal.publish("parity.json", proof)
                batch = {key: value.to(extractor.device, non_blocking=True) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
                torch.cuda.synchronize(0); clock = time.perf_counter()
                with adapter.capture(local, token_count=len(index)) as rec: official = extractor.model(batch)
                torch.cuda.synchronize(0); source_seconds += time.perf_counter() - clock
                require(rec.calls == dict(base=1, novel=1, model=1) and rec.N == len(index) and np.array_equal(rec.local_rows, local), "capture hooks/row identity")
                official_logits = official["seg_logits"]
                require(torch.equal(rec.source_logits, official_logits[torch.as_tensor(local.copy(), device=official_logits.device)]), "captured source logits mismatch")
                item.update(status="captured", calls=dict(rec.calls)); terminal.publish("parity.json", proof)
                replay_before = helper.state_snapshot(torch); clock = time.perf_counter()
                try:
                    replay = adapter.replay(rec); metrics = parity(torch, rec.source_logits, replay["logits"])
                except Exception:
                    item.update(status="replay_failed", adapter_parity=adapter.last_parity); terminal.publish("parity.json", proof); raise
                torch.cuda.synchronize(0); replay_seconds += time.perf_counter() - clock
                require(helper.state_snapshot(torch) == replay_before, "replay changed RNG/backend")
                clock = time.perf_counter()
                probability = torch.softmax(official_logits, -1).float().cpu().numpy()
                require(probability.shape == (len(index), 57) and np.isfinite(probability).all(), "official softmax layout/finite")
                full[index] += probability; count[index] += 1
                chosen = torch.softmax(rec.source_logits, -1).cpu().numpy(); selected[bankloc] += chosen; visits[bankloc] += 1
                part = dict(base_hidden=rec.base_hidden.cpu().numpy(), novel_hidden=rec.novel_hidden.cpu().numpy(), source_logits=rec.source_logits.cpu().numpy(),
                            local_index=local, point_id=raw, bank_row_index=rows[bankloc], fragment_index=np.full(len(local), fi, np.int32), visit_count=visits[bankloc].copy())
                pieces.append(part); aggregate_seconds += time.perf_counter() - clock
                item.update(status="verified", parity=metrics, selected_sha256={key: hashlib.sha256(value.tobytes()).hexdigest() for key, value in part.items()})
                clock = time.perf_counter(); terminal.publish("parity.json", proof); io_seconds += time.perf_counter() - clock
                terminal.progress("fragment_verified", fi + 1, len(fragments))
                del rec, replay, official, official_logits, probability, chosen, batch, part
        expected, aggregate = selected_aggregate(full, count, selected, visits, ids)
    require(helper.state_snapshot(torch) == before, "scene RNG/backend not restored")
    model_after = extractor.sha256_model(); require(model_after == model_before, "source parameters/buffers changed")
    arrays = {key: np.concatenate([part[key] for part in pieces], axis=0) for key in pieces[0]}
    arrays.update(selected_point_id=ids.copy(), selected_bank_row_index=rows.copy(), selected_coord=identity["coord"][rows].copy(),
                  selected_visit_count=visits, selected_prob=selected, source_prob=expected)
    helper.save_npz(out / "selected_activations.npz", arrays)
    proof.update(aggregate=aggregate, passed=True, raw_points=n, selected_centers=len(ids), selected_visits=int(visits.sum()), raw_count_min=int(count.min()),
                 raw_count_max=int(count.max()), forward_count=len(fragments), full_p0_saved=False, full_hidden_cloned=False)
    terminal.publish("parity.json", proof)
    geometry_after = {key: bind(path, geometry_before[key]) for key, path in paths.items()}
    for path, digest in list(inputs.items()): bind(path, digest)
    terminal.publish("state.json", dict(model_before=model_before, model_after=model_after, parameters_and_buffers_unchanged=True,
                                        rng_backend_before=before, rng_backend_after=helper.state_snapshot(torch), scene_rng_restored=True, replay_rng_unchanged=True))
    terminal.publish("input_identity.json", dict(input_sha256=inputs, geometry_before=geometry_before, geometry_after=geometry_after,
                      scene=row["scene"], split="train", bank_rows=rows.tolist(), coord_bitwise_equal=True, all_inputs_unchanged=True,
                      labels_decompressed=False, raw_GT_read=False, placeholder_minus_one=True, model_fields_allowlisted=True))
    artifacts = {name: sha(out / name) for name in FILES}
    require({p.name for p in out.iterdir()} == set(FILES) | {"run.json", "progress.json"}, "unexpected output artifact set")
    terminal.publish("seal.json", dict(status="sealed", files=artifacts, engineering_only=True, method_success=False, labels_read=False))
    return dict(scene=row["scene"], engineering_only=True, accuracy_evaluated=False, method_success=False, calibration_allowed=False, labels_read=False,
                artifact_sha256=artifacts, seal_sha256=sha(out / "seal.json"), model_sha256=model_after, fragments=len(fragments), selected_centers=len(ids),
                selected_visits=int(visits.sum()), raw_count_min=int(count.min()), costs=dict(initialization_seconds=initialization_seconds,
                source_capture_seconds=source_seconds, replay_seconds=replay_seconds, aggregation_seconds=aggregate_seconds, proof_io_seconds=io_seconds,
                total_seconds=time.perf_counter() - started, peak_allocated_bytes=torch.cuda.max_memory_allocated(0), peak_reserved_bytes=torch.cuda.max_memory_reserved(0)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bank-dir", "source-helper", "adapter", "out-dir"): parser.add_argument("--" + key, required=True)
    parser.add_argument("--wall-seconds", type=float, required=True); args = parser.parse_args(argv)
    require(args.wall_seconds == 180, "wall-seconds frozen at 180")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "7", "worker requires GPU7 only")
    out = Path(args.out_dir).resolve(); protected = [Path(x).resolve() for x in (args.bank_dir, args.source_helper, args.adapter, __file__)]
    require(all(out != p and out not in p.parents and p not in out.parents for p in protected), "OUT overlaps inputs/code")
    out.mkdir(parents=True, exist_ok=True); require(not any(out.iterdir()), "fresh empty OUT required; preserve prior attempt")
    terminal = Terminal(out, args.wall_seconds); terminal.progress("start", 0, 1)
    timer = threading.Timer(args.wall_seconds, terminal.expire); timer.daemon = True; timer.start()
    try:
        result = execute(args, out, terminal); terminal.finish(result); return 0
    except BudgetExceeded:
        terminal.fail("budget_exhausted", traceback.format_exc()); return 2
    except Exception:
        terminal.fail("failed", traceback.format_exc()); return 1
    finally: timer.cancel()


if __name__ == "__main__": sys.exit(main())
