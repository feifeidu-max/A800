#!/usr/bin/env python
"""Serial, label-free cost benchmark for the frozen ScanNet200 k5/regis1 run.

Python 3.8 / Torch 2.1. Import and --help do not load Torch or run inference.
Only CUDA_VISIBLE_DEVICES=7 and --device cuda:0 are accepted. No subsequent
stage is launched. --limit creates a DIFFERENT resume identity (use a separate
smoke output directory). --measure-joint independently measures the complete
frozen joint path; the source path never installs a feature hook.

Source follows GFSSemSegTester.one_regis_test: per-fragment softmax, float32 GPU
indexed += in offset order, max, CPU prediction, optional inverse. Max/inverse
commute for these rows, but we retain the official operation order. Geometry,
preprocessing and the uninterrupted per-scene RNG context come from feature_io.
This is NOT the official multiworker CLI throughput: no loader prefetch/pinning,
DDP, GT, scoring or logger; CUDA events add instrumentation, and provenance
hashing warms the filesystem cache. There is no warmup exclusion. Paired leg
order alternates source/joint, joint/source by the frozen scene index. GPU
allocator caches (including diagnostics) are retained across legs/scenes;
reserved peaks include existing caches, and allocated baselines are recorded.

Outputs: run.json (identity, invocations, status), progress.json, summary.json,
and atomically committed scenes/<scene>__seed<seed>/{record.json,predictions.npz,
differences.npz}. A scene directory is the transaction commit marker. Interrupted
uncommitted scenes rerun; committed scenes must pass identity and file hashes.
An advisory outdir lock is held for the entire process, never a GPU lock.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import platform
import re
import signal
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np

try:
    from .feature_io import (
        FrozenExtractor, IGNORE_INDEX, ProtocolError, query_model_input,
        sha256_file, sha256_json, stable_seed,
    )
except ImportError:
    from feature_io import (
        FrozenExtractor, IGNORE_INDEX, ProtocolError, query_model_input,
        sha256_file, sha256_json, stable_seed,
    )

FORMAT_VERSION = 1
SEED = 20261106
TAG = "c01_moderate"
CORE_FILES = ("feature_io.py", "build_memory.py", "run_eval.py", "joint_solver.py")
TESTER_SHA256 = "7fd9f152a3e272a04bbc8052bcddeda13bd6655802148ae8028538e7c8a71084"
DIFFERENCE_CODES = {
    "1": "same_gpu_sum_cpu_float32_normalization_compatible",
    "2": "same_gpu_sum_gpu_float32_normalization_compatible",
    "3": "exact_sum_tie_unexplained",
    "4": "near_sum_tie_unexplained",
    "5": "positive_sum_margin_unexplained",
}


def require(condition, message):
    if not condition:
        raise ProtocolError(message)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sync_directory(path):
    if os.name == "posix":
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True,
                      indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(temp), str(path))
        _sync_directory(path.parent)
    finally:
        if temp.exists():
            temp.unlink()


@contextmanager
def output_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    # Do not unlink: replacing the inode would allow simultaneous lock holders.
    stream = (directory / ".benchmark.lock").open("a+b")
    locked = False
    try:
        if os.name == "posix":
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise ProtocolError("out-dir is locked by another process") from exc
        else:
            import msvcrt
            if stream.seek(0, os.SEEK_END) == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise ProtocolError("out-dir is locked by another process") from exc
        locked = True
        yield
    finally:
        if locked:
            if os.name == "posix":
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            else:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        stream.close()


def fingerprint(path):
    path = Path(path).resolve()
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha256_file(path))


def verify_fingerprint(value):
    require(fingerprint(value["path"]) == value,
            "input changed: " + value["path"])


def arrays_sha(values):
    digest = hashlib.sha256()
    for name, value in sorted(values.items()):
        value = np.ascontiguousarray(value)
        digest.update(sha256_json([name, str(value.dtype), list(value.shape)]).encode("ascii"))
        digest.update(value.tobytes())
    return digest.hexdigest()


def full_model_sha(extractor):
    """Includes every named parameter AND buffer, including nonpersistent buffers."""
    digest = hashlib.sha256()
    for kind, values in (("parameter", extractor.model.named_parameters()),
                         ("buffer", extractor.model.named_buffers())):
        for name, value in sorted(values):
            tensor = value.detach().cpu().contiguous()
            digest.update(sha256_json(
                [kind, name, str(tensor.dtype), list(tensor.shape)]).encode("ascii"))
            digest.update(tensor.reshape(-1).view(extractor._torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def rss_snapshot():
    # Linux ru_maxrss is a process-lifetime high-water mark, NOT a scene peak.
    current, lifetime = None, None
    if sys.platform.startswith("linux"):
        fields = Path("/proc/self/statm").read_text().split()
        current = int(fields[1]) * os.sysconf("SC_PAGE_SIZE")
        import resource
        lifetime = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    return dict(current_bytes=current, process_lifetime_peak_bytes=lifetime)


def memory_start(torch):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return dict(allocated_before_bytes=int(torch.cuda.memory_allocated()),
                reserved_before_bytes=int(torch.cuda.memory_reserved()),
                rss_samples=[rss_snapshot()])


def memory_end(torch, stats):
    stats.update(peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
                 peak_reserved_bytes=int(torch.cuda.max_memory_reserved()),
                 allocated_after_bytes=int(torch.cuda.memory_allocated()),
                 reserved_after_bytes=int(torch.cuda.memory_reserved()))
    stats["rss_samples"].append(rss_snapshot())
    rss = [s["current_bytes"] for s in stats["rss_samples"] if s["current_bytes"] is not None]
    stats["rss_sampled_max_bytes"] = max(rss) if rss else None
    stats["rss_note"] = "sampled current RSS; ru_maxrss is process lifetime, not reset per scene"
    return stats


@contextmanager
def preprocess_meter(dataset, seconds, calls):
    """Time the unchanged official prepare_test_data's callable components."""
    originals = {}

    def wrapped(function, name):
        def invoke(*args, **kwargs):
            start = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                seconds[name] = seconds.get(name, 0.0) + time.perf_counter() - start
                calls[name] = calls.get(name, 0) + 1
        return invoke

    names = dict(get_data="geometry_load_validate_s", transform="pre_transform_s",
                 test_voxelize="voxelize_s", test_crop="crop_s", post_transform="post_transform_s")
    try:
        for attribute, name in names.items():
            value = getattr(dataset, attribute)
            originals[attribute] = (attribute in dataset.__dict__, value)
            if value is not None:
                setattr(dataset, attribute, wrapped(value, name))
        originals["aug_transform"] = (True, dataset.aug_transform)
        dataset.aug_transform = [wrapped(f, "augmentation_s") for f in dataset.aug_transform]
        yield
    finally:
        for attribute, (was_instance, value) in originals.items():
            if was_instance:
                setattr(dataset, attribute, value)
            else:
                delattr(dataset, attribute)


class DeviceEvents:
    """CUDA event spans plus host enqueue/wait spans; they are NOT additive."""
    def __init__(self, torch):
        self.torch, self.events, self.host = torch, {}, {}

    @contextmanager
    def stage(self, name):
        start = self.torch.cuda.Event(enable_timing=True)
        end = self.torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        start.record()
        try:
            yield
        finally:
            end.record()
            self.host[name] = self.host.get(name, 0.0) + time.perf_counter() - t0
            self.events.setdefault(name, []).append((start, end))

    def seconds(self):
        # Caller synchronizes at the whole-scene boundary; no per-fragment sync.
        return {name: sum(a.elapsed_time(b) for a, b in pairs) / 1000.0
                for name, pairs in self.events.items()}


def measure_source(extractor, dataset, scene):
    torch = extractor._torch
    from pointcept.datasets.utils import collate_fn
    require(not extractor.model.training and not any(
        p.requires_grad for p in extractor.model.parameters()), "source model is not frozen/eval")
    resource = memory_start(torch)
    events = DeviceEvents(torch)
    prep, prep_calls, host = {}, {}, {}
    h2d_bytes = 0
    started = time.perf_counter()
    # One context, not a reseed between preprocessing and fragment inference.
    scene_seed = stable_seed(extractor.seed, "val", scene)
    with extractor._rng(scene_seed):
        t0 = time.perf_counter()
        with preprocess_meter(dataset, prep, prep_calls):
            prepared = dataset.prepare_test_data(dataset.scene_to_idx[scene])
        segment = np.asarray(prepared.pop("segment"))
        require(np.all(segment == IGNORE_INDEX), "non-placeholder segment in test transforms")
        raw_count = len(dataset.raw_coord)
        inverse = None
        if "origin_segment" in prepared:
            require("inverse" in prepared, "origin segment without inverse")
            require(np.all(np.asarray(prepared["origin_segment"]) == IGNORE_INDEX),
                    "non-placeholder origin segment")
            inverse = np.asarray(prepared["inverse"])
            require(inverse.shape == (raw_count,) and np.issubdtype(inverse.dtype, np.integer)
                    and np.all((inverse >= 0) & (inverse < len(segment))), "invalid inverse")
        else:
            require("inverse" not in prepared and len(segment) == raw_count,
                    "unexpected inverse or raw point count")
        fragments = prepared.pop("fragment_list")
        require(bool(fragments), "no test fragments")
        host["preprocess_total_s"] = time.perf_counter() - t0
        resource["rss_samples"].append(rss_snapshot())
        with events.stage("probability_init"):
            # Official tester allocates CPU zeros then copies to CUDA.
            probability_sum = torch.zeros((len(segment), extractor.num_classes),
                                          dtype=torch.float32).to(extractor.device)
        with torch.no_grad():
            for fragment in fragments:
                t0 = time.perf_counter()
                batch = query_model_input(collate_fn([fragment]))
                host["collate_s"] = host.get("collate_s", 0.0) + time.perf_counter() - t0
                with events.stage("h2d"):
                    for key, value in batch.items():
                        if isinstance(value, torch.Tensor):
                            h2d_bytes += value.numel() * value.element_size()
                            batch[key] = value.to(extractor.device, non_blocking=True)
                index = batch["index"]
                with events.stage("forward_softmax"):
                    logits = extractor.model(batch)["seg_logits"]
                    require(logits.dtype == torch.float32, "expected FP32 logits, no AMP")
                    probability = torch.nn.functional.softmax(logits, dim=-1)
                with events.stage("probability_aggregation"):
                    if extractor.cfg.get("empty_cache", False):
                        torch.cuda.empty_cache()
                    bs = 0
                    # Deliberately keep the official offsets and indexed +=,
                    # including implicit device scalar waits caused by slicing.
                    for be in batch["offset"]:
                        probability_sum[index[bs:be], :] += probability[bs:be]
                        bs = be
                del logits, probability, index, batch
            with events.stage("argmax"):
                axis_prediction = probability_sum.max(1)[1]
            t0 = time.perf_counter()
            axis_cpu = axis_prediction.detach().cpu().numpy()
            host["cpu_output_s"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            prediction = axis_cpu[inverse] if inverse is not None else axis_cpu
            host["inverse_s"] = time.perf_counter() - t0
            del axis_prediction
        # Releasing all prepared fragments is charged to this scene.
        t0 = time.perf_counter()
        fragment_count = len(fragments)
        del fragments, fragment, prepared, segment
        host["prepared_release_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    torch.cuda.synchronize()
    host["final_synchronize_s"] = time.perf_counter() - t0
    total = time.perf_counter() - started
    gpu = events.seconds()
    host.update({key + "_host_s": value for key, value in events.host.items()})
    host["rng_control_instrumentation_s"] = max(0.0, total - sum(host.values()))
    prep["other_prepare_s"] = max(0.0, host["preprocess_total_s"] - sum(prep.values()))
    row = dict(source_total_s=total, source_host_seconds=host,
               source_gpu_event_seconds=gpu, source_preprocess_seconds=prep,
               source_preprocess_calls=prep_calls, fragments=fragment_count,
               raw_points=raw_count, aggregation_points=int(probability_sum.shape[0]),
               scene_seed=scene_seed, original_mapping="inverse" if inverse is not None else "identity",
               input_h2d_bytes=int(h2d_bytes), probability_init_h2d_bytes=int(probability_sum.numel() * 4),
               prediction_d2h_bytes=int(axis_cpu.nbytes), source_memory=memory_end(torch, resource))
    return prediction, probability_sum, inverse, row


def classify_mismatches(scores, source, saved, gpu_normalized):
    """Pure NumPy helper: classify, never assert arbitrary differences are roundoff."""
    scores = np.asarray(scores, dtype=np.float32)
    source, saved = np.asarray(source), np.asarray(saved)
    require(scores.shape == (len(source), 57) and saved.shape == source.shape,
            "difference score alignment error")
    require(np.isfinite(scores).all() and np.all(scores >= 0)
            and np.all(scores.sum(1) > 0), "invalid probability sums")
    normalized = scores / scores.sum(1, keepdims=True, dtype=np.float32)
    normalized_class = normalized.argmax(1)
    rows = np.arange(len(source))
    source_score, saved_score = scores[rows, source], scores[rows, saved]
    margin = source_score - saved_score
    require(np.all(margin >= 0), "saved source argmax contradicts retained GPU sum")
    tolerance = 8 * np.finfo(np.float32).eps * np.maximum(source_score, np.finfo(np.float32).tiny)
    codes = np.full(len(source), 5, dtype=np.uint8)
    codes[margin <= tolerance] = 4
    codes[margin == 0] = 3
    codes[np.asarray(gpu_normalized) == saved] = 2
    codes[normalized_class == saved] = 1
    return dict(code=codes, cpu_normalized_class=normalized_class.astype(np.uint8),
                source_sum=source_score, saved_class_sum=saved_score,
                sum_margin=margin, near_tie_tolerance=tolerance)


def diagnose_source(torch, probability_sum, inverse, prediction, saved):
    require(prediction.shape == saved.shape, "source/shared-baseline shape mismatch")
    require(bool(torch.isfinite(probability_sum).all().item())
            and bool((probability_sum >= 0).all().item())
            and bool((probability_sum.sum(1) > 0).all().item()),
            "nonfinite, negative, or uncovered probability-sum rows")
    with torch.no_grad():
        normalized = probability_sum / probability_sum.sum(1, keepdim=True)
        normalized_cpu = normalized.max(1)[1].cpu().numpy()
        del normalized
    if inverse is not None:
        normalized_cpu = normalized_cpu[inverse]
    point_id = np.flatnonzero(prediction != saved)
    norm_id = np.flatnonzero(prediction != normalized_cpu)
    axis_id = point_id if inverse is None else inverse[point_id]
    if len(point_id):
        indices = torch.from_numpy(axis_id).to(probability_sum.device)
        scores = probability_sum[indices].detach().cpu().numpy()
        del indices
    else:
        scores = np.empty((0, 57), dtype=np.float32)
    details = classify_mismatches(scores, prediction[point_id], saved[point_id],
                                  normalized_cpu[point_id])
    arrays = dict(source_difference_point_id=point_id,
                  source_difference_prediction=prediction[point_id].astype(np.uint8),
                  source_difference_saved=saved[point_id],
                  source_difference_gpu_normalized=normalized_cpu[point_id].astype(np.uint8),
                  normalization_change_point_id=norm_id,
                  normalization_change_source=prediction[norm_id].astype(np.uint8),
                  normalization_change_gpu_normalized=normalized_cpu[norm_id].astype(np.uint8))
    arrays.update({"source_difference_" + key: value for key, value in details.items()})
    counts = {name: int(np.count_nonzero(details["code"] == int(code)))
              for code, name in DIFFERENCE_CODES.items()}
    return dict(difference_points=int(len(point_id)), points=int(len(prediction)),
                exact_match=len(point_id) == 0, categories=counts,
                same_sum_gpu_normalization_changed_points=int(len(norm_id)),
                same_sum_gpu_normalized_vs_saved_difference_points=int(np.count_nonzero(normalized_cpu != saved)),
                max_difference_sum_margin=float(details["sum_margin"].max()) if len(point_id) else 0.0,
                note="Compatibility with normalization is evidence, not proof of the historical cause. "
                     "Near ties remain unexplained; historical fragment logits were not saved."), arrays


def measure_joint(extractor, scene, memory, settings):
    try:
        from .joint_solver import infer_variants
    except ImportError:
        from joint_solver import infer_variants
    torch = extractor._torch
    resource = memory_start(torch)
    started = time.perf_counter()
    t0 = time.perf_counter()
    # extract_scene owns a fresh, identical scene RNG context spanning prepare + forwards.
    extracted = extractor.extract_scene(scene, split="val")
    torch.cuda.synchronize()
    extraction_s = time.perf_counter() - t0
    resource["rss_samples"].append(rss_snapshot())
    t0 = time.perf_counter()
    result = infer_variants(extracted["coord"], extracted["feat"], extracted["prob"],
                            memory, settings, device=extractor.device)
    torch.cuda.synchronize()
    module_s = time.perf_counter() - t0
    total_s = time.perf_counter() - started
    row = dict(joint_full_total_s=total_s, joint_extraction_s=extraction_s,
               joint_module_wall_s=module_s,
               joint_control_s=max(0.0, total_s - extraction_s - module_s),
               joint_core_extraction_timings=extracted["timings"],
               joint_core_module_timings=result["timings"],
               joint_core_diagnostics=result.get("diagnostics", {}),
               joint_memory=memory_end(torch, resource))
    require(extracted["checks"]["scene_seed"] == stable_seed(extractor.seed, "val", scene),
            "paired scene RNG mismatch")
    return result["predictions"], row


def read_reference(descriptor, points):
    with np.load(descriptor["prediction"]["path"], allow_pickle=False) as stored:
        result = {key: stored[key] for key in ("baseline", "joint")}
    for key, value in result.items():
        require(value.dtype == np.uint8 and value.shape == (points,)
                and np.all(value < 57), "invalid saved prediction: " + key)
    return result


def summarize_values(values):
    values = [float(value) for value in values]
    require(all(math.isfinite(v) and v >= 0 for v in values), "invalid nonnegative measurement")
    if not values:
        return dict(count=0, sum=0.0, mean=None, p50=None, p95=None, max=None)
    return dict(count=len(values), sum=float(sum(values)), mean=float(np.mean(values)),
                p50=float(np.percentile(values, 50)), p95=float(np.percentile(values, 95)),
                max=max(values))


def build_summary(records, reference, bank_manifest, total_scenes, measured_joint):
    source = [r["source_total_s"] for r in records]
    historical = [r["historical_joint_recorded_total_s"] for r in records]
    summary = dict(scenes=len(records), expected_scenes=total_scenes,
                   source_total_s=summarize_values(source),
                   historical_joint_recorded_total_s=summarize_values(historical),
                   historical_all_variants_all_seeds_run_elapsed_s=reference["elapsed_seconds"],
                   historical_note="extraction.seconds + timings.joint is an incomplete old sum; "
                                   "old solver timings omit allocations/slices/diagnostics. "
                                   "The full-run elapsed includes other arms/seeds, GT and saves.",
                   source_difference_points=sum(r["source_comparison"]["difference_points"] for r in records),
                   normalization_changed_points=sum(r["source_comparison"][
                       "same_sum_gpu_normalization_changed_points"] for r in records),
                   difference_categories={name: sum(r["source_comparison"]["categories"][name]
                                                    for r in records) for name in DIFFERENCE_CODES.values()},
                   stage_seconds={}, resources={}, gt_evaluation_s=0.0,
                   gt_evaluation_performed=False)
    for field in ("source_host_seconds", "source_gpu_event_seconds", "source_preprocess_seconds",
                  "excluded_seconds"):
        keys = sorted({k for row in records for k in row.get(field, {})})
        summary["stage_seconds"][field] = {
            key: summarize_values([row.get(field, {}).get(key, 0.0) for row in records]) for key in keys}
    for field in ("source_memory", "joint_memory"):
        selected = [row[field] for row in records if field in row]
        summary["resources"][field] = {
            key: summarize_values([r[key] for r in selected if r.get(key) is not None])
            for key in ("peak_allocated_bytes", "peak_reserved_bytes", "allocated_before_bytes",
                        "reserved_before_bytes", "rss_sampled_max_bytes")}
    source_sum = sum(source)
    if source_sum:
        summary["historical_incomplete_joint_to_source_ratio"] = sum(historical) / source_sum
    if measured_joint:
        for field in ("joint_full_total_s", "joint_extraction_s", "joint_module_wall_s", "joint_control_s"):
            summary[field] = summarize_values([r[field] for r in records])
        joint_sum = summary["joint_full_total_s"]["sum"]
        summary["paired_complete_wall_joint_to_source_ratio"] = joint_sum / source_sum if source_sum else None
        summary["paired_scene_ratios"] = summarize_values(
            [r["joint_full_total_s"] / r["source_total_s"] for r in records])
        summary["paired_saved_baseline_difference_points"] = sum(r["paired_comparison"]["baseline"] for r in records)
        summary["paired_saved_joint_difference_points"] = sum(r["paired_comparison"]["joint"] for r in records)
    summary["support_bank_recorded_timings"] = bank_manifest["timings"]
    summary["support_bank_amortization"] = {}
    for key in ("total_scene_extract_s", "this_invocation_s"):
        cost = float(bank_manifest["timings"][key])
        entry = dict(recorded_seconds=cost, per_scene_312_s=cost / 312, per_scene_624_s=cost / 624)
        if measured_joint and records:
            joint_mean = summary["joint_full_total_s"]["mean"]
            source_mean = summary["source_total_s"]["mean"]
            entry["paired_joint_with_amortization"] = {
                str(n): dict(mean_seconds=joint_mean + cost / n,
                             ratio_to_source_mean=(joint_mean + cost / n) / source_mean)
                for n in (312, 624)}
        summary["support_bank_amortization"][key] = entry
    summary["support_bank_timing_limit"] = (
        "total_scene_extract_s covers all saved support encodings, not all build work; "
        "this_invocation_s is the builder's last invocation and may omit earlier resumed work. "
        "Neither is relabeled as a proven cumulative construction wall time. "
        "624 is hypothetical amortization across two seeds; this benchmark measures one seed.")
    summary["measurement_limits"] = __doc__
    return summary


def commit_scene(directory, record, predictions, differences):
    """Commit predictions, all difference IDs, hashes and metadata in one rename."""
    require(not directory.exists(), "refusing to overwrite committed scene")
    staging = directory.parent / (".pending-" + directory.name + "-" + uuid.uuid4().hex)
    staging.mkdir()
    start = time.perf_counter()
    files = {}
    for name, arrays in (("predictions.npz", predictions), ("differences.npz", differences)):
        path = staging / name
        with path.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        files[name] = sha256_file(path)
    record["output_sha256"] = files
    record["excluded_seconds"]["payload_save_hash_s"] = time.perf_counter() - start
    atomic_json(staging / "record.json", record)
    os.rename(str(staging), str(directory))
    _sync_directory(directory.parent)
    return dict(record_sha256=sha256_file(directory / "record.json"),
                complete_record_save_wall_s=time.perf_counter() - start)


def resume_scene(directory, identity_hash, scene, seed, ledger=None):
    record = load_json(directory / "record.json")
    require(record["identity_sha256"] == identity_hash and record["scene"] == scene
            and record["seed"] == seed, "mixed scene resume identity")
    actual = sha256_file(directory / "record.json")
    if ledger:
        require(ledger["record_sha256"] == actual, "committed scene record changed")
    require(set(record["output_sha256"]) == {"predictions.npz", "differences.npz"},
            "unexpected scene output manifest")
    for name, expected in record["output_sha256"].items():
        require(sha256_file(directory / name) == expected, "committed scene payload changed: " + name)
    return record, ledger or dict(record_sha256=actual, complete_record_save_wall_s=None,
                                 note="recovered directory commit before run-ledger commit")


def validate_output_path(args):
    out, runs = Path(args.out_dir).resolve(), Path(args.runs_root).resolve()
    for directory in (runs / "test", runs / "dev", runs / "bank_k5r1"):
        require(out != directory and directory not in out.parents,
                "output must not be inside a frozen input directory")
    for path in (runs, Path(args.config_file).resolve(), Path(args.weight).resolve(),
                 Path(__file__).resolve()):
        require(out != path and out not in path.parents, "output would contain/overwrite an input")
    return out, runs


def collect_inputs(extractor, args, runs):
    paths = dict(formal_run=runs / "test/run.json", frozen=runs / "frozen_settings.json",
                 bank_manifest=runs / "bank_k5r1/manifest.json", bank=runs / "bank_k5r1/memory.npz",
                 config=extractor.config_path, checkpoint=extractor.weight_path,
                 registration=Path(extractor.support_manifest["path"]), script=Path(__file__))
    files = {name: fingerprint(path) for name, path in paths.items()}
    reference, frozen, bank = (load_json(paths[k]) for k in ("formal_run", "frozen", "bank_manifest"))
    require(reference.get("status") == "completed" and reference.get("model_unchanged")
            and reference["model_before_sha256"] == reference["model_after_sha256"],
            "formal reference is not completed with frozen model")
    require(frozen.get("frozen_before_test") and reference["specification"] == frozen,
            "formal frozen settings mismatch")
    for field, item in (("config_sha256", "config"), ("checkpoint_sha256", "checkpoint"),
                        ("settings_sha256", "frozen"), ("bank_sha256", "bank"),
                        ("manifest_sha256", "bank_manifest")):
        require(reference[field] == files[item]["sha256"], "reference identity mismatch: " + field)
        if field in frozen:
            require(frozen[field] == files[item]["sha256"], "frozen identity mismatch: " + field)
    require(bank["memory_sha256"] == files["bank"]["sha256"], "support memory content mismatch")
    require(extractor.shot == 5 and extractor.regis == 1 and bank["shot"] == 5 and bank["regis"] == 1,
            "only the frozen 5-shot regis1 experiment is allowed")
    require(extractor.cfg.test.type == "GFSSemSegTester", "unexpected official tester")
    require(extractor.cfg.data.test.split == "val", "expected val scene split")
    require(extractor.data_root == (extractor.root / "data/ScanNet200").resolve(), "unexpected data root")
    require(reference["class_names"] == extractor.class_names and reference["num_base"] == extractor.num_base,
            "class mapping mismatch")
    require(bank["registration_sha256"] == files["registration"]["sha256"], "registration mismatch")
    for name in CORE_FILES:
        files["core/" + name] = fingerprint(Path(__file__).with_name(name))
        require(files["core/" + name]["sha256"] == reference["source_sha256"][name],
                "frozen core code changed: " + name)
    require(extractor.source_sha256 == bank["source_sha256"], "official source changed since support encoding")
    require(extractor.source_sha256["pointcept/engines/test.py"] == TESTER_SHA256,
            "official tester differs from the implementation inspected for this benchmark")
    for name, digest in extractor.source_sha256.items():
        files["official/" + name] = fingerprint(extractor.root / name)
        require(files["official/" + name]["sha256"] == digest, "official source changed during preflight")
    scenes = reference["scenes"]
    require(len(scenes) == len(set(scenes)) == 312
            and all(re.fullmatch(r"scene\d{4}_\d{2}", scene) for scene in scenes), "expected 312 unique scenes")
    require(scenes == extractor.list_scenes("val"), "formal/geometry scene order differs")
    require(args.seed == SEED and args.seed in reference["seeds"], "only seed 20261106 is allowed")
    require(frozen["chosen"]["joint"] == TAG, "unexpected frozen joint choice")
    chosen = [cfg for cfg in frozen["configs"] if cfg["name"] == TAG]
    require(len(chosen) == 1 and "joint" in chosen[0]["arms"], "missing joint configuration")
    settings = copy.deepcopy(chosen[0]["settings"])
    settings.update(arms=["baseline", "joint"], shuffle_seed=args.seed)
    selected = scenes[:args.limit] if args.limit is not None else scenes[:]
    inputs = {}
    for scene in selected:
        stem = "%s__seed%d__%s" % (scene, args.seed, TAG)
        row_path = runs / "test/scenes" / (stem + ".json")
        descriptor = dict(geometry={key: fingerprint(extractor._scene_path(scene, "val") / (key + ".npy"))
                                    for key in ("coord", "color", "normal")},
                          record=fingerprint(row_path),
                          prediction=fingerprint(runs / "test/predictions" / (stem + ".npz")))
        historical = load_json(row_path)
        require(historical["scene"] == scene and historical["seed"] == args.seed
                and historical["tag"] == TAG and historical["prediction_sha256"] == descriptor["prediction"]["sha256"],
                "saved baseline provenance mismatch: " + scene)
        require(historical["extraction"]["checks"]["scene_seed"] == stable_seed(args.seed, "val", scene),
                "historical scene RNG mismatch: " + scene)
        descriptor["historical_joint_recorded_total_s"] = float(historical["extraction"]["seconds"]
                                                                 + historical["timings"]["joint"])
        descriptor["raw_points"] = historical["n_points"]
        inputs[scene] = descriptor
    return files, inputs, reference, bank, selected, settings


def runtime_identity(torch):
    from importlib import metadata
    packages = {}
    for name in ("numpy", "torch", "scipy", "spconv-cu118", "flash-attn", "timm"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    properties = torch.cuda.get_device_properties(0)
    return dict(python=platform.python_version(), platform=platform.platform(), packages=packages,
                torch_cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
                device_count=torch.cuda.device_count(), gpu_name=properties.name,
                gpu_total_memory=int(properties.total_memory), gpu_capability=list(torch.cuda.get_device_capability()),
                torch_threads=torch.get_num_threads(),
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                amp=False, fragment_batch_size=1, data_loader_workers=0)


def verify_all_inputs(identity):
    for value in identity["files"].values():
        verify_fingerprint(value)
    for descriptor in identity["inputs"].values():
        for value in descriptor["geometry"].values():
            verify_fingerprint(value)
        for key in ("record", "prediction"):
            verify_fingerprint(descriptor[key])


def run_benchmark(args, out, runs, state):
    started = time.perf_counter()
    invocation = dict(id=uuid.uuid4().hex, pid=os.getpid(), host=platform.node(),
                      started_unix=time.time(), status="running", excluded_seconds={})
    state["invocation"] = invocation
    excluded = invocation["excluded_seconds"]
    t0 = time.perf_counter()
    extractor = FrozenExtractor(args.config_file, args.weight, args.device, args.seed)
    state["extractor"] = extractor
    require(out != extractor.data_root and extractor.data_root not in out.parents,
            "output cannot be inside the dataset")
    files, inputs, reference, bank_manifest, scenes, settings = collect_inputs(extractor, args, runs)
    excluded["preflight_config_hash_reference_s"] = time.perf_counter() - t0
    import torch
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "one visible CUDA device is required")
    torch.cuda.set_device(0)
    torch.cuda.synchronize()
    excluded["cuda_setup_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    extractor._ensure_model()
    torch.cuda.synchronize()
    excluded["model_load_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    model_before = extractor.sha256_model()
    full_before = full_model_sha(extractor)
    require(model_before == reference["model_before_sha256"] == bank_manifest["model_sha256_before"]
            == bank_manifest["model_sha256_after"], "loaded model state differs from formal reference")
    excluded["model_hash_before_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    dataset = extractor._dataset("val")
    from pointcept.datasets.utils import collate_fn  # pre-import outside measured scene
    del collate_fn
    memory = None
    if args.measure_joint:
        with np.load(str(runs / "bank_k5r1/memory.npz"), allow_pickle=False) as stored:
            memory = {key: stored[key] for key in stored.files}
        # Ensure module import costs are outside the first paired scene as well.
        if __package__:
            from .joint_solver import infer_variants
        else:
            from joint_solver import infer_variants
        del infer_variants
    excluded["dataset_bank_module_load_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    memory_before = arrays_sha(memory) if memory is not None else None
    # Bind the actually imported backbone/utilities as well as the frozen core.
    for name, module in sorted(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if name.startswith("pointcept.") and path and str(path).endswith(".py"):
            files["loaded/" + name] = fingerprint(path)
    excluded["bank_array_and_loaded_source_hash_s"] = time.perf_counter() - t0
    identity = dict(format_version=FORMAT_VERSION, config=str(extractor.config_path),
                    checkpoint=str(extractor.weight_path), data_root=str(extractor.data_root),
                    runs_root=str(runs), out_dir=str(out), files=files, inputs=inputs,
                    full_formal_scenes=reference["scenes"], scenes=scenes, seed=args.seed,
                    limit=args.limit, measure_joint=args.measure_joint, joint_settings=settings,
                    model_state_sha256=model_before, model_all_parameters_buffers_sha256=full_before,
                    memory_arrays_sha256=memory_before, runtime=runtime_identity(torch),
                    official_tester=dict(path=str(extractor.root / "pointcept/engines/test.py"),
                                         class_name="GFSSemSegTester", method="one_regis_test",
                                         sha256=TESTER_SHA256),
                    dataset_adapter="feature_io.FrozenExtractor._dataset.GeometryOnlyDataset",
                    test_preparation="pointcept.datasets.defaults.DefaultDataset.prepare_test_data",
                    class_names=extractor.class_names, semantics=__doc__)
    identity_hash = sha256_json(identity)
    run_path = out / "run.json"
    old = load_json(run_path) if run_path.exists() else None
    if old and "identity_sha256" in old:
        require(old["identity_sha256"] == identity_hash and old["identity"] == identity,
                "refuse resume: inputs/config/code/runtime/seed/limit/mode identity changed")
        run = old
    else:
        require(not (out / "scenes").exists() or not any((out / "scenes").iterdir()),
                "scene artifacts without a matching run identity")
        run = dict(identity=identity, identity_sha256=identity_hash,
                   started_unix=time.time(), invocations=[], committed={})
    state["run"] = run
    run.update(status="running", model_before_sha256=model_before,
               model_all_parameters_buffers_before_sha256=full_before,
               full_formal_scope=args.limit is None, model_unchanged=None)
    run["invocations"].append(invocation)
    atomic_json(run_path, run)
    (out / "scenes").mkdir(exist_ok=True)
    expected_directories = {"%s__seed%d" % (scene, args.seed) for scene in scenes}
    require(all(p.name.startswith(".pending-") or p.name in expected_directories
                for p in (out / "scenes").iterdir()), "unexpected scene artifacts in output")
    require(set(run["committed"]).issubset(scenes), "unexpected committed scene ledger")
    records = []
    for number, scene in enumerate(scenes, 1):
        scene_dir = out / "scenes" / ("%s__seed%d" % (scene, args.seed))
        t0 = time.perf_counter()
        if scene_dir.exists():
            row, ledger = resume_scene(scene_dir, identity_hash, scene, args.seed,
                                        run["committed"].get(scene))
            run["committed"][scene] = ledger
            excluded["resume_verify_s"] = excluded.get("resume_verify_s", 0.0) + time.perf_counter() - t0
        else:
            require(scene not in run["committed"], "committed scene directory missing")
            order = ["source", "joint"] if number % 2 else ["joint", "source"]
            if not args.measure_joint:
                order = ["source"]
            row = dict(scene=scene, seed=args.seed, identity_sha256=identity_hash,
                       invocation_id=invocation["id"], order=order,
                       first_new_scene_in_invocation=not any(
                           r.get("invocation_id") == invocation["id"] for r in records),
                       historical_joint_recorded_total_s=inputs[scene]["historical_joint_recorded_total_s"],
                       input_identity_sha256=sha256_json(inputs[scene]),
                       gt_evaluation_performed=False, excluded_seconds={})
            scene_excluded = row["excluded_seconds"]
            t0 = time.perf_counter()
            reference_prediction = read_reference(inputs[scene], inputs[scene]["raw_points"])
            scene_excluded["saved_prediction_read_s"] = time.perf_counter() - t0
            predictions, differences = {}, {}
            for leg in order:
                if leg == "source":
                    source, probability_sum, inverse, measured = measure_source(extractor, dataset, scene)
                    row.update(measured)
                    t0 = time.perf_counter()
                    comparison, detail = diagnose_source(torch, probability_sum, inverse, source,
                                                          reference_prediction["baseline"])
                    # Retained probability scores are diagnostic-only. Release before
                    # the next leg; source tensors cannot inflate the joint peak.
                    del probability_sum, inverse
                    torch.cuda.synchronize()
                    predictions["baseline"] = source.astype(np.uint8)
                    row["source_comparison"] = comparison
                    differences.update(detail)
                    del source, detail
                    scene_excluded["source_difference_diagnostics_s"] = time.perf_counter() - t0
                else:
                    paired, measured = measure_joint(extractor, scene, memory, settings)
                    row.update(measured)
                    t0 = time.perf_counter()
                    counts = {}
                    for name in ("baseline", "joint"):
                        value = np.asarray(paired[name])
                        require(value.shape == reference_prediction[name].shape
                                and np.issubdtype(value.dtype, np.integer)
                                and np.all((value >= 0) & (value < 57)), "invalid paired prediction")
                        ids = np.flatnonzero(value != reference_prediction[name])
                        counts[name] = int(len(ids))
                        predictions["paired_" + name] = value.astype(np.uint8)
                        differences["paired_" + name + "_point_id"] = ids
                        differences["paired_" + name + "_prediction"] = value[ids].astype(np.uint8)
                        differences["paired_" + name + "_saved"] = reference_prediction[name][ids]
                    row["paired_comparison"] = counts
                    del paired, value
                    scene_excluded["paired_prediction_compare_s"] = time.perf_counter() - t0
            if args.measure_joint:
                row["paired_source_vs_shared_baseline_difference_points"] = int(np.count_nonzero(
                    predictions["baseline"] != predictions["paired_baseline"]))
            run["committed"][scene] = commit_scene(scene_dir, row, predictions, differences)
            del predictions, differences, reference_prediction
        records.append(row)
        t0 = time.perf_counter()
        atomic_json(out / "progress.json", dict(seed=args.seed, index=number, total=len(scenes),
                    scene=scene, status="running", completed_scenes=len(records),
                    invocation_id=invocation["id"], source_total_s=row["source_total_s"],
                    joint_full_total_s=row.get("joint_full_total_s")))
        atomic_json(run_path, run)
        print("[%d/%d] %s source=%.3fs joint=%s differences=%d" % (
            number, len(scenes), scene, row["source_total_s"],
            "%.3fs" % row["joint_full_total_s"] if args.measure_joint else "disabled",
            row["source_comparison"]["difference_points"]), flush=True)
        excluded["progress_run_log_s"] = excluded.get("progress_run_log_s", 0.0) + time.perf_counter() - t0
    t0 = time.perf_counter()
    model_after, full_after = extractor.sha256_model(), full_model_sha(extractor)
    run.update(model_after_sha256=model_after,
               model_all_parameters_buffers_after_sha256=full_after,
               model_unchanged=model_before == model_after and full_before == full_after)
    require(run["model_unchanged"], "model parameters or buffers changed")
    if memory is not None:
        require(arrays_sha(memory) == memory_before, "support memory mutated")
    verify_all_inputs(identity)
    excluded["final_state_and_input_verification_s"] = time.perf_counter() - t0
    summary = build_summary(records, reference, bank_manifest, len(scenes), args.measure_joint)
    summary.update(identity_sha256=identity_hash, model_unchanged=True,
                   full_formal_scope=args.limit is None, source_exact_match=summary["source_difference_points"] == 0,
                   committed_record_save_s=summarize_values([
                       item["complete_record_save_wall_s"] for item in run["committed"].values()
                       if item["complete_record_save_wall_s"] is not None]),
                   invocation_excluded_seconds=run["invocations"],
                   gpu_event_note="CUDA event stream spans and host enqueue/wait spans overlap; do not add them. "
                                  "Only complete wall times are used for the paired cost ratio.")
    if args.measure_joint:
        summary["paired_predictions_reproduced"] = (summary["paired_saved_baseline_difference_points"] == 0
                                                    and summary["paired_saved_joint_difference_points"] == 0)
    invocation.update(status="completed", completed_unix=time.time(),
                      wall_s=time.perf_counter() - started)
    t0 = time.perf_counter()
    atomic_json(out / "summary.json", summary)
    excluded["summary_save_s"] = time.perf_counter() - t0
    # The final serialization cannot include its own duration; run.json retains
    # summary_save_s and the updated invocation wall time separately.
    invocation.update(completed_unix=time.time(), wall_s=time.perf_counter() - started)
    run.update(status="completed", completed_unix=time.time(), records=len(records),
               source_difference_points=summary["source_difference_points"],
               paired_predictions_reproduced=summary.get("paired_predictions_reproduced"),
               paired_complete_wall_joint_to_source_ratio=summary.get("paired_complete_wall_joint_to_source_ratio"),
               summary_sha256=sha256_file(out / "summary.json"))
    atomic_json(out / "progress.json", dict(seed=args.seed, index=len(scenes), total=len(scenes),
                status="completed", completed_scenes=len(records)))
    atomic_json(run_path, run)  # sole successful terminal marker, written LAST
    print("[completed] %d scenes; source differences=%d; paired ratio=%s" % (
        len(records), summary["source_difference_points"],
        summary.get("paired_complete_wall_joint_to_source_ratio")), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--weight", required=True)
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--measure-joint", action="store_true",
                        help="independently measure the complete frozen joint path with the same scene RNG")
    args = parser.parse_args(argv)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "7" and args.device == "cuda:0",
            "only CUDA_VISIBLE_DEVICES=7 and --device cuda:0 are authorized")
    require(args.seed == SEED, "only seed 20261106 is authorized")
    require(args.limit is None or 1 <= args.limit <= 312, "limit must be in [1,312]")
    out, runs = validate_output_path(args)
    with output_lock(out):
        state = {}
        old_run_exists = (out / "run.json").exists()
        if not old_run_exists:
            require(all(p.name == ".benchmark.lock" for p in out.iterdir()),
                    "new out-dir must be empty")
        old_handler = signal.getsignal(signal.SIGTERM)

        def terminated(signum, _frame):
            raise RuntimeError("received termination signal %d" % signum)

        signal.signal(signal.SIGTERM, terminated)
        try:
            run_benchmark(args, out, runs, state)
        except BaseException as exc:
            error = dict(type=type(exc).__name__, message=str(exc), failed_unix=time.time())
            invocation = state.get("invocation")
            if invocation is not None:
                invocation.update(status="failed", error=error)
            # Never overwrite the identity/status of an output whose resume was refused.
            run = state.get("run")
            if run is not None or not old_run_exists:
                run = run or dict(invocations=[invocation] if invocation else [])
                run.update(status="failed", error=error)
                extractor = state.get("extractor")
                if extractor is not None and extractor.model is not None:
                    try:
                        run["model_after_sha256"] = extractor.sha256_model()
                        run["model_all_parameters_buffers_after_sha256"] = full_model_sha(extractor)
                        run["model_unchanged"] = (
                            run.get("model_before_sha256") == run["model_after_sha256"]
                            and run.get("model_all_parameters_buffers_before_sha256")
                            == run["model_all_parameters_buffers_after_sha256"])
                    except Exception as hash_error:
                        run["failure_state_hash_error"] = str(hash_error)
                atomic_json(out / "run.json", run)
            print("[failed] %s: %s" % (type(exc).__name__, exc), file=sys.stderr, flush=True)
            raise
        finally:
            signal.signal(signal.SIGTERM, old_handler)
    return 0


if __name__ == "__main__":
    sys.exit(main())
