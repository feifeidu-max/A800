#!/usr/bin/env python3
"""N5-A independent saved-evidence audit; no model imports, inference, or GT reads."""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import struct
import sys
import time
import traceback

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

ROOT = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_conditioned_mask_20261107")
DEV = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs/dev")
GEOMETRY = Path("/datasets/public/ScanNet200/train/scene0392_00")
SCENE, SEED, N, M = "scene0392_00", 20261107, 237895, 10000
COMMIT = "25f4fd9675479f3c951e830771595855ff7ed466"
REVISION = "fb2cd5cd8047e3681491d82fc41b880a9a914fc8"
WEIGHT_SHA = "bfe0aa4fee2d3c08251271e597954e6a2d26209d003c724d0ff049f578410ab2"
STATE_SHA = "05ef23aacf9f87a46d82a597ae79597050ca4fb1bb9b57ecf036c9fa6ff9d637"
RUNNER = {
    "prepare_runtime.py": "1ec55066d00e5cc4c9806ec192f8e17c2da5425487e9d493794a80d5240fe6dd",
    "smoke_pointsam.py": "be782de27468cc53b84bc36c29e17ab1d68b3ad7ae419fb6ff71262d6be97765",
    "test_smoke.py": "c24cf0ad67caddd60125c3dc383716a02d1f69511b615adfcd5a346be754def5",
}
FIXED_INPUT = {
    str(DEV / "run.json"): "329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921",
    str(DEV / "scenes/scene0392_00/commit.json"): "1d2e9b970b9e4e83a6a92338de00376161dacc88e413de5ad28c4601d51446cc",
    str(DEV / "scenes/scene0392_00/query.npz"): "958a789ae3215af90378bbb4122499f0d8762dea78f41f61eebe8893beeb9072",
    str(GEOMETRY / "coord.npy"): "ad577c6bd078664d13c0e26a5e8054188b936ac1eda17b370983da241ed9f2c6",
    str(GEOMETRY / "color.npy"): "d605b5ca2cee38116c9f68de8e19a250956b52d96bf7e7edfc2dc09c3a34ae50",
}
TOP_SHA = {
    "summary.json": "63b10fdc3f0a3214ff7d0059e1e00ef6a29cb66ac0edb404d90a3719c72c156a",
    "output_seal.json": "ad2155ac9b2f7dd7b7a3136d4da36a8587f61fbfcb297d586bcf944f745fce20",
    "run.json": "019b27b6ce58118eba48d25183cf8dd215c8030be58351148965d5e71bc235b3",
    "progress.json": "019b27b6ce58118eba48d25183cf8dd215c8030be58351148965d5e71bc235b3",
}
ARTIFACTS = {"inputs.npz", "preprocess.json", "prompts.json", "input_identity.json", "runtime.json", "model_load.json", "model_before.json", "model_after.json", "outputs.npz"}
MODEL_CONFIG = dict(transformer=dict(model_name="eva02_large_patch14_448", pretrained=False, embed_dim=1024, depth=24, num_heads=16),
                    patch_embed=dict(in_channels=6, out_channels=512, num_patches=1024, patch_size=256),
                    pc_encoder=dict(embed_dim=256), mask_encoder=dict(embed_dim=256),
                    two_way_transformer=dict(depth=2, embedding_dim=256, num_heads=8, mlp_dim=2048),
                    mask_decoder=dict(transformer_dim=256), point_cloud_sam=dict(prompt_iters=5))


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def array_digest(array):
    value = np.ascontiguousarray(array)
    result = hashlib.sha256(json.dumps([str(value.dtype), list(value.shape)]).encode())
    result.update(value.tobytes())
    return result.hexdigest()


class Audit:
    def __init__(self):
        self.count, self.phase = 0, "seal_identity"
        self.groups, self.hashes = collections.Counter(), {}

    def check(self, ok, name):
        self.count += 1
        self.groups[self.phase] += 1
        if not bool(ok):
            raise AssertionError(self.phase + ": " + name)

    def file(self, path, expected):
        actual = digest(path)
        self.check(actual == expected, "file SHA " + str(path))
        self.hashes[str(path)] = actual
        return actual

    def array(self, actual, expected, name):
        actual, expected = np.asarray(actual), np.asarray(expected)
        self.check(actual.dtype == expected.dtype and actual.shape == expected.shape and actual.tobytes() == expected.tobytes(), name)

    def close(self, actual, expected, name):
        actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
        self.check(actual.shape == expected.shape and np.isfinite(actual).all() and np.isfinite(expected).all()
                   and np.allclose(actual, expected, atol=1e-10, rtol=0), name)

    def tree(self, actual, expected, name):
        if isinstance(expected, dict):
            self.check(isinstance(actual, dict) and set(actual) == set(expected), name + " keys")
            for key, value in expected.items():
                self.tree(actual[key], value, name + "/" + str(key))
        elif isinstance(expected, list):
            self.check(isinstance(actual, list) and len(actual) == len(expected), name + " length")
            for i, value in enumerate(expected):
                self.tree(actual[i], value, name + "/" + str(i))
        elif isinstance(expected, float):
            self.close(actual, expected, name)
        else:
            self.check(type(actual) is type(expected) and actual == expected, name)

    def npz(self, path, expected_keys):
        with np.load(path, allow_pickle=False) as archive:
            self.check(len(archive.files) == len(set(archive.files)) and set(archive.files) == set(expected_keys), "exact saved NPZ keys " + Path(path).name)
            return {key: archive[key] for key in archive.files}


def identity(a, out):
    for name, value in TOP_SHA.items():
        a.file(out / name, value)
    summary, seal = read_json(out / "summary.json"), read_json(out / "output_seal.json")
    a.check(set(seal["artifacts"]) == ARTIFACTS and len(ARTIFACTS) == 9, "exact nine sealed artifacts")
    a.check(summary["artifact_sha256"] == seal["artifacts"] and summary["output_seal_sha256"] == TOP_SHA["output_seal.json"], "summary/seal chain")
    for name in sorted(ARTIFACTS):
        a.file(out / name, seal["artifacts"][name])
    a.check({p.name for p in out.iterdir() if p.is_file()} == ARTIFACTS | set(TOP_SHA), "exact thirteen smoke files")
    frozen = read_json(out / "input_identity.json")
    a.check(frozen["forward_count"] == 0 and summary["forward_count"] == 1, "saved before/after forward count")
    for key, value in frozen.items():
        if key != "forward_count":
            a.check(summary[key] == value, "input identity retained " + key)
    a.check(summary["scene"] == SCENE and summary["seed"] == SEED and summary["source_commit"] == COMMIT and summary["weight_revision"] == REVISION, "fixed scene/source/revision")
    a.check(summary["weight_sha256"] == WEIGHT_SHA and summary["runner_sha256"] == seal["runner_sha256"] == RUNNER, "fixed weight/runner")
    a.check(summary["input_sha256"] == seal["input_sha256"] and len(seal["input_sha256"]) == 55, "exact 55 input bindings")
    a.check(summary["model_config"] == MODEL_CONFIG, "fixed architecture metadata")
    for key in ("query_GT_read", "source_model_loaded", "formal_eligible", "method_success", "unlock_locked_validation", "quality_is_true_IoU", "repeatability_tested", "encoder_cache_reuse_tested"):
        a.check(summary[key] is False, "recorded scope " + key)
    a.check(summary["not_accuracy_result"] is True and seal["query_GT_read"] is False and seal["not_accuracy_result"] is True, "engineering-only seal")
    a.check(summary["status"] == "completed" and summary["completed"] is True and summary["smoke_passed"] is True, "completed smoke record")
    a.check(0 < summary["forward_seconds"] <= summary["elapsed_seconds"] <= summary["wall_seconds"] == 180, "recorded elapsed budgets")
    a.check(0 < summary["peak_allocated_bytes"] <= summary["peak_reserved_bytes"], "recorded memory counters")
    a.check(summary["RNG_state_restored"] is True and summary["model_unchanged"] is True, "saved unchanged/RNG declarations")
    run, progress = read_json(out / "run.json"), read_json(out / "progress.json")
    a.check(run == progress and run["status"] == "completed" and run["smoke_passed"] is True and run["index"] == run["total"] == 1, "terminal records")
    a.check(run["scene"] == SCENE and run["seed"] == SEED and run["physical_gpu"] == 7 and run["cpu_threads"] == 4 and run["elapsed_seconds"] <= 180, "terminal identity/budget")
    runtime = read_json(out / "runtime.json")
    a.check(runtime["physical_gpu"] == 7 and runtime["cpu_threads"] == 4 and runtime["gpu_name"] == "NVIDIA A800-SXM4-80GB", "recorded runtime identity")
    for key, expected in dict(torch="2.1.0+cu118", cuda="11.8", timm="1.0.27", torchvision="0.16.0+cu118", safetensors="0.5.3").items():
        a.check(runtime["versions"][key] == expected, "recorded dependency version " + key)
    a.phase = "runtime_dependency_source_inputs"
    rroot, droot = ROOT / "runtime/pointsam_25f4_py38_v1", ROOT / "dependencies/torkit3d_235e_v1"
    rmeta, dmeta = summary["runtime_manifest"], summary["dependency_manifest"]
    a.check(rmeta["status"] == "completed" and rmeta["source_commit"] == COMMIT and len(rmeta["files"]) == 9, "nine runtime sources")
    a.check(rmeta["archive_sha256"] == "f223675757d82c2b85c47815e84039be1d8be64c7f6c5f8b32240910b9b8a3b7" and rmeta["source_receipt_sha256"] == "be350f87cdc205b1d0f73c758f82f2fd99d8c01ad652a9276d157209cb95a342", "runtime original source identity")
    a.check(dmeta["status"] == "completed" and dmeta["source_commit"] == "235ecf60497271136f5552cb45bb7cf75ab1cb09" and len(dmeta["files"]) == 35, "35 private dependency files")
    a.check(dmeta["archive_sha256"] == "a59c8eedfdfbb60ae263c1ef7e0a440dd14249f20560ee811051e9cc11a4e281" and dmeta["original_source_manifest_sha256"] == "5729518644a822fb7068924d5c94f5c3b8af12c5e1f8b8b66040a3c72cffbe60", "dependency source identity")
    a.check(dmeta["builder_sha256"] == "127c7d7d3820118844efcf5d1267c822e36d071f18e89e9c708a8da04333fc96" and dmeta["cpu_threads"] == 4 and dmeta["cuda_arch"] == "8.0", "private build provenance")
    a.check(dmeta["site_packages_modified"] is False and dmeta["build_network"] is False, "recorded build boundary")
    weight = ROOT / "assets/official_25f4_fb2c_v1/model.safetensors"
    expected = dict(FIXED_INPUT)
    expected.update({str(ROOT / "code" / name): value for name, value in RUNNER.items()})
    expected[str(weight)] = WEIGHT_SHA
    expected[str(rroot / "runtime_manifest.json")] = "7b85c0a06e0c48571ad4aa5ae352ab2b966a8e5f9b45cdab30d35172e8c5a35e"
    expected[str(droot / "dependency_manifest.json")] = "f55f71f71c883ab5e32e48975f38f2dad879b80e6cad26e1435567a8383b4ab8"
    for relative, row in rmeta["files"].items():
        a.check(not Path(relative).is_absolute() and ".." not in Path(relative).parts, "safe runtime relative path")
        expected[str(rroot / relative)] = row["runtime_sha256"]
    for relative, value in dmeta["files"].items():
        a.check(relative.startswith("torkit3d/") and ".." not in Path(relative).parts, "safe dependency path")
        expected[str(droot / relative)] = value
    a.check(expected == seal["input_sha256"], "exact authorized input path/digest set")
    for path, value in expected.items():
        a.file(path, value)
    a.check(read_json(rroot / "runtime_manifest.json") == rmeta and read_json(droot / "dependency_manifest.json") == dmeta, "saved manifests equal current verified manifests")
    a.check({p.relative_to(rroot).as_posix() for p in rroot.rglob("*") if p.is_file()} == set(rmeta["files"]) | {"runtime_manifest.json"}, "exact runtime directory no extra code")
    actual_dep = {p.relative_to(droot).as_posix() for p in (droot / "torkit3d").rglob("*") if p.is_file() and (p.suffix == ".py" or (p.name.startswith("_C") and p.suffix == ".so"))}
    a.check(actual_dep == set(dmeta["files"]) and not list((droot / "torkit3d").rglob("*.pyc")), "exact dependency executable file set/no pyc")
    changed = {"pc_sam/model/common.py", "pc_sam/model/pc_encoder.py", "pc_sam/model/prompt_encoder.py"}
    prefix = b"from __future__ import annotations\n"
    for relative, row in rmeta["files"].items():
        content = (rroot / relative).read_bytes()
        if relative in changed:
            a.check(content.startswith(prefix), "future annotations prefix " + relative)
            content = content[len(prefix):]
        a.check(hashlib.sha256(content).hexdigest() == row["original_sha256"], "runtime only authorized compatibility change " + relative)
    for relative, value in dmeta["files"].items():
        if relative.endswith(".py"):
            a.check(dmeta["source_sha256_before"][relative] == value, "installed Python equals reviewed source " + relative)
    return summary, weight


def inputs(a, out):
    a.phase = "original_points_sampling_prompts_preprocess"
    dev, commit = read_json(DEV / "run.json"), read_json(DEV / "scenes/scene0392_00/commit.json")
    a.check(dev["status"] == "completed" and dev["identity"]["partition"] == "development" and dev["identity"]["split"] == "train", "frozen development identity")
    a.check(dev["scene_commit_sha256"][SCENE] == FIXED_INPUT[str(DEV / "scenes/scene0392_00/commit.json")], "root to scene commit")
    a.check(commit["scene"] == SCENE and commit["status"] == "committed" and commit["n_points"] == N and commit["identity_sha256"] == dev["identity_sha256"], "scene commit identity")
    query_path = DEV / "scenes/scene0392_00/query.npz"
    a.check(commit["files"]["query.npz"] == FIXED_INPUT[str(query_path)], "commit to query binding")
    for name in ("coord", "color"):
        path = str(GEOMETRY / (name + ".npy"))
        a.check(dev["identity"]["query_input_sha256"][path] == FIXED_INPUT[path], "source-bound original " + name)
    with np.load(query_path, allow_pickle=False) as archive:
        a.check(set(archive.files) == {"coord", "prob", "point_id", "feat"} and len(archive.files) == 4, "query schema; feature field not read")
        coord, prob, point_id = (archive[name] for name in ("coord", "prob", "point_id"))
    rawcoord = np.load(GEOMETRY / "coord.npy", allow_pickle=False)
    rawcolor = np.load(GEOMETRY / "color.npy", allow_pickle=False)
    a.array(coord, rawcoord, "entire raw/cache coordinate order bitwise")
    a.array(point_id, np.arange(N, dtype=np.int64), "all original point IDs")
    a.check(coord.shape == rawcolor.shape == (N, 3) and prob.shape == (N, 57), "fixed full scene input shapes")
    a.check(all(np.isfinite(x).all() for x in (coord, rawcolor, prob)), "all permitted arrays finite")
    a.check(np.all((prob >= 0) & (prob <= 1)) and np.allclose(prob.sum(axis=1), 1, atol=1e-5, rtol=0), "p0 probabilities without resoftmax")
    a.check(np.all((rawcolor >= 0) & (rawcolor <= 255)), "raw RGB range")
    selected = np.random.default_rng(SEED).choice(N, size=M, replace=False)
    selected.sort()
    xyz = coord[selected].astype(np.float32)
    rgb = rawcolor[selected].astype(np.float32) / np.float32(255)
    sample_prob = prob[selected]
    top = np.argmax(sample_prob, axis=1)
    counts = np.bincount(top, minlength=57)
    cls = int(np.flatnonzero(counts == counts.max())[0])
    positive_candidates = np.flatnonzero(top == cls)
    peak = sample_prob[positive_candidates, cls].max()
    pos = int(positive_candidates[np.flatnonzero(sample_prob[positive_candidates, cls] == peak)[0]])
    negative_candidates = np.flatnonzero(top != cls)
    a.check(len(negative_candidates) > 0, "negative prompt available without GT")
    delta = xyz[negative_candidates].astype(np.float64) - xyz[pos].astype(np.float64)
    distance2 = np.sum(delta * delta, axis=1)
    neg = int(negative_candidates[np.flatnonzero(distance2 == distance2.min())[0]])
    center = xyz.mean(axis=0)
    centered = xyz - center
    radius = float(np.max(np.linalg.norm(centered, axis=1)))
    a.check(radius > 1e-12 and math.isfinite(radius), "nondegenerate sample scale")
    normalized = centered / radius
    positions = np.asarray([pos, neg], dtype=np.int64)
    expected = dict(point_id=point_id[selected], coord=normalized, color=rgb, source_prob=sample_prob,
                    prompt_sample_index=positions, prompt_point_id=point_id[selected[positions]],
                    prompt_coords=normalized[positions], prompt_labels=np.asarray([1, 0], dtype=np.int64))
    saved = a.npz(out / "inputs.npz", expected)
    a.check(len(np.unique(saved["point_id"])) == M and np.all(np.diff(saved["point_id"]) > 0), "10000 sorted unique original sample points")
    for key, value in expected.items():
        a.array(saved[key], value, "independent reconstructed array " + key)
    expected_record = dict(seed=SEED, original_points=N, sample_points=M, coverage_fraction=M/N,
        class_id=cls, class_argmax_counts=counts.tolist(), positive_sample_index=pos, negative_sample_index=neg,
        positive_original_point_id=int(point_id[selected[pos]]), negative_original_point_id=int(point_id[selected[neg]]),
        positive_probability=float(sample_prob[pos, cls]), negative_distance=float(np.sqrt(distance2.min())),
        center=center.tolist(), radius=radius, coord_range=[float(normalized.min()), float(normalized.max())],
        raw_color_range=[float(rawcolor.min()), float(rawcolor.max())], color_range=[float(rgb.min()), float(rgb.max())],
        numeric_prompt_convention="1 foreground/positive, 0 background/negative, positive then negative", query_GT_used=False,
        array_sha256={key: array_digest(value) for key, value in expected.items()})
    a.tree(read_json(out / "preprocess.json"), expected_record, "preprocess")
    fields = ("class_id", "positive_sample_index", "negative_sample_index", "positive_original_point_id", "negative_original_point_id", "positive_probability", "negative_distance", "numeric_prompt_convention")
    a.tree(read_json(out / "prompts.json"), {key: expected_record[key] for key in fields}, "prompt metadata")
    return saved, dict(original_points=N, sampled_points=M, sampled_original_ids_exact=True, preprocessing_arrays_bitwise_equal=True,
                       class_id=cls, positive_original_point_id=int(expected["prompt_point_id"][0]), negative_original_point_id=int(expected["prompt_point_id"][1]))


def state(a, out, weight, summary):
    a.phase = "saved_state_and_checkpoint_bytes"
    before, after, load = (read_json(out / name) for name in ("model_before.json", "model_after.json", "model_load.json"))
    a.check(before == after, "entire before/after saved state manifests equal")
    a.check(before["sha256"] == summary["model_state_sha256"] == STATE_SHA, "state root identity")
    a.check(load["strict"] is True and load["all_keys_shapes_match"] is True and load["missing"] == load["unexpected"] == [], "recorded strict load/no missing or unexpected")
    a.check(len(before["tensors"]) == load["key_count"] == len(load["key_shapes"]) == 620, "620 state keys")
    a.check(weight.stat().st_size == 1244245632, "fixed safetensors byte size")
    with weight.open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        a.check(0 < length <= 8 * 1024 * 1024, "bounded safetensors header")
        header = json.loads(stream.read(length))
        tensors = {key: value for key, value in header.items() if key != "__metadata__"}
        a.check(set(tensors) == set(before["tensors"]) == set(load["key_shapes"]), "actual checkpoint keys equal recorded model keys")
        payload, end, total = 8 + length, 0, hashlib.sha256()
        a.check(payload < weight.stat().st_size, "safetensors payload exists")
        for name, row in sorted(tensors.items(), key=lambda pair: pair[1]["data_offsets"][0]):
            lo, hi = row["data_offsets"]
            a.check(row["dtype"] == "F32" and row["shape"] == load["key_shapes"][name] == before["tensors"][name]["shape"], "actual checkpoint shape/dtype " + name)
            a.check(before["tensors"][name]["dtype"] == "float32" and all(type(d) is int and d >= 0 for d in row["shape"]), "saved state dtype/dimensions " + name)
            count = math.prod(row["shape"])
            a.check(type(lo) is int and type(hi) is int and lo == end and hi - lo == 4 * count and payload + hi <= weight.stat().st_size, "bounded contiguous tensor offsets " + name)
            hashed, remaining = hashlib.sha256(), hi - lo
            while remaining:
                block = stream.read(min(8 * 1024 * 1024, remaining))
                a.check(bool(block), "tensor byte stream not truncated")
                hashed.update(block)
                remaining -= len(block)
            a.check(hashed.hexdigest() == before["tensors"][name]["sha256"], "actual checkpoint bytes equal saved state digest " + name)
            end = hi
        a.check(payload + end == weight.stat().st_size, "all checkpoint bytes accounted for")
    for name, row in sorted(before["tensors"].items()):
        total.update(json.dumps([name, row], sort_keys=True).encode())
    a.check(total.hexdigest() == before["sha256"], "independent combined state manifest digest")
    norms = load["layernorms"]
    a.check(len(norms) == 87, "87 recorded native LayerNorm modules")
    for name, row in norms.items():
        a.check(row["type"] in ("torch.nn.modules.normalization.LayerNorm", "timm.layers.norm.LayerNorm") and row["elementwise_affine"] is True, "recorded native LayerNorm " + name)
        a.check(row["eps"] in (1e-6, 1e-5), "recorded LayerNorm epsilon " + name)
        for part in ("weight", "bias"):
            a.check(tensors[name + "." + part]["shape"] == row["shape"], "LayerNorm affine shape " + name + "/" + part)
    return dict(state_keys=620, checkpoint_raw_bytes_match_saved_state_digests=True, before_after_records_equal=True,
                strict_load_record_consistent=True, recorded_native_layernorms=87, state_sha256=before["sha256"], checkpoint_load_replayed=False)


def outputs(a, out, saved, summary):
    a.phase = "saved_logits_threshold_and_quality"
    data = a.npz(out / "outputs.npz", ("point_id", "logits", "quality_prediction", "sigmoid", "mask_zero_threshold", "prompt_point_id", "prompt_labels"))
    for key in ("point_id", "prompt_point_id", "prompt_labels"):
        a.array(data[key], saved[key], "output/input original identity " + key)
    logits, quality = data["logits"], data["quality_prediction"]
    a.check(logits.shape == (1, 1, M) and logits.dtype == np.float32 and np.isfinite(logits).all(), "10000 finite float32 logits")
    a.check(quality.shape == (1, 1) and quality.dtype == np.float32 and np.isfinite(quality).all(), "finite quality prediction")
    a.check(summary["logits_shape"] == list(logits.shape) and summary["quality_shape"] == list(quality.shape), "recorded output shapes")
    probability = 1. / (1. + np.exp(-np.clip(logits.astype(np.float64), -700., 700.)))
    a.array(data["sigmoid"], probability.astype(np.float32), "independent saved sigmoid")
    a.check(np.all((data["sigmoid"] >= 0) & (data["sigmoid"] <= 1)), "sigmoid probability range")
    a.close(summary["sigmoid_range"], [probability.min(), probability.max()], "full-precision sigmoid extrema")
    mask = logits > 0
    a.array(data["mask_zero_threshold"], mask, "unchanged strict-zero logit threshold")
    a.check(summary["predicted_mask_points"] == int(np.count_nonzero(mask)), "predicted mask size")
    pos, neg = saved["prompt_sample_index"]
    positive, negative = float(logits[0, 0, pos]), float(logits[0, 0, neg])
    a.close(summary["positive_prompt_logit"], positive, "positive prompt output")
    a.close(summary["negative_prompt_logit"], negative, "negative prompt output")
    a.close(summary["quality_prediction"], float(quality[0, 0]), "saved predicted quality only")
    a.check(summary["quality_is_true_IoU"] is False, "quality is not true IoU")
    return dict(logits_shape=list(logits.shape), finite_logits=True, mask_points=int(mask.sum()), sigmoid_range=[float(probability.min()), float(probability.max())],
                positive_prompt_logit=positive, negative_prompt_logit=negative, positive_prompt_in_mask=bool(mask[0, 0, pos]),
                negative_prompt_in_mask=bool(mask[0, 0, neg]), negative_prompt_exclusion_is_engineering_gate=False,
                quality_prediction=float(quality[0, 0]), quality_is_true_IoU=False)


def run(a, local_manifest):
    global np
    import numpy as np
    out = ROOT / "runs/smoke_attempt1"
    summary, weight = identity(a, out)
    saved, sample_report = inputs(a, out)
    state_report = state(a, out, weight, summary)
    output_report = outputs(a, out, saved, summary)
    a.phase = "local_transfer_and_end_identity"
    files = {name: a.hashes[str(out / name)] for name in sorted(ARTIFACTS | set(TOP_SHA))}
    manifest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    a.check(len(files) == 13 and manifest == local_manifest, "all 13 local files equal remote snapshot hashes")
    for filename, expected in list(a.hashes.items()):
        a.check(digest(filename) == expected, "input/output unchanged during audit " + filename)
    return dict(sampling=sample_report, state=state_report, outputs=output_report, local_transfer_verified=True,
                local_transfer_file_count=13, local_transfer_manifest_sha256=manifest, sealed_artifact_count=9,
                recorded_smoke_elapsed_seconds=summary["elapsed_seconds"], recorded_forward_seconds=summary["forward_seconds"],
                recorded_peak_allocated_bytes=summary["peak_allocated_bytes"], audit_numpy_version=np.__version__,
                evidence_limits=[
                    "Only saved evidence was audited. No producer/model import, model construction, forward, training, or CUDA use.",
                    "Only scene0392_00 coord/color and query coord/prob/point_id arrays were read. No target/segment200/evaluator arrays or query feature array were read.",
                    "Actual safetensors bytes/keys/shapes match the saved state fingerprints and strict-load metadata; runtime loading and before/after device state were not replayed.",
                    "Elapsed time, memory counters, RNG restoration, eval/frozen/inference behavior and historical absence of GT access remain saved execution records, not independently observed runtime proofs.",
                    "Negative-prompt inclusion is reported as model behavior, not an engineering failure; no prediction or threshold was changed.",
                    "Quality is a model prediction, not true IoU. Coverage is 10000 sampled original points; no accuracy, repeatability or full-scene claim.",
                ])


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-manifest-sha256", required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError("Preserve previous audit: " + str(output))
    if output.parent != ROOT / "runs/audits" or not re.fullmatch("[0-9a-f]{64}", args.local_manifest_sha256):
        raise ValueError("Require isolated audit output and verified local snapshot digest")
    output.parent.mkdir(parents=True, exist_ok=True)
    a = Audit()
    report = dict(status="running", audit_script_sha256=digest(__file__), cpu_threads=4, cuda_visible_devices="", wall_limit_seconds=55,
                  numeric_tolerance_atol=1e-10, arrays_compared_bitwise=True)
    def timeout(signum, frame):
        raise TimeoutError("Independent CPU smoke audit exceeded 55 seconds")
    old = signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, 55)
    try:
        report.update(run(a, args.local_manifest_sha256))
        a.check(digest(__file__) == report["audit_script_sha256"], "audit script unchanged")
        a.check(time.monotonic() - started < 55, "audit total budget")
        report["status"], code = "passed", 0
    except Exception as error:
        report.update(status="failed", error=type(error).__name__ + ": " + str(error), traceback=traceback.format_exc())
        code = 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    report.update(assertions=a.count, assertions_by_phase=dict(a.groups), last_phase=a.phase, verified_file_count=len(a.hashes),
                  verified_file_sha256=a.hashes, elapsed_seconds=time.monotonic() - started)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(status=report["status"], assertions=a.count, verified_files=len(a.hashes), elapsed_seconds=report["elapsed_seconds"],
                          output=str(output), output_sha256=digest(output), audit_script_sha256=report["audit_script_sha256"], error=report.get("error"))), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
