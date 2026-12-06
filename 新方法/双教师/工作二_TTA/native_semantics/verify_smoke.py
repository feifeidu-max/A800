#!/usr/bin/env python3
"""Independent N7-A saved-output audit. NumPy only; never import the producer/model.

Real mode requires externally frozen summary/seal SHA256 values. --self-test uses
only synthetic arrays and always emits passed=false (it cannot open a cache gate).
"""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import signal
import sys
import tempfile
import time

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_key] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
import numpy as np

ROOT = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_native_semantics_20261107")
DEV = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs/dev")
DATA = Path("/duqifei/duqifei/fewshot/HOP3D/data/ScanNet200")
SCENE, N, C, DIM, SEED = "scene0392_00", 237895, 57, 512, 20261107
COMMIT = "648b7d78ad5c526a0b116969b449c13a1b3dfb03"
REVISION = "04e013690070d405baf132c25825640fecf7091b"
SHA = {
    "weight": "3e56b14e634d195c3eb64083dd8b6bd09e97b1660aa7266d63b2c8b4ef9677fc",
    "clip": "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f",
    "vocabulary": "12b76d0006198d74ce7ad52e5eec0c021a287173a25144d6b34ba0a8c297e92f",
    "dev": "329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921",
    "commit": "1d2e9b970b9e4e83a6a92338de00376161dacc88e413de5ad28c4601d51446cc",
    "query": "958a789ae3215af90378bbb4122499f0d8762dea78f41f61eebe8893beeb9072",
    "coord": "ad577c6bd078664d13c0e26a5e8054188b936ac1eda17b370983da241ed9f2c6",
    "color": "d605b5ca2cee38116c9f68de8e19a250956b52d96bf7e7edfc2dc09c3a34ae50",
    "audit": "8a6837bb37fe9498bb8420630edeab24823aa58313f3301ac43e614d169d577f",
    "review": "be5fe6ad18b300fd6634c444bc5d22e156c24498ace02ae3fbeaf52efbe734ee",
    "archive": "3666780227b4e77276ac7fc001b4143cd07495d406b5bd4cd827dfd09f3e9916",
    "native": "65f4acefacb7db22e215bf75a3e242a9da891fb5a64139e82baf6b69ca581e89",
    "tokenizer": "67be02ae0d94112e9eb5e93321cbd7ecbd03f1167750f0f61b18851cc67cbec6",
    "bpe": "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a",
}
ARTIFACTS = frozenset({
    "inputs.npz", "preprocess.json", "native_operator_smoke.npz",
    "native_operator_smoke.json", "model_load.json", "checkpoint_auxiliary.npz",
    "model_before.json", "model_after.json", "text_embeddings.npz",
    "text_encoder.json", "voxel_outputs.npz", "outputs.npz", "runtime.json",
    "input_identity.json",
})
TOP = frozenset({"summary.json", "output_seal.json", "run.json", "progress.json"})
INPUT_KEYS = {"point_id", "grid", "features", "center", "grid_shift", "spatial_shape"}
OP_KEYS = {"grid", "features", "voxel_coords", "input_map", "output_map", "actual", "reference"}
VOXEL_KEYS = {"voxel_coords", "input_map", "output_map", "adapter_features"}
OUTPUT_KEYS = {"point_id", "scores", "prediction"}
TEXT_KEYS = {"tokens", "embeddings", "labels"}
AUX = {"task_head.cls_head.weight", "caption_head.caption_logit_scale", "global_step"}
RUNNERS = {"prepare_runtime.py", "smoke_native.py", "test_smoke.py"}
MODEL_CONFIG = dict(IN_CHANNEL=6, MID_CHANNEL=16, BLOCK_RESIDUAL=True,
                    BLOCK_REPS=2, NUM_BLOCKS=7, CUSTOM_SP1X1=True)
ADAPTER_CONFIG = dict(EVAL_ONLY=False, NUM_ADAPTER_LAYERS=2, TEXT_DIM=512,
                      LAST_NORM=True, FEAT_NORM=False)
SOURCE_FILES = {
    "pcseg/models/vision_backbones_3d/spconv_unet_indoor.py",
    "pcseg/models/model_utils/unet_blocks.py", "pcseg/utils/spconv_utils.py",
    "pcseg/models/adapter/vl_adapter.py", "pcseg/models/model_utils/basic_block_1d.py",
    "pcseg/external_libs/softgroup_ops/ops/functions.py",
    "pcseg/external_libs/softgroup_ops/ops/__init__.py",
    "tools/cfgs/scannet_models/zs/spconv_clip_caption_sparseunet16.yaml",
}
NATIVE_NAME = "softgroup_ops.cpython-38-x86_64-linux-gnu.so"
SYN_GRID = np.array([[0, 2, 7, 1], [0, 2, 7, 1], [0, 9, 1, 4],
                     [0, 0, 0, 0], [0, 9, 1, 4], [0, 2, 7, 1]], dtype=np.int64)
SYN_FEATURES = np.array([[1, 2, -3], [3, 4, 1], [10, 0, 2], [7, -5, 9],
                         [14, 4, 6], [8, 9, 5]], dtype=np.float32)


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_digest(value):
    value = np.ascontiguousarray(value)
    h = hashlib.sha256(json.dumps([str(value.dtype), list(value.shape)]).encode())
    h.update(value.tobytes())
    return h.hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key: " + key)
        result[key] = value
    return result


def invalid_constant(value):
    raise ValueError("nonfinite JSON constant: " + value)


def read_json(path):
    if Path(path).stat().st_size > 8 * 1024 * 1024:
        raise ValueError("oversized JSON: " + str(path))
    return json.loads(Path(path).read_text(encoding="utf-8"),
                      object_pairs_hook=unique_object, parse_constant=invalid_constant)


def signature(path):
    value = Path(path).stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


class Audit:
    def __init__(self, deadline=None):
        self.count, self.phase, self.sealed = 0, "start", False
        self.groups, self.hashes, self.signatures = collections.Counter(), {}, {}
        self.deadline = deadline

    def check(self, ok, name):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TimeoutError("55-second internal audit deadline")
        self.count += 1
        self.groups[self.phase] += 1
        if not bool(ok):
            raise AssertionError(self.phase + ": " + name)

    def exact(self, actual, expected, name):
        x, y = np.asarray(actual), np.asarray(expected)
        self.check(x.shape == y.shape and x.dtype == y.dtype
                   and x.tobytes(order="C") == y.tobytes(order="C"), name)

    def file(self, path, expected=None):
        path = Path(path)
        before = signature(path)
        actual = digest(path)
        self.check(signature(path) == before, "file changed while hashing: " + str(path))
        if expected is not None:
            self.check(valid_sha(expected) and actual == expected, "file SHA: " + str(path))
        self.hashes[str(path)] = actual
        self.signatures[str(path)] = before
        return actual

    def npz(self, path, keys):
        self.check(self.sealed, "all output hashes must pass before loading arrays")
        with np.load(path, allow_pickle=False) as archive:
            self.check(len(archive.files) == len(set(archive.files))
                       and set(archive.files) == set(keys), "exact NPZ keys: " + Path(path).name)
            arrays = {key: archive[key] for key in sorted(keys)}
        self.check(all(not value.dtype.hasobject for value in arrays.values()), "no object arrays")
        return arrays

    def stable(self):
        for path, before in self.signatures.items():
            self.check(signature(path) == before, "audited file changed: " + path)


def verify_seal(a, out, summary_sha, seal_sha):
    a.phase = "output_seal"
    a.file(out / "summary.json", summary_sha)
    a.file(out / "output_seal.json", seal_sha)
    summary, seal = read_json(out / "summary.json"), read_json(out / "output_seal.json")
    a.check(set(seal) == {"artifacts", "input_sha256", "runner_sha256",
                          "query_GT_read", "source_p0_read"}, "exact seal schema")
    a.check(set(seal["artifacts"]) == ARTIFACTS, "exact fourteen sealed artifacts")
    a.check(summary["artifact_sha256"] == seal["artifacts"]
            and summary["output_seal_sha256"] == seal_sha, "summary/seal binding")
    a.check(set(q.name for q in out.iterdir()) == ARTIFACTS | TOP
            and all(q.is_file() and not q.is_symlink() for q in out.iterdir()),
            "exact eighteen regular output files")
    for name in sorted(ARTIFACTS):
        a.file(out / name, seal["artifacts"][name])
    for name in ("run.json", "progress.json"):
        a.file(out / name)
    a.sealed = True
    return summary, seal


def runtime_files():
    names = set(SOURCE_FILES) | {"clip_tokenizer/__init__.py", NATIVE_NAME,
                                "clip_tokenizer/simple_tokenizer.py",
                                "clip_tokenizer/bpe_simple_vocab_16e6.txt.gz"}
    for name in SOURCE_FILES:
        if name.startswith("pcseg/"):
            for parent in PurePosixPath(name).parents:
                if str(parent) != ".":
                    names.add(str(parent / "__init__.py"))
    return names


def check_bindings(a, actual, expected):
    a.check(set(actual) == set(expected), "exact input path set; no extra GT/p0 bindings")
    for name, value in expected.items():
        a.check(valid_sha(value) and actual[name] == value, "input binding: " + name)


def verify_inputs(a, out, seal):
    a.phase = "input_identity"
    identity = read_json(out / "input_identity.json")
    a.check(identity["input_sha256"] == seal["input_sha256"], "identity/seal input map")
    a.check(identity["runner_sha256"] == seal["runner_sha256"]
            and set(seal["runner_sha256"]) == RUNNERS, "exact three runner bindings")
    for key, value in dict(scene=SCENE, seed=SEED, source_commit=COMMIT,
                           checkpoint_sha256=SHA["weight"], clip_sha256=SHA["clip"],
                           model_config=MODEL_CONFIG, adapter_config=ADAPTER_CONFIG).items():
        a.check(identity[key] == value, "fixed identity: " + key)
    for obj in (identity, seal):
        a.check(obj["query_GT_read"] is False and obj["source_p0_read"] is False,
                "saved no-GT/source-p0 declarations")
    a.check(identity["auxiliary_original20_class_head_used"] is False, "old head recorded unused")

    jobbase = ROOT / "jobs" / out.name
    launch_path = jobbase.with_suffix(".launch.json")
    job_path = jobbase.with_suffix(".json")
    a.file(launch_path)
    a.file(job_path)
    launch, job = read_json(launch_path), read_json(job_path)
    a.check(launch["gpu"] == 7 and launch["cpu_threads"] == 4
            and launch["wall_seconds"] == 180 and launch["outer_wall_seconds"] == 210
            and launch["automatic_next_stage"] is False, "saved dispatch budget/scope")
    a.check(set(launch["source_sha256"]) == RUNNERS | {"dispatch_smoke.py"}, "dispatch source set")
    for name in RUNNERS:
        a.check(launch["source_sha256"][name] == seal["runner_sha256"][name], "launch/runner: " + name)
    for name, value in launch["source_sha256"].items():
        a.file(ROOT / "code" / name, value)

    runtime = (ROOT / "runtime/regionplc_648b_v1").resolve()
    manifest_path = runtime / "runtime_manifest.json"
    a.check(set(launch["runtime_sha256"]) == {str(manifest_path)}, "one fixed private runtime manifest")
    manifest_sha = launch["runtime_sha256"][str(manifest_path)]
    a.file(manifest_path, manifest_sha)
    manifest = read_json(manifest_path)
    a.check(identity["runtime_manifest"] == manifest, "saved/full runtime manifest identity")
    expected_meta = dict(status="completed", source_commit=COMMIT, hf_revision=REVISION,
                         archive_sha256=SHA["archive"], source_review_sha256=SHA["review"],
                         asset_audit_sha256=SHA["audit"],
                         prepare_script_sha256=seal["runner_sha256"]["prepare_runtime.py"])
    for key, value in expected_meta.items():
        a.check(manifest[key] == value, "runtime metadata: " + key)
    a.check(set(manifest["files"]) == runtime_files(), "exact runtime file manifest")
    for name, value in {NATIVE_NAME: SHA["native"],
                        "clip_tokenizer/simple_tokenizer.py": SHA["tokenizer"],
                        "clip_tokenizer/bpe_simple_vocab_16e6.txt.gz": SHA["bpe"]}.items():
        a.check(manifest["files"][name]["runtime_sha256"] == value, "fixed recorded native/tokenizer SHA")

    paths = {
        "weight": ROOT / "assets/regionplc_648b_04e0_v2/sparseunet16_569.pth",
        "clip": ROOT / "assets/clip_b16_5806_v1/ViT-B-16.pt",
        "audit": ROOT / "assets/regionplc_648b_04e0_v2/asset_audit.json",
        "vocabulary": ROOT / "code/class_vocabulary.json", "dev": DEV / "run.json",
        "commit": DEV / "scenes" / SCENE / "commit.json",
        "query": DEV / "scenes" / SCENE / "query.npz",
        "coord": DATA / "train" / SCENE / "coord.npy",
        "color": DATA / "train" / SCENE / "color.npy",
    }
    paths = {key: path.resolve() for key, path in paths.items()}
    expected = {str(path): SHA[key] for key, path in paths.items()}
    expected.update({str((ROOT / "code" / name).resolve()): value
                     for name, value in seal["runner_sha256"].items()})
    expected[str(manifest_path)] = manifest_sha
    expected.update({str(runtime / name): row["runtime_sha256"]
                     for name, row in manifest["files"].items()})
    check_bindings(a, seal["input_sha256"], expected)
    # Rebind geometry, metadata and code. Do not reopen weights/native/source assets.
    for key in ("audit", "vocabulary", "dev", "commit", "query", "coord", "color"):
        a.file(paths[key], SHA[key])
    run, commit = read_json(paths["dev"]), read_json(paths["commit"])
    a.check(run["status"] == "completed" and run["identity"]["partition"] == "development"
            and run["identity"]["split"] == "train", "fixed DEV split")
    a.check(run["scene_commit_sha256"][SCENE] == SHA["commit"]
            and commit["files"]["query.npz"] == SHA["query"], "DEV/commit/query chain")
    a.check(commit["status"] == "committed" and commit["scene"] == SCENE
            and commit["n_points"] == N and commit["identity_sha256"] == run["identity_sha256"],
            "fixed full-scene identity")
    for key in ("coord", "color"):
        matches = [value for name, value in run["identity"]["query_input_sha256"].items()
                   if Path(name).resolve() == paths[key]]
        a.check(matches == [SHA[key]], "geometry bound to DEV: " + key)
    vocabulary = read_json(paths["vocabulary"])["ordered_labels"]
    a.check(len(vocabulary) == C and len(set(vocabulary)) == C
            and all(type(v) is str and v for v in vocabulary), "fixed 57 labels")
    return paths, vocabulary, read_json(paths["audit"]), manifest, runtime, launch, job


def official_inputs(coord, color):
    # Explicit f32 arithmetic, including mean and grid minimum, before int64 truncation.
    center = np.mean(coord, axis=0, dtype=np.float32)
    xyz = np.subtract(coord, center, dtype=np.float32)
    rgb = np.subtract(np.divide(color.astype(np.float32), np.float32(127.5)), np.float32(1))
    shifted = np.multiply(xyz, np.float32(50))
    minimum = np.min(shifted, axis=0)
    shifted = np.subtract(shifted, minimum, dtype=np.float32)
    grid = np.column_stack((np.zeros(len(coord), dtype=np.int64), shifted.astype(np.int64)))
    return dict(point_id=np.arange(len(coord), dtype=np.int64), grid=grid,
                features=np.concatenate((rgb, xyz), axis=1), center=center,
                grid_shift=minimum, spatial_shape=np.maximum(grid[:, 1:].max(0) + 1, 128)), rgb


def check_preprocess(a, coord, color, point_id, arrays, record):
    n = len(coord)
    a.check(n > 0 and coord.dtype == np.float32 and coord.shape == (n, 3), "raw f32 XYZ")
    a.check(color.shape == (n, 3) and np.isfinite(color).all()
            and np.all((color >= 0) & (color <= 255)) and np.isfinite(coord).all(), "finite raw XYZ/RGB")
    a.exact(point_id, np.arange(n, dtype=np.int64), "query original point IDs")
    expected, rgb = official_inputs(coord, color)
    a.check(set(arrays) == INPUT_KEYS, "exact six preprocessed arrays")
    for key, value in expected.items():
        a.exact(arrays[key], value, "official float32 preprocessing: " + key)
    a.check(record["array_sha256"] == {key: array_digest(value) for key, value in arrays.items()},
            "preprocessed array content hashes")
    fields = dict(original_points=n, center=expected["center"].tolist(), voxel_scale=50.,
                  float_path="float32 mean/center/multiply/min before int64 truncation",
                  feature_order="RGB then centered XYZ", raw_rgb_dtype=str(color.dtype),
                  spatial_shape=expected["spatial_shape"].tolist(),
                  rgb_range=[float(rgb.min()), float(rgb.max())])
    for key, value in fields.items():
        a.check(record[key] == value, "preprocess record: " + key)
    for key in ("axis_alignment", "crop", "augmentation", "x4_split", "GT_read", "source_p0_read"):
        a.check(record[key] is False, "preprocess scope: " + key)


def check_mapping(a, grid, voxel, index, rule):
    n, m = len(grid), len(voxel)
    a.check(grid.dtype == np.int64 and grid.shape == (n, 4) and n > 0
            and np.all(grid >= 0) and np.all(grid[:, 0] == 0), "one-batch nonnegative int64 grid")
    a.check(voxel.dtype == np.int64 and voxel.shape == (m, 4) and 0 < m <= n, "voxel coordinates")
    a.check(index.dtype == np.int32 and index.shape == (n,)
            and np.all((index >= 0) & (index < m)), "point-to-voxel index")
    a.check(rule.dtype == np.int32 and rule.ndim == 2 and rule.shape[0] == m
            and rule.shape[1] >= 2, "rulebook shape/dtype")
    counts = rule[:, 0].astype(np.int64)
    a.check(np.all((counts > 0) & (counts < rule.shape[1]))
            and int(counts.sum()) == n and int(counts.max()) + 1 == rule.shape[1], "active rule counts")
    mask = np.arange(rule.shape[1] - 1)[None, :] < counts[:, None]
    points = rule[:, 1:][mask].astype(np.int64)
    owners = np.repeat(np.arange(m), counts)
    a.check(np.all((points >= 0) & (points < n)), "rulebook original-point range")
    a.check(np.array_equal(np.bincount(points, minlength=n), np.ones(n, dtype=np.int64)),
            "every original point occurs exactly once")
    a.exact(index[points].astype(np.int64), owners, "rulebook owner agrees with input_map")
    a.exact(voxel[index], grid, "voxel_coords[input_map] equals original grid")
    a.check(len(np.unique(voxel, axis=0)) == m, "voxel coordinates unique")
    return dict(points=n, voxels=m, each_point_once=True, coordinate_identity=True,
                max_active=int(counts.max()))


def check_operator(a, arrays, record):
    a.exact(arrays["grid"], SYN_GRID, "fixed synthetic coordinates")
    a.exact(arrays["features"], SYN_FEATURES, "fixed synthetic features")
    mapping = check_mapping(a, arrays["grid"], arrays["voxel_coords"],
                            arrays["input_map"], arrays["output_map"])
    # Group independently by coordinate, without trusting the saved rule/reference.
    reference = np.stack([np.mean(SYN_FEATURES[np.all(SYN_GRID == key, axis=1)],
                                  axis=0, dtype=np.float64)
                          for key in arrays["voxel_coords"]]).astype(np.float32)
    for name in ("actual", "reference"):
        value = arrays[name]
        a.check(value.dtype == np.float32 and value.shape == reference.shape
                and np.isfinite(value).all(), "synthetic " + name + " finite/shape/dtype")
        a.check(np.allclose(value, reference, rtol=1e-6, atol=1e-6),
                "synthetic " + name + " versus independent coordinate means")
    a.check(np.allclose(arrays["actual"][arrays["input_map"]], reference[arrays["input_map"]],
                        rtol=1e-6, atol=1e-6), "synthetic inverse reconstruction")
    error = float(np.max(np.abs(arrays["actual"] - reference)))
    for key, value in mapping.items():
        a.check(record[key] == value, "synthetic mapping record: " + key)
    a.check(record["mode"] == 4 and record["passed"] is True
            and record["order_compared_by_coordinate"] is True
            and math.isclose(record["max_abs_error"], error, rel_tol=0, abs_tol=1e-12),
            "synthetic GPU saved record")
    return dict(**mapping, saved_GPU_mean_max_abs_error=error, independent_CPU_reference=True)


def check_text(a, arrays, labels):
    text, tokens = arrays["embeddings"], arrays["tokens"]
    a.check(text.dtype == np.float32 and text.shape == (C, DIM) and np.isfinite(text).all(),
            "finite f32 text57x512")
    norm_error = float(np.max(np.abs(np.linalg.norm(text.astype(np.float64), axis=1) - 1)))
    a.check(norm_error <= 2e-6, "57 text embeddings L2 normalized")
    a.check(arrays["labels"].shape == (C,) and arrays["labels"].dtype.kind in "US"
            and arrays["labels"].tolist() == labels, "fixed label order")
    a.check(tokens.dtype == np.int64 and tokens.shape == (C, 77)
            and np.all((tokens >= 0) & (tokens < 49408)), "standard token shape/range")
    a.check(np.all(tokens[:, 0] == 49406)
            and np.all(np.sum(tokens == 49406, axis=1) == 1)
            and np.all(np.sum(tokens == 49407, axis=1) == 1), "one SOT/EOT per label")
    for row in tokens:
        end = int(np.flatnonzero(row == 49407)[0])
        a.check(end >= 2 and np.all(row[end + 1:] == 0), "nonempty identity tokens and zero padding")
    return dict(text_norm_max_abs_error=norm_error, tokenization_reexecuted=False)


def check_scores(a, arrays, voxel, text, point_id):
    raw, index, rule = voxel["adapter_features"], voxel["input_map"], voxel["output_map"]
    scores, pred = arrays["scores"], arrays["prediction"]
    n, m = len(index), len(voxel["voxel_coords"])
    a.exact(arrays["point_id"], point_id, "output original-point identity")
    a.check(raw.dtype == np.float32 and raw.shape == (m, DIM)
            and np.isfinite(raw).all() and np.all(raw >= 0), "finite nonnegative final-ReLU adapter")
    a.check(text.dtype == np.float32 and text.shape == (C, DIM)
            and np.isfinite(text).all(), "score text matrix")
    a.check(scores.dtype == np.float32 and scores.shape == (n, C)
            and np.isfinite(scores).all(), "all original points have finite57 scores")
    a.check(pred.dtype == np.int16 and pred.shape == (n,), "prediction int16 shape")
    a.exact(pred, np.argmax(scores, axis=1).astype(np.int16), "prediction equals saved score argmax")
    saved_voxel = scores[rule[:, 1]]
    for start in range(0, n, 8192):
        end = min(start + 8192, n)
        a.exact(scores[start:end], saved_voxel[index[start:end]], "exact voxel-to-point inverse scores")

    # Independent float64 dot. gamma_512 bounds float32 accumulation roundoff,
    # including cancellation: do not apply a relative-only tolerance near zero.
    unit = 2.0 ** -24
    gamma = DIM * unit / (1 - DIM * unit)
    text64 = text.astype(np.float64).T
    absolute_text64 = np.abs(text64)
    max_error = max_fraction = 0.0
    ambiguous = disagree = 0
    for start in range(0, m, 4096):
        end = min(start + 4096, m)
        raw64 = raw[start:end].astype(np.float64)
        reference = raw64 @ text64
        absolute_sum = raw64 @ absolute_text64  # raw >= 0 was checked above.
        bound = (gamma + 8 * np.finfo(np.float64).eps) * absolute_sum + np.finfo(np.float32).tiny
        actual = saved_voxel[start:end].astype(np.float64)
        error = np.abs(actual - reference)
        a.check(np.isfinite(reference).all() and np.all(error <= bound),
                "saved voxel scores equal independent dot within f32 error bound")
        max_error = max(max_error, float(error.max()))
        max_fraction = max(max_fraction, float((error / bound).max()))
        winner = np.argmax(reference, axis=1)
        positions = np.arange(len(reference))
        competitor = reference + bound
        competitor[positions, winner] = -np.inf
        stable = reference[positions, winner] - bound[positions, winner] > competitor.max(axis=1)
        saved_winner = np.argmax(actual, axis=1)
        a.check(np.all(saved_winner[stable] == winner[stable]), "well-separated independent argmax")
        ambiguous += int((~stable).sum())
        disagree += int((saved_winner != winner).sum())
    return dict(original_points=n, voxel_points=m, scores_shape=list(scores.shape),
                prediction_counts=np.bincount(pred, minlength=C).tolist(),
                independent_dot_inverse_checked=True, dot_reference_dtype="float64",
                float32_accumulation_gamma=gamma, dot_max_abs_error=max_error,
                dot_max_fraction_of_error_bound=max_fraction,
                roundoff_ambiguous_voxels=ambiguous, reference_argmax_disagreements=disagree)


def fingerprint_sha(tensors):
    total = hashlib.sha256()
    for key, row in sorted(tensors.items()):
        total.update(json.dumps([key, row], sort_keys=True).encode())
    return total.hexdigest()


def check_fingerprint(a, value, name):
    a.check(set(value) == {"sha256", "tensors"} and len(value["tensors"]) > 0, name + " schema")
    for key, row in value["tensors"].items():
        a.check(set(row) == {"shape", "dtype", "sha256"}
                and type(row["shape"]) is list
                and all(type(v) is int and v >= 0 for v in row["shape"])
                and np.dtype(row["dtype"]).kind in "fiub" and valid_sha(row["sha256"]),
                name + " tensor metadata: " + key)
    a.check(value["sha256"] == fingerprint_sha(value["tensors"]), name + " aggregate SHA")


def check_state_pair(a, before, after, name):
    check_fingerprint(a, before, name)
    a.check(before == after, name + " saved before/after identical")


def verify_states(a, out, static_audit):
    a.phase = "saved_model_states"
    a.check(static_audit["commit"] == COMMIT and static_audit["hf_revision"] == REVISION,
            "previously audited checkpoint metadata identity")
    metadata = static_audit["checkpoint"]["state_mappings"]["model_state"]["tensor_metadata"]
    load = read_json(out / "model_load.json")
    a.check(load["total_keys"] == 413 and load["loaded_keys"] == 410
            and set(load["auxiliary_keys"]) == AUX and load["strict"] is True
            and load["automatic_transpose"] is False, "strict410 plus three declared auxiliary keys")
    a.check(len(metadata) == 413 and set(load["tensors"]) == set(metadata), "exact audited413 tensor keys")
    before, after = read_json(out / "model_before.json"), read_json(out / "model_after.json")
    check_state_pair(a, before, after, "native model")
    expected_loaded = {key for key in metadata if key.startswith(("backbone_3d.", "adapter."))}
    a.check(set(before["tensors"]) == expected_loaded and set(metadata) - expected_loaded == AUX,
            "exact native410 state keys; all auxiliary keys explained")
    groups = collections.Counter()
    dtype_map = {"torch.FloatStorage": ("torch.float32", "float32"),
                 "torch.LongStorage": ("torch.int64", "int64")}
    for key, meta in metadata.items():
        row = load["tensors"][key]
        torch_dtype, numpy_dtype = dtype_map[meta["storage"]["storage_type"]]
        group = key.split(".")[0] if key in expected_loaded else "auxiliary"
        groups[group] += 1
        a.check(row["allocation"] == group and row["shape"] == meta["shape"]
                and row["dtype"] == torch_dtype and valid_sha(row["sha256"]), "allocation/shape/dtype: " + key)
        if key in expected_loaded:
            a.check(before["tensors"][key] == dict(shape=meta["shape"], dtype=numpy_dtype,
                                                  sha256=row["sha256"]), "loaded/saved tensor identity: " + key)
    a.check(dict(groups) == {"backbone_3d": 396, "adapter": 14, "auxiliary": 3}, "396+14+3 allocation")
    aux = a.npz(out / "checkpoint_auxiliary.npz", AUX)
    for key, value in aux.items():
        row = load["tensors"][key]
        dtype = dtype_map[metadata[key]["storage"]["storage_type"]][1]
        a.check(list(value.shape) == row["shape"] and str(value.dtype) == dtype
                and np.isfinite(value).all()
                and hashlib.sha256(value.tobytes(order="C")).hexdigest() == row["sha256"],
                "saved auxiliary bytes: " + key)
    a.check(aux["task_head.cls_head.weight"].shape == (20, DIM)
            and aux["caption_head.caption_logit_scale"].shape == ()
            and aux["global_step"].shape == (1,), "declared auxiliary shapes")
    top = static_audit["checkpoint"]["top_level_metadata"]
    for key in ("epoch", "it", "version", "best_metric", "best_epoch"):
        a.check(type(load["top_metadata"][key]) is type(top[key])
                and load["top_metadata"][key] == top[key], "checkpoint metadata: " + key)
    a.check((top["epoch"], top["it"], top["best_epoch"], top["best_metric"])
            == (128, 19200, 120, 0.5629125833511353), "fixed training metadata")
    batchnorm = load["batchnorm"]
    a.check(len(batchnorm) > 0, "BN records present")
    for key, row in batchnorm.items():
        a.check(row == dict(eps=1e-4, momentum=.1), "official BN settings: " + key)
    loader = load["loader"]
    for key, value in dict(weights_only=False, map_location="cpu", restricted_pickle_module=True,
                           same_verified_readonly_handle=True, fallback=False).items():
        a.check(type(loader[key]) is type(value) and loader[key] == value, "saved loader scope: " + key)
    allowed = {"collections.OrderedDict", "torch._utils._rebuild_tensor_v2", "torch.FloatStorage",
               "torch.LongStorage", "numpy.dtype", "numpy.core.multiarray.scalar", "_codecs.encode"}
    a.check(set(loader["static_allowed_globals"]) == allowed
            and set(loader["observed_globals"]) == allowed - {"torch.FloatStorage", "torch.LongStorage"},
            "saved fixed legacy GLOBAL records")
    text = read_json(out / "text_encoder.json")
    check_state_pair(a, text["state_before"], text["state_after"], "CLIP text encoder")
    for key, value in dict(weight_sha256=SHA["clip"], encode_text_count=1, encode_image_count=0,
                           context_length=77, template="identity", token_dtype="int64", autocast=False).items():
        a.check(type(text[key]) is type(value) and text[key] == value, "text encoder record: " + key)
    a.check(set(text["jit_cuda_constants"]) <= {"cuda", "cuda:0"}, "recorded CLIP JIT device constants")
    return dict(native_state_sha256=before["sha256"], native_state_keys=len(expected_loaded),
                checkpoint_keys=len(metadata), clip_state_sha256=text["state_before"]["sha256"],
                clip_state_keys=len(text["state_before"]["tensors"]),
                unchanged_saved_state_records=True, checkpoint_reloaded=False,
                actual_weight_tensor_bytes_revalidated=False)


def verify_records(a, out, summary, seal, mapping, scores, states, runtime_root, launch, job):
    a.phase = "saved_terminal_and_scope"
    for key, value in dict(status="completed", completed=True, smoke_passed=True, scene=SCENE,
                           original_points=N, voxel_points=mapping["voxels"], scores_shape=[N, C],
                           forward_count=1, text_encode_count=1, operator_smoke_passed=True,
                           raw_adapter_L2=False, text_L2=True, logit_scale=1., model_unchanged=True,
                           RNG_state_restored=True, not_accuracy_result=True).items():
        a.check(type(summary[key]) is type(value) and summary[key] == value, "summary: " + key)
    a.check(summary["prediction_counts"] == scores["prediction_counts"]
            and summary["mapping"] == mapping
            and summary["model_state_sha256"] == states["native_state_sha256"], "summary recomputed statistics/state")
    for key in ("query_GT_read", "source_p0_read", "method_success", "formal_eligible",
                "unlock_locked_validation", "automatic_next_stage"):
        a.check(summary[key] is False, "summary false scope: " + key)
    a.check(0 < summary["forward_seconds"] <= summary["elapsed_seconds"] < summary["wall_seconds"] == 180,
            "saved forward/worker deadline")
    a.check(type(summary["peak_allocated_bytes"]) is int and type(summary["peak_reserved_bytes"]) is int
            and 0 < summary["peak_allocated_bytes"] <= summary["peak_reserved_bytes"], "saved peak counters")
    run, progress = read_json(out / "run.json"), read_json(out / "progress.json")
    a.check(run == progress and a.hashes[str(out / "run.json")] == a.hashes[str(out / "progress.json")],
            "identical terminal run/progress")
    expected = dict(status="completed", phase="finished_N7_A", index=1, total=1,
                    device="cuda:0", physical_gpu=7, cpu_threads=4, scene=SCENE, seed=SEED,
                    completed=True, smoke_passed=True, wall_seconds=180., query_GT_read=False,
                    source_p0_read=False, method_success=False, formal_eligible=False,
                    unlock_locked_validation=False)
    for key, value in expected.items():
        a.check(type(run[key]) is type(value) and run[key] == value, "terminal record: " + key)
    a.check(summary["elapsed_seconds"] <= run["elapsed_seconds"] < 180, "saved terminal write before deadline")
    a.check(job["status"] == "completed" and job["returncode"] == 0 and job["gpu"] == 7
            and 0 < job["elapsed_seconds"] <= launch["outer_wall_seconds"], "saved successful outer dispatch")
    a.check(math.isclose(job["finished_unix"] - job["started_unix"], job["elapsed_seconds"],
                        rel_tol=0, abs_tol=.01), "dispatch timestamp arithmetic")
    runtime = read_json(out / "runtime.json")
    for key, value in dict(torch="2.1.0+cu118", cuda="11.8", spconv="2.3.6",
                           physical_gpu=7, cpu_threads=4).items():
        a.check(runtime[key] == value, "saved runtime: " + key)
    a.check(runtime["python"].startswith("3.8.") and bool(runtime["gpu_uuid"])
            and bool(runtime["gpu_name"]), "saved interpreter/GPU identity")
    a.check(len(runtime["module_paths"]) > 0, "recorded private imports present")
    for name, value in runtime["module_paths"].items():
        path = Path(value)
        a.check((name == "pcseg" or name.startswith("pcseg.") or name == "softgroup_ops"
                 or name == "clip_tokenizer" or name.startswith("clip_tokenizer."))
                and runtime_root in path.parents and value in seal["input_sha256"], "recorded private module: " + name)
    return dict(worker_seconds=summary["elapsed_seconds"], forward_seconds=summary["forward_seconds"],
                dispatch_seconds=job["elapsed_seconds"], peak_allocated_bytes=summary["peak_allocated_bytes"],
                peak_reserved_bytes=summary["peak_reserved_bytes"], timing_memory_and_RNG="saved records only")


def audit_saved(a, args):
    out = Path(args.smoke_out).resolve()
    a.check(out.parent == (ROOT / "runs").resolve()
            and re.fullmatch(r"smoke_attempt[1-9][0-9]*", out.name) is not None, "fixed server smoke output root")
    summary, seal = verify_seal(a, out, args.summary_sha256, args.output_seal_sha256)
    paths, labels, static_audit, manifest, runtime, launch, job = verify_inputs(a, out, seal)
    a.phase = "official_preprocessing_and_original_points"
    arrays = a.npz(out / "inputs.npz", INPUT_KEYS)
    # query.npz may contain p0: only these two members are decompressed/accessed.
    with np.load(paths["query"], allow_pickle=False) as query:
        coord_query, ids = query["coord"], query["point_id"]
    coord = np.load(paths["coord"], allow_pickle=False)
    color = np.load(paths["color"], allow_pickle=False)
    a.check(coord.shape == (N, 3), "all237895 original points")
    a.exact(coord_query, coord, "raw/query coordinates byte-identical")
    check_preprocess(a, coord, color, ids, arrays, read_json(out / "preprocess.json"))
    del coord, coord_query, color
    a.phase = "saved_synthetic_GPU_operator"
    operator = check_operator(a, a.npz(out / "native_operator_smoke.npz", OP_KEYS),
                              read_json(out / "native_operator_smoke.json"))
    a.phase = "full_scene_voxel_mapping"
    voxel = a.npz(out / "voxel_outputs.npz", VOXEL_KEYS)
    mapping = check_mapping(a, arrays["grid"], voxel["voxel_coords"], voxel["input_map"], voxel["output_map"])
    a.phase = "text57"
    text = a.npz(out / "text_embeddings.npz", TEXT_KEYS)
    text_result = check_text(a, text, labels)
    a.phase = "independent_dot_and_inverse"
    scores = check_scores(a, a.npz(out / "outputs.npz", OUTPUT_KEYS), voxel, text["embeddings"], ids)
    del voxel, arrays, text
    states = verify_states(a, out, static_audit)
    records = verify_records(a, out, summary, seal, mapping, scores, states, runtime, launch, job)
    a.phase = "final_file_stability"
    a.stable()
    a.file(out / "summary.json", args.summary_sha256)
    a.file(out / "output_seal.json", args.output_seal_sha256)
    return dict(operator=operator, mapping=mapping, text=text_result, scores=scores,
                model_states=states, saved_runtime=records, sealed_artifact_count=len(ARTIFACTS),
                output_file_count=len(ARTIFACTS | TOP), input_binding_count=len(seal["input_sha256"]),
                runtime_manifest_file_count=len(manifest["files"]),
                evidence_scope={
                    "query_members_accessed": ["coord", "point_id"], "GT_read": False,
                    "source_p0_array_read": False, "model_imported_or_forwarded": False,
                    "historical_GT_or_p0_access_proven_absent": False,
                    "backbone_voxel_order_independently_replayed": False,
                    "real_scene_voxel_feature_means_saved": False,
                    "weights_native_and_source_assets_rescanned": False,
                    "asset_and_runtime_hashes": "fixed identities and sealed manifest bindings; no asset re-audit",
                    "model_state_loading_eval_RNG_timing": "static contract and saved records only",
                    "method_success": False, "formal_eligible": False,
                    "unlock_locked_validation": False, "not_accuracy_result": True,
                })


def synthetic_mapping(grid, permutation=None):
    voxel, index = np.unique(grid, axis=0, return_inverse=True)
    if permutation is not None:
        reverse = np.argsort(permutation)
        voxel, index = voxel[permutation], reverse[index]
    counts = np.bincount(index, minlength=len(voxel))
    rule = np.zeros((len(voxel), int(counts.max()) + 1), dtype=np.int32)
    rule[:, 0] = counts
    for v in range(len(voxel)):
        rule[v, 1:counts[v] + 1] = np.flatnonzero(index == v)
    return voxel, index.astype(np.int32), rule


def self_test(deadline):
    tests = []

    def case(name, action):
        action()
        tests.append(name)

    def rejected(action):
        try:
            action()
        except (AssertionError, ValueError):
            return
        raise AssertionError("corruption was not rejected")

    def fresh():
        return Audit(deadline)

    def operator_fixture():
        voxel, index, rule = synthetic_mapping(SYN_GRID, np.array([2, 0, 1]))
        means = np.stack([SYN_FEATURES[index == v].mean(0, dtype=np.float64)
                          for v in range(len(voxel))]).astype(np.float32)
        arrays = dict(grid=SYN_GRID.copy(), features=SYN_FEATURES.copy(), voxel_coords=voxel,
                      input_map=index, output_map=rule, actual=means.copy(), reference=means.copy())
        record = dict(points=6, voxels=3, each_point_once=True, coordinate_identity=True,
                      max_active=3, passed=True, mode=4, max_abs_error=0., order_compared_by_coordinate=True)
        return arrays, record

    op, oprecord = operator_fixture()
    case("operator_coordinate_order_and_numpy_mean", lambda: check_operator(fresh(), op, oprecord))
    for label, field, mutation in (
        ("duplicate_point_in_rule", "output_map", lambda v: v.__setitem__((0, 2), v[0, 1])),
        ("out_of_range_point", "output_map", lambda v: v.__setitem__((0, 1), 6)),
        ("wrong_inverse", "input_map", lambda v: v.__setitem__(0, (v[0] + 1) % 3)),
        ("wrong_voxel_coordinates", "voxel_coords", lambda v: v.__setitem__((0, 1), v[0, 1] + 1)),
        ("wrong_GPU_mean", "actual", lambda v: v.__setitem__((0, 0), v[0, 0] + .2)),
        ("forged_saved_reference", "reference", lambda v: v.__setitem__((0, 0), v[0, 0] + .2)),
    ):
        changed = {key: value.copy() for key, value in op.items()}
        mutation(changed[field])
        case("reject_" + label, lambda changed=changed: rejected(lambda: check_operator(fresh(), changed, oprecord)))
    wrong_dtype = {key: value.copy() for key, value in op.items()}
    wrong_dtype["input_map"] = wrong_dtype["input_map"].astype(np.int64)
    case("reject_index_dtype", lambda: rejected(lambda: check_operator(fresh(), wrong_dtype, oprecord)))

    coord = np.array([[1e7, 0, 0], [.25, 1.3, 2], [-1e7, 3.1, 4], [.5, 1.3, 2]], dtype=np.float32)
    color = np.array([[0, 127, 255], [255, 0, 128], [10, 20, 30], [1, 2, 3]], dtype=np.uint8)
    pre, rgb = official_inputs(coord, color)
    record = dict(original_points=4, center=pre["center"].tolist(), voxel_scale=50.,
                  float_path="float32 mean/center/multiply/min before int64 truncation",
                  feature_order="RGB then centered XYZ", raw_rgb_dtype="uint8",
                  spatial_shape=pre["spatial_shape"].tolist(), rgb_range=[float(rgb.min()), float(rgb.max())],
                  array_sha256={key: array_digest(value) for key, value in pre.items()})
    record.update({key: False for key in ("axis_alignment", "crop", "augmentation", "x4_split", "GT_read", "source_p0_read")})
    case("official_f32_preprocessing", lambda: check_preprocess(fresh(), coord, color, pre["point_id"], pre, record))
    wrong = {key: value.copy() for key, value in pre.items()}
    wrong["center"] = coord.mean(0, dtype=np.float64).astype(np.float32)
    case("fixture_distinguishes_f64_center", lambda: fresh().check(not np.array_equal(wrong["center"], pre["center"]), "f32/f64 fixture"))
    case("reject_f64_preprocessing", lambda: rejected(lambda: check_preprocess(fresh(), coord, color, pre["point_id"], wrong, record)))
    wrong = {key: value.copy() for key, value in pre.items()}
    wrong["features"] = wrong["features"][:, [3, 4, 5, 0, 1, 2]]
    case("reject_RGB_XYZ_reordering", lambda: rejected(lambda: check_preprocess(fresh(), coord, color, pre["point_id"], wrong, record)))
    case("reject_original_point_reordering", lambda: rejected(lambda: check_preprocess(fresh(), coord, color, pre["point_id"][::-1], pre, record)))

    rng = np.random.default_rng(1107)
    embedding = rng.normal(size=(C, DIM)).astype(np.float32)
    embedding /= np.linalg.norm(embedding, axis=1, keepdims=True)
    labels = ["synthetic_" + str(i) for i in range(C)]
    tokens = np.zeros((C, 77), dtype=np.int64)
    tokens[:, :3] = [49406, 320, 49407]
    text = dict(embeddings=embedding, labels=np.asarray(labels), tokens=tokens)
    case("text57_normalization_and_token_structure", lambda: check_text(fresh(), text, labels))
    bad = dict(text, embeddings=embedding * np.float32(2))
    case("reject_nonunit_text", lambda: rejected(lambda: check_text(fresh(), bad, labels)))
    bad = dict(text, labels=np.asarray(labels[::-1]))
    case("reject_class_order", lambda: rejected(lambda: check_text(fresh(), bad, labels)))
    raw = np.abs(rng.normal(size=(3, DIM))).astype(np.float32)
    voxel = {key: op[key].copy() for key in ("voxel_coords", "input_map", "output_map")}
    voxel["adapter_features"] = raw
    point_id = np.arange(6, dtype=np.int64)
    score = (raw @ embedding.T)[voxel["input_map"]]
    output = dict(point_id=point_id, scores=score, prediction=score.argmax(1).astype(np.int16))
    case("independent_dot_inverse_argmax", lambda: check_scores(fresh(), output, voxel, embedding, point_id))
    for label, field, mutation in (
        ("nonfinite_scores", "scores", lambda v: v.__setitem__((0, 0), np.nan)),
        ("wrong_prediction", "prediction", lambda v: v.__setitem__(0, (int(v[0]) + 1) % C)),
        ("broken_inverse", "scores", lambda v: v.__setitem__((0, 0), v[0, 0] + .1)),
    ):
        changed = {key: value.copy() for key, value in output.items()}
        mutation(changed[field])
        case("reject_" + label, lambda changed=changed: rejected(lambda: check_scores(fresh(), changed, voxel, embedding, point_id)))
    changed = {key: value.copy() for key, value in output.items()}
    changed["scores"] += np.float32(.2)
    changed["prediction"] = changed["scores"].argmax(1).astype(np.int16)
    case("reject_coherent_wrong_dot", lambda: rejected(lambda: check_scores(fresh(), changed, voxel, embedding, point_id)))
    tied_voxel = dict(voxel, adapter_features=np.zeros((3, DIM), dtype=np.float32))
    tied = dict(point_id=point_id, scores=np.zeros((6, C), dtype=np.float32), prediction=np.zeros(6, dtype=np.int16))
    case("zero_scores_argmax_first_class", lambda: check_scores(fresh(), tied, tied_voxel, embedding, point_id))

    rows = {"a.weight": dict(shape=[2, 3], dtype="float32", sha256="a" * 64),
            "b.counter": dict(shape=[], dtype="int64", sha256="b" * 64)}
    before = dict(tensors=rows, sha256=fingerprint_sha(rows))
    case("state_fingerprint_pair", lambda: check_state_pair(fresh(), before, before, "synthetic"))
    after = json.loads(json.dumps(before))
    after["tensors"]["a.weight"]["sha256"] = "c" * 64
    after["sha256"] = fingerprint_sha(after["tensors"])
    case("reject_changed_model_state", lambda: rejected(lambda: check_state_pair(fresh(), before, after, "synthetic")))
    case("reject_input_binding_change", lambda: rejected(lambda: check_bindings(fresh(), {"coord": "b" * 64}, {"coord": "a" * 64})))
    case("reject_extra_input_binding", lambda: rejected(lambda: check_bindings(fresh(), {"coord": "a" * 64, "extra": "b" * 64}, {"coord": "a" * 64})))

    with tempfile.TemporaryDirectory(prefix="n7_verify_synthetic_") as temporary:
        out = Path(temporary)
        for name in ARTIFACTS | {"run.json", "progress.json"}:
            (out / name).write_bytes(b"{}\n")
        seal = dict(artifacts={name: digest(out / name) for name in ARTIFACTS},
                    input_sha256={}, runner_sha256={}, query_GT_read=False, source_p0_read=False)
        def write_chain():
            (out / "output_seal.json").write_text(json.dumps(seal), encoding="utf-8")
            summary = dict(artifact_sha256=seal["artifacts"], output_seal_sha256=digest(out / "output_seal.json"))
            (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            return digest(out / "summary.json"), digest(out / "output_seal.json")
        summary_sha, seal_sha = write_chain()
        case("exact_seal_and_all_hashes", lambda: verify_seal(fresh(), out, summary_sha, seal_sha))
        case("reject_wrong_frozen_summary_SHA", lambda: rejected(lambda: verify_seal(fresh(), out, "0" * 64, seal_sha)))
        (out / "inputs.npz").write_bytes(b"changed\n")
        case("reject_artifact_byte_tamper", lambda: rejected(lambda: verify_seal(fresh(), out, summary_sha, seal_sha)))
        (out / "inputs.npz").write_bytes(b"{}\n")
        (out / "extra.json").write_bytes(b"{}\n")
        case("reject_extra_output", lambda: rejected(lambda: verify_seal(fresh(), out, summary_sha, seal_sha)))
        (out / "extra.json").unlink()
        old = seal["artifacts"].pop("inputs.npz")
        summary_sha, seal_sha = write_chain()
        case("reject_incomplete_resealed_set", lambda: rejected(lambda: verify_seal(fresh(), out, summary_sha, seal_sha)))
        seal["artifacts"]["inputs.npz"] = old
        seal["artifacts"]["../outside.npz"] = "a" * 64
        summary_sha, seal_sha = write_chain()
        case("reject_resealed_path_escape", lambda: rejected(lambda: verify_seal(fresh(), out, summary_sha, seal_sha)))
        (out / "duplicate.json").write_text('{"x":1,"x":2}', encoding="utf-8")
        case("reject_duplicate_JSON_keys", lambda: rejected(lambda: read_json(out / "duplicate.json")))
        with (out / "safe.npz").open("wb") as stream:
            np.savez(stream, point_id=np.arange(3, dtype=np.int64))
        case("reject_arrays_before_seal", lambda: rejected(lambda: fresh().npz(out / "safe.npz", {"point_id"})))
        sealed = fresh()
        sealed.sealed = True
        case("reject_wrong_NPZ_member_set", lambda: rejected(lambda: sealed.npz(out / "safe.npz", {"scores"})))
        with (out / "object.npz").open("wb") as stream:
            np.savez(stream, values=np.asarray([None], dtype=object))
        case("reject_pickle_object_array", lambda: rejected(lambda: sealed.npz(out / "object.npz", {"values"})))

    # Actual point-count/57-column stress fixture, with unique synthetic voxels.
    # No real scene, weights, p0, GT, or model is accessed by this test.
    m = 32768
    grid = np.zeros((N, 4), dtype=np.int64)
    index = (np.arange(N) % m).astype(np.int32)
    grid[:, 1] = index
    vox = grid[:m].copy()
    counts = np.bincount(index, minlength=m)
    rule = np.zeros((m, int(counts.max()) + 1), dtype=np.int32)
    rule[:, 0] = counts
    for k in range(int(counts.max())):
        rows_idx = np.flatnonzero(counts > k)
        rule[rows_idx, k + 1] = rows_idx + k * m
    raw = np.abs(rng.normal(size=(m, DIM))).astype(np.float32)
    big_voxel = dict(voxel_coords=vox, input_map=index, output_map=rule, adapter_features=raw)
    scores = (raw @ embedding.T)[index]
    ids = np.arange(N, dtype=np.int64)
    big_output = dict(point_id=ids, scores=scores, prediction=scores.argmax(1).astype(np.int16))
    case("full237895_mapping_once", lambda: check_mapping(fresh(), grid, vox, index, rule))
    case("full237895x57_dot_inverse", lambda: check_scores(fresh(), big_output, big_voxel, embedding, ids))
    return dict(synthetic_tests_passed=True, synthetic_test_count=len(tests), tests=tests,
                full_size_synthetic=dict(points=N, voxels=m, classes=C, adapter_dim=DIM),
                real_result_audited=False, passed=False)


def deadline_signal(signum, frame):
    raise TimeoutError("55-second internal audit deadline")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke-out")
    parser.add_argument("--summary-sha256")
    parser.add_argument("--output-seal-sha256")
    parser.add_argument("--output-json")
    args = parser.parse_args(argv)
    if args.self_test:
        if any((args.smoke_out, args.summary_sha256, args.output_seal_sha256, args.output_json)):
            parser.error("--self-test is separate and accepts no real-result/output arguments")
    elif not all((args.smoke_out, args.output_json, valid_sha(args.summary_sha256), valid_sha(args.output_seal_sha256))):
        parser.error("real audit needs --smoke-out, both frozen SHA256 values, and --output-json")
    report_path = None
    if not args.self_test:
        report_path = Path(args.output_json).resolve()
        if report_path.exists() or report_path.parent != (ROOT / "runs/audits").resolve():
            parser.error("output must be a new JSON in the fixed runs/audits directory")
        report_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    a = Audit(started + 55)
    result = dict(passed=False, status="running", mode="synthetic_self_test" if args.self_test else "saved_output_audit",
                  smoke_out=str(Path(args.smoke_out).resolve()) if args.smoke_out else None,
                  summary_sha256=args.summary_sha256, output_seal_sha256=args.output_seal_sha256,
                  verifier_sha256=digest(__file__), cpu_threads=4, internal_wall_seconds=55,
                  real_result_audited=False)
    timer = hasattr(signal, "setitimer") and hasattr(signal, "SIGALRM")
    if timer:
        signal.signal(signal.SIGALRM, deadline_signal)
        signal.setitimer(signal.ITIMER_REAL, 55)
    rc = 1
    try:
        if args.self_test:
            result.update(self_test(started + 55))
            result["status"] = "synthetic_checks_passed"
        else:
            result.update(audit_saved(a, args))
            a.check(time.monotonic() < started + 55, "final audit deadline")
            result.update(passed=True, status="passed", real_result_audited=True)
        rc = 0
    except Exception as error:
        result.update(passed=False, status="failed", error=dict(type=type(error).__name__,
                       message=str(error), phase=a.phase))
    finally:
        if timer:
            signal.setitimer(signal.ITIMER_REAL, 0)
    result.update(elapsed_seconds=time.monotonic() - started, assertion_count=a.count,
                  checks_by_phase=dict(a.groups), files_sha256_verified=len(a.hashes),
                  verified_file_hashes_manifest_sha256=hashlib.sha256(
                      json.dumps(a.hashes, sort_keys=True).encode()).hexdigest())
    if report_path is not None:
        with report_path.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        result["audit_json"] = str(report_path)
        result["audit_json_sha256"] = digest(report_path)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
