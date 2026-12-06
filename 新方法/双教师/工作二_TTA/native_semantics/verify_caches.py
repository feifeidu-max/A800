#!/usr/bin/env python3
"""Independent N7 saved-cache verification; NumPy/stdlib only, no model or fit.

Use source first, then native, once per successful cache. Both modes require
externally frozen manifest/seal hashes. Native replays PCG64/Sattolo, not inference.
--self-test never sets passed=true. Real audit output must be a fresh JSON file.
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

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
import numpy as np

HOP = Path("/duqifei/duqifei/fewshot/HOP3D")
ROOT = HOP / "dual_teacher_v4/work2_native_semantics_20261107"
SELECTIVE = HOP / "dual_teacher_v4/work2_selective_20261106/runs"
DATA = HOP / "data/ScanNet200"
POINTS, SCANS, ROOMS, CLASSES = 7135, 237, 191, 57
INTERNAL_SECONDS = 295
IDENTITY = ("scene", "point_id", "coord")
BANK_KEYS = set(IDENTITY) | {"feat", "label", "patch"}
TOP_FILES = {"manifest.json", "cache_seal.json", "run.json", "progress.json"}
ROOT_FILES = {
    "source": {"source_support.npz", "runtime.json", "input_identity.json", "model_state.json"},
    "native": {"native_support.npz", "runtime.json", "input_identity.json", "model_state.json",
               "model_load.json", "checkpoint_auxiliary.npz", "text_embeddings.npz", "text_encoder.json",
               "native_operator_smoke.npz", "native_operator_smoke.json", "native_cost.json"},
}
FIELDS = {
    "source": set(IDENTITY) | {"row_index", "prob", "feat"},
    "native": set(IDENTITY) | {"row_index", "scores", "shuffled_scores", "donor_id"},
}
SHA = {
    "bank": "ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42",
    "control": "0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a",
    "dev": "329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921",
    "source_code": "59a23039291654b3b1987eea60c7282b5986bd816cbe3404a68b394f0b7bec21",
    "native_code": "56fd0e640208f4b44cdf3a6952f77d3c73749e7a0b26effdcadf050d20f7d76e",
    "extractor": "1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360",
    "source_config": "4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2",
    "source_checkpoint": "9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65",
    "source_model": "a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b",
    "registration": "b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945",
    "native_checkpoint": "3e56b14e634d195c3eb64083dd8b6bd09e97b1660aa7266d63b2c8b4ef9677fc",
    "clip": "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f",
    "vocabulary": "12b76d0006198d74ce7ad52e5eec0c021a287173a25144d6b34ba0a8c297e92f",
    "asset_audit": "8a6837bb37fe9498bb8420630edeab24823aa58313f3301ac43e614d169d577f",
    "smoke_audit": "1ba4cd990623c13d286c2970fb27c6121ef4a08334b73e17e7bb6b253b91629a",
    "smoke_summary": "6f6b3fd09578bd0daf2344460c2e934cc0182b8bdfdd6c9a818953f1eea0341b",
    "smoke_seal": "56716f50d4deedc44aaf922dd244b83c51d56585a0a64ad245e8709570bd05b6",
    "native_model": "31d91ba0ff6a644067834c42d9af8093476c8403ac91d6c6faf6dd7cd99e99ed",
    "clip_model": "6ba125460df6f98f8dfe84f97635ceb20b46224769c90bb00cd144b5198e2a3d",
}
HELPERS = {
    "smoke_native.py": "398b0d7a11ea42c2eeac5d0c4e747dc0dd31c343f5178b425bf3b12685441355",
    "prepare_runtime.py": "b4539ec12a8bd5b702dfd9db049518abd173d84327b754710d19138724acb801",
    "test_smoke.py": "72631a3161f9353e33447cccafe0ba7bb62270c416458cb722f4416a882132f0",
}
SOURCE_CHECKPOINT = Path("/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth")
AUX = {"task_head.cls_head.weight", "caption_head.caption_logit_scale", "global_step"}


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def array_sha(value):
    value = np.ascontiguousarray(value)
    h = hashlib.sha256(json.dumps([str(value.dtype), list(value.shape)]).encode())
    h.update(value.tobytes())
    return h.hexdigest()


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key: " + key)
        result[key] = value
    return result


def bad_constant(value):
    raise ValueError("nonfinite JSON constant: " + value)


def read_json(path):
    if Path(path).stat().st_size > 32 * 1024 * 1024:
        raise ValueError("oversized JSON")
    return json.loads(Path(path).read_text(encoding="utf-8"),
                      object_pairs_hook=unique_pairs, parse_constant=bad_constant)


def signature(path):
    value = Path(path).stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


class Audit:
    def __init__(self, deadline=None):
        self.deadline, self.phase, self.scene, self.sealed = deadline, "start", None, False
        self.count = 0
        self.groups, self.hashes, self.stats = collections.Counter(), {}, {}
        self.permutation_scenes = self.permutation_points = self.overlap_donors = 0
        self.prob_max_error = 0.

    def check(self, condition, message):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TimeoutError("cache audit internal deadline")
        self.count += 1
        self.groups[self.phase] += 1
        if not bool(condition):
            raise AssertionError(self.phase + ("/" + self.scene if self.scene else "") + ": " + message)

    def exact(self, x, y, message):
        x, y = np.asarray(x), np.asarray(y)
        self.check(x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes(), message)

    def file(self, path, expected):
        path = Path(path)
        before = signature(path)
        value = digest(path)
        self.check(valid_sha(expected) and value == expected, "file SHA: " + str(path))
        self.check(signature(path) == before, "stable while hashing: " + str(path))
        self.hashes[str(path)], self.stats[str(path)] = value, before
        return value

    def observe(self, path):
        self.stats[str(path)] = signature(path)

    def npz(self, path, fields):
        self.check(self.sealed, "no array access before all output seal hashes pass")
        with np.load(path, allow_pickle=False) as archive:
            self.check(len(archive.files) == len(set(archive.files)) and set(archive.files) == set(fields),
                       "exact cache NPZ schema; labels/fit arrays forbidden")
            return {key: archive[key] for key in sorted(fields)}

    def stable(self):
        for path, before in self.stats.items():
            self.check(signature(path) == before, "audited file changed: " + path)


def read_identity_members(archive):
    """Selection is explicit: never decompress label, patch or historical feat."""
    return {key: archive[key] for key in IDENTITY}


def relative_file(a, root, name):
    p = PurePosixPath(name)
    a.check(isinstance(name, str) and not p.is_absolute() and p.as_posix() == name
            and ".." not in p.parts and ":" not in name and "\\" not in name, "safe sealed relative path")
    result = root / name
    a.check(root.resolve() in result.resolve().parents, "sealed path inside cache")
    return result


def verify_files(a, root, files, expected, extra=TOP_FILES):
    a.check(set(files) == set(expected), "exact sealed file set")
    actual = set()
    for path in root.rglob("*"):
        a.check(not path.is_symlink(), "no output symlinks")
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    a.check(actual == set(expected) | set(extra), "exact cache files; no partial/fit/label output")
    for name in sorted(files):
        a.file(relative_file(a, root, name), files[name])


def cache_headers(a, out, kind, manifest_sha, seal_sha):
    a.phase = "sealed_cache"
    a.file(out / "manifest.json", manifest_sha)
    a.file(out / "cache_seal.json", seal_sha)
    manifest, seal = read_json(out / "manifest.json"), read_json(out / "cache_seal.json")
    for key, value in dict(status="completed", completed=True, calibration_allowed=True,
                           scenes_completed=SCANS, labels_read=False, method_success=False,
                           formal_eligible=False, unlock_locked_validation=False).items():
        a.check(type(manifest[key]) is type(value) and manifest[key] == value, "final manifest: " + key)
    a.check(manifest["cache_seal_sha256"] == seal_sha and manifest["artifact_sha256"] == seal["files"],
            "externally pinned manifest/seal chain")
    a.check(seal["schema_version"] == 1 and seal["status"] == "sealed"
            and seal["cache_kind"] == kind and seal["complete_" + kind + "_support"] is True,
            "sealed kind/completeness")
    for key in ("labels_read", "calibration_executed", "method_success", "formal_eligible"):
        a.check(seal[key] is False, "seal scope: " + key)
    scenes = sorted(manifest["commits"])
    a.check(len(scenes) == SCANS and all(re.fullmatch(r"scene[0-9]{4}_[0-9]{2}", s) for s in scenes),
            "237 complete scene commits")
    expected = ROOT_FILES[kind] | {"scenes/" + s + "/" + f for s in scenes
                                  for f in (kind + "_rows.npz", "commit.json")}
    a.check(len(expected) == (478 if kind == "source" else 485), "478/485 exact sealed count")
    verify_files(a, out, seal["files"], expected)
    for name in ("run.json", "progress.json"):
        a.observe(out / name)
    a.sealed = True
    a.check(manifest[kind + "_support_sha256"] == seal["files"][kind + "_support.npz"], "final NPZ hash bound")
    return manifest, seal, scenes


def bank_identity(a, scenes):
    a.phase = "bank_identity_only"
    bank_path, memory_path = SELECTIVE / "bank/manifest.json", SELECTIVE / "bank/control_memory.npz"
    a.file(bank_path, SHA["bank"])
    a.file(memory_path, SHA["control"])
    bank = read_json(bank_path)
    a.check(bank["status"] == "completed" and bank["control_memory_sha256"] == SHA["control"]
            and bank["control_nodes"] == POINTS, "fixed bank identity")
    with np.load(memory_path, allow_pickle=False) as archive:
        a.check(len(archive.files) == 6 and set(archive.files) == BANK_KEYS, "six-member bank schema")
        memory = read_identity_members(archive)
    scan, ids, coord = (memory[k] for k in IDENTITY)
    a.check(scan.shape == ids.shape == (POINTS,) and scan.dtype.kind == "U"
            and ids.dtype == np.int64 and np.all(ids >= 0), "bank scene/id axes")
    a.check(coord.shape == (POINTS, 3) and coord.dtype == np.float32 and np.isfinite(coord).all(), "bank coord axes")
    a.check(len(set(zip(scan.tolist(), ids.tolist()))) == POINTS, "unique scan/point identities")
    a.check(sorted(np.unique(scan).tolist()) == scenes and len({s[:9] for s in scenes}) == ROOMS,
            "237 scans/191 physical rooms")
    records = {r["scene"]: r for r in bank["scene_records"]}
    a.check(len(records) == len(bank["scene_records"]) == SCANS and set(records) == set(scenes)
            and set(bank["memory_scenes"]) == set(scenes), "bank scene inventory")
    rows = {}
    for scene in scenes:
        indices = np.flatnonzero(scan == scene)
        checks = records[scene]["checks"]
        n = checks["raw_points"]
        a.check(type(n) is int and n >= 2 and checks["point_id_is_raw_row"] is True
                and np.all(ids[indices] < n), "raw scene point identity: " + scene)
        rows[scene] = dict(indices=indices, raw_points=n)
    return bank, memory, rows


def source_seed(scene):
    return int(canonical_sha([20261106, "train", scene])[:8], 16)


def permutation_seed(scene):
    value = "20261107|N7|fullscene_derangement|train|" + scene
    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:8], "big")


def replay_permutation(a, scene, n):
    """Scalar PCG64 draws preserve the frozen per-step bounded-integer stream."""
    rng = np.random.Generator(np.random.PCG64(permutation_seed(scene)))
    order = np.arange(n, dtype=np.int64)
    draw = rng.integers
    for i in range(n - 1, 0, -1):
        j = int(draw(0, i))
        order[i], order[j] = order[j], order[i]
        if i % 65536 == 0:
            a.check(True, "permutation replay deadline")
    a.check(np.all(order != np.arange(n)) and np.all(np.bincount(order, minlength=n) == 1),
            "replayed permutation bijective without fixed points")
    return order


def bind_expected(a, target, path, value):
    name = str(Path(path).resolve())
    a.check(valid_sha(value) and (name not in target or target[name] == value), "consistent expected input binding")
    target[name] = value


def verify_provenance(a, out, kind, manifest, seal, bank, scenes, rows):
    a.phase = "saved_input_bindings"
    identity, provenance = manifest["identity"], read_json(out / "input_identity.json")
    identity_sha = canonical_sha(identity)
    a.check(manifest["identity_sha256"] == identity_sha, "canonical cache identity hash")
    a.check(provenance["input_sha256"] == manifest["input_sha256"]
            and provenance["all_inputs_unchanged"] is True and provenance["scene_point_row_identity"] is True
            and provenance["labels_read"] is False, "saved input identity consistency")
    recorded_inputs, expected = manifest["input_sha256"], {}
    bind_expected(a, expected, SELECTIVE / "bank/manifest.json", SHA["bank"])
    bind_expected(a, expected, SELECTIVE / "bank/control_memory.npz", SHA["control"])
    a.check(identity["bank_manifest_sha256"] == SHA["bank"] and identity["control_memory_sha256"] == SHA["control"], "bank bound to cache")
    planned = identity["scenes"]
    a.check(len(planned) == SCANS and [r["scene"] for r in planned] == scenes, "canonical scene order")
    for scene, row in zip(scenes, planned):
        a.check(row["raw_points"] == rows[scene]["raw_points"]
                and row["bank_rows"] == rows[scene]["indices"].tolist(), "fixed bank scene rows: " + scene)
        keys = ("coord", "color", "normal") if kind == "source" else ("coord", "color")
        a.check(set(row["geometry_sha256"]) == set(keys), "geometry hash keys")
        paths = {}
        for name in keys:
            path = (DATA / "train" / scene / (name + ".npy")).resolve()
            bind_expected(a, expected, path, row["geometry_sha256"][name])
            paths[name] = str(path)
        if kind == "source":
            a.check(row["seed"] == source_seed(scene), "source per-scene canonical seed")
        else:
            a.check(row["paths"] == paths, "native geometry paths")
        rows[scene]["plan"] = row
        rows[scene]["coord_path"] = Path(paths["coord"])

    code_key = "source_sha256" if kind == "source" else "code_sha256"
    code = identity[code_key]
    names = {"cache_" + kind + ".py", "test_cache_" + kind + ".py"}
    a.check(set(code) == names and code["cache_" + kind + ".py"] == SHA[kind + "_code"], "frozen producer version")
    for name, value in code.items():
        path = ROOT / "code" / name
        bind_expected(a, expected, path, value)
        a.file(path, value)

    if kind == "source":
        for key, value in dict(dev_run_sha256=SHA["dev"], extractor_sha256=SHA["extractor"],
                               config_sha256=SHA["source_config"], checkpoint_sha256=SHA["source_checkpoint"],
                               model_state_sha256=SHA["source_model"], seed=20261106).items():
            a.check(identity[key] == value, "source identity: " + key)
        for key, value in dict(config_sha256=SHA["source_config"], checkpoint_sha256=SHA["source_checkpoint"],
                               feature_io_sha256=SHA["extractor"], model_sha256_before=SHA["source_model"],
                               model_sha256_after=SHA["source_model"], seed=20261106, num_classes=57, num_base=12).items():
            a.check(bank[key] == value, "bank source identity: " + key)
        dev_path = SELECTIVE / "dev/run.json"
        a.file(dev_path, SHA["dev"])
        dev = read_json(dev_path)
        a.check(dev["status"] == "completed" and dev["identity"]["bank_manifest_sha256"] == SHA["bank"]
                and dev["identity"]["partition"] == "development"
                and dev["model_sha256_before"] == dev["model_sha256_after"] == SHA["source_model"], "DEV binding, no DEV arrays read")
        for path, value in ((dev_path, SHA["dev"]), (SOURCE_CHECKPOINT, SHA["source_checkpoint"]),
                            (HOP / "dual_teacher_v4/work2/cfg_regis1.py", SHA["source_config"]),
                            (HOP / "dual_teacher_v4/work2_joint_20261106/code/feature_io.py", SHA["extractor"])):
            bind_expected(a, expected, path, value)
        registration = [p for p, h in recorded_inputs.items() if h == SHA["registration"]]
        a.check(len(registration) == 1, "one fixed support-registration hash binding")
        bind_expected(a, expected, registration[0], SHA["registration"])
        for relative, value in bank["source_sha256"].items():
            p = PurePosixPath(relative)
            a.check(not p.is_absolute() and ".." not in p.parts, "safe recorded source path")
            bind_expected(a, expected, HOP / relative, value)
        expected_seal_identity = dict(control_memory_sha256=SHA["control"], bank_manifest_sha256=SHA["bank"],
            dev_run_sha256=SHA["dev"], source_checkpoint_sha256=SHA["source_checkpoint"],
            source_config_sha256=SHA["source_config"], source_model_state_sha256=SHA["source_model"],
            extractor_sha256=SHA["extractor"], seed=20261106, identity_sha256=identity_sha)
        a.check(seal["input_identity"] == expected_seal_identity, "source seal identity")
        a.check(manifest["support_points"] == POINTS and manifest["scans"] == SCANS
                and manifest["physical_rooms"] == ROOMS and manifest["all_rows_written_once"] is True,
                "complete source support rows")
        for key in ("query_GT_read", "development_arrays_read", "native_runtime_imported"):
            a.check(manifest[key] is False, "source scope: " + key)
    else:
        a.check(manifest["cache_kind"] == "native" and manifest["scenes_total"] == SCANS
                and manifest["support_rows_all_written_once"] is True, "complete native support rows")
        for key, value in dict(native_checkpoint_sha256=SHA["native_checkpoint"], clip_checkpoint_sha256=SHA["clip"],
                               vocabulary_sha256=SHA["vocabulary"], asset_audit_sha256=SHA["asset_audit"],
                               seed=20261107, helper_sha256=HELPERS, labels_read=False, source_p0_read=False,
                               smoke_audit_sha256=SHA["smoke_audit"], smoke_output_seal_sha256=SHA["smoke_seal"],
                               smoke_summary_sha256=SHA["smoke_summary"], smoke_model_state_sha256=SHA["native_model"]).items():
            a.check(identity[key] == value, "native identity: " + key)
        a.check(provenance["input_identity"] == identity and provenance["identity_sha256"] == identity_sha
                and provenance["source_p0_read"] is False and provenance["coord_bitwise_equal"] is True
                and provenance["shuffle_scenes"] == manifest["shuffle_scenes"], "native sealed provenance")
        a.check(seal["input_identity"] == dict(identity, identity_sha256=identity_sha,
                                               shuffle_scenes=manifest["shuffle_scenes"]), "native seal identity")
        a.check(set(manifest["shuffle_scenes"]) == set(scenes), "all237 permutation records")
        for name, value in HELPERS.items():
            bind_expected(a, expected, ROOT / "code" / name, value)
        native_runtime = ROOT / "runtime/regionplc_648b_v1"
        runtime_path = native_runtime / "runtime_manifest.json"
        a.file(runtime_path, identity["runtime_manifest_sha256"])
        runtime_manifest = read_json(runtime_path)
        bind_expected(a, expected, runtime_path, identity["runtime_manifest_sha256"])
        for name, row in runtime_manifest["files"].items():
            p = PurePosixPath(name)
            a.check(not p.is_absolute() and ".." not in p.parts, "safe runtime metadata path")
            bind_expected(a, expected, native_runtime / name, row["runtime_sha256"])
        for path, value in ((ROOT / "assets/regionplc_648b_04e0_v2/sparseunet16_569.pth", SHA["native_checkpoint"]),
                            (ROOT / "assets/clip_b16_5806_v1/ViT-B-16.pt", SHA["clip"]),
                            (ROOT / "assets/regionplc_648b_04e0_v2/asset_audit.json", SHA["asset_audit"]),
                            (ROOT / "code/class_vocabulary.json", SHA["vocabulary"])):
            bind_expected(a, expected, path, value)
        smoke = (ROOT / "runs/smoke_attempt2").resolve()
        a.check(identity["smoke_out"] == str(smoke), "fixed successful A2 origin")
        # Reuse the completed A audit/seal as small identity evidence, not another A audit.
        for path, value in ((ROOT / "runs/audits/smoke_attempt2_audit.json", SHA["smoke_audit"]),
                            (smoke / "summary.json", SHA["smoke_summary"]), (smoke / "output_seal.json", SHA["smoke_seal"])):
            bind_expected(a, expected, path, value)
        a.file(smoke / "output_seal.json", SHA["smoke_seal"])
        smoke_seal = read_json(smoke / "output_seal.json")
        for name, value in smoke_seal["artifacts"].items():
            bind_expected(a, expected, smoke / name, value)
    a.check(recorded_inputs == expected, "exact fixed input bindings, including saved geometry hashes")
    return provenance


def check_payload(a, kind, payload, memory, rows, n_raw=None):
    a.check(set(payload) == FIELDS[kind], "exact label-free payload fields")
    a.exact(payload["row_index"], rows, "canonical bank row_index")
    for name in IDENTITY:
        a.exact(payload[name], memory[name][rows], "canonical bank row identity: " + name)
    n = len(rows)
    if kind == "source":
        prob, feat = payload["prob"], payload["feat"]
        a.check(prob.dtype == np.float32 and prob.shape == (n, CLASSES) and np.isfinite(prob).all()
                and np.all((prob >= 0) & (prob <= 1)), "finite float32 probability Nx57")
        error = float(np.max(np.abs(prob.sum(axis=1, dtype=np.float64) - 1)))
        a.check(error <= 1e-5, "probability row sums within fixed f32 tolerance")
        a.prob_max_error = max(a.prob_max_error, error)
        a.check(feat.dtype == np.float32 and feat.shape == (n, 256) and np.isfinite(feat).all(),
                "finite same-pass feature Nx256; no old-bank feature equality gate")
    else:
        for name in ("scores", "shuffled_scores"):
            v = payload[name]
            a.check(v.dtype == np.float32 and v.shape == (n, CLASSES) and np.isfinite(v).all(), "finite57 " + name)
        donor = payload["donor_id"]
        a.check(donor.dtype == np.int64 and donor.shape == (n,) and np.all(donor >= 0)
                and np.all(donor != payload["point_id"]), "no negative/fixed-point donors")
        if n_raw is not None:
            a.check(np.all(donor < n_raw) and len(np.unique(donor)) == n, "in-scene unique donor IDs")


def check_raw_selected(a, memory, rows, path, n):
    a.observe(path)
    raw = np.load(path, mmap_mode="r", allow_pickle=False)
    try:
        a.check(raw.dtype == np.float32 and raw.shape == (n, 3), "raw coord mmap header")
        a.exact(np.asarray(raw[memory["point_id"][rows]]), memory["coord"][rows], "selected raw coords byte-identical to bank")
    finally:
        if getattr(raw, "_mmap", None) is not None:
            raw._mmap.close()
    a.check(signature(path) == a.stats[str(path)], "selected raw coord stable during access")


def nonnegative(a, value, name, positive=False):
    a.check(type(value) in (int, float) and math.isfinite(value) and (value > 0 if positive else value >= 0), name)


def check_shuffle(a, scene, n, ids, donors, meta, numpy_version):
    a.check(meta["raw_points"] == n and meta["seed"] == permutation_seed(scene)
            and meta["algorithm"] == "Sattolo" and meta["bit_generator"] == "PCG64"
            and meta["numpy_version"] == numpy_version and valid_sha(meta["mapping_sha256"]), "fixed permutation metadata")
    order = replay_permutation(a, scene, n)
    a.check(hashlib.sha256(order.tobytes()).hexdigest() == meta["mapping_sha256"], "full-scene replay mapping SHA")
    a.exact(donors, order[ids], "selected donors equal independent full-scene permutation")
    a.permutation_scenes += 1
    a.permutation_points += n


def verify_scenes(a, out, kind, manifest, seal, memory, plans, runtime):
    final = a.npz(out / (kind + "_support.npz"), FIELDS[kind])
    check_payload(a, kind, final, memory, np.arange(POINTS, dtype=np.int64))
    seen = np.zeros(POINTS, dtype=np.uint8)
    costs = manifest["scene_costs"]
    a.check([r["scene"] for r in costs] == sorted(plans), "all scene costs in fixed order")
    started = time.monotonic()
    for ordinal, scene in enumerate(sorted(plans)):
        a.phase, a.scene = "scene_rows_and_saved_evidence", scene
        plan = plans[scene]
        indices, n = plan["indices"], plan["raw_points"]
        saved_plan = plan["plan"]
        record = read_json(out / "scenes" / scene / "commit.json")
        item = manifest["commits"][scene]
        filename = "scenes/" + scene + "/" + kind + "_rows.npz"
        a.check(item == dict(directory="scenes/" + scene,
                             **{kind + "_rows_sha256": seal["files"][filename]},
                             commit_sha256=seal["files"]["scenes/" + scene + "/commit.json"]), "scene commit index/seal binding")
        common = dict(status="committed", scene=scene, split="train", identity_sha256=manifest["identity_sha256"],
                      bank_rows=indices.tolist(), raw_points=n, selected_points=len(indices), coord_bitwise_equal=True,
                      labels_read=False, same_forward=True, model_state_sha256=SHA[kind + "_model"])
        for name, value in common.items():
            a.check(type(record[name]) is type(value) and record[name] == value, "scene record: " + name)
        a.check(record[kind + "_rows_sha256"] == seal["files"][filename], "scene rows hash")
        part = a.npz(out / filename, FIELDS[kind])
        check_payload(a, kind, part, memory, indices, n)
        a.check(not seen[indices].any(), "no repeated aggregate row assignment")
        for name in FIELDS[kind]:
            a.exact(part[name], final[name][indices], "scene/final NPZ byte equality: " + name)
        seen[indices] += 1
        check_raw_selected(a, memory, indices, plan["coord_path"], n)
        cost = costs[ordinal]
        if kind == "source":
            a.check(record["geometry_sha256_before"] == record["geometry_sha256_after"] == saved_plan["geometry_sha256"],
                    "saved before/after geometry bindings")
            a.check(record["role"] == "source_support" and record["seed"] == source_seed(scene)
                    and record["source_sha256"] == manifest["identity"]["source_sha256"], "source scene provenance")
            checks = record["extractor_checks"]
            for name, value in dict(same_forward=True, query_gt_loaded=False, point_id_is_raw_row=True,
                                    amp=False, scene_seed=source_seed(scene), raw_points=n).items():
                a.check(type(checks[name]) is type(value) and checks[name] == value, "saved source check: " + name)
            a.check(checks["min_point_visits"] >= 1, "saved complete source fragment coverage")
            a.check(cost == dict(scene=scene, wall_seconds=record["elapsed_seconds"], **record["extractor_timings"]),
                    "source saved costs agree")
            nonnegative(a, record["elapsed_seconds"], "source recorded elapsed", positive=True)
        else:
            a.check(record["geometry_sha256"] == saved_plan["geometry_sha256"], "saved native geometry bindings")
            for name, value in dict(source_p0_read=False, forward_count=1, model_unchanged=True,
                                    RNG_state_restored=True, seed=20261107, AMP=False, raw_adapter_L2=False,
                                    text_L2=True, logit_scale=1., whole_vectors_moved=True, score_equality_rejected=False).items():
                a.check(type(record[name]) is type(value) and record[name] == value, "native saved scope: " + name)
            a.check(record["shuffle"] == manifest["shuffle_scenes"][scene], "permutation metadata retained")
            a.phase = "independent_full_scene_permutation"
            check_shuffle(a, scene, n, part["point_id"], part["donor_id"], record["shuffle"], runtime["numpy"])
            a.phase = "scene_rows_and_saved_evidence"
            # Only donor vectors also present among saved support rows can be checked numerically.
            lookup = {int(point): index for index, point in enumerate(part["point_id"])}
            overlap = [(i, lookup[int(d)]) for i, d in enumerate(part["donor_id"]) if int(d) in lookup]
            if overlap:
                selected, donor_rows = np.asarray(overlap, dtype=np.int64).T
                a.exact(part["shuffled_scores"][selected], part["scores"][donor_rows], "whole57 donor vectors at saved support intersections")
                a.overlap_donors += len(overlap)
            mapping, preprocess = record["mapping"], record["preprocess"]
            a.check(mapping["points"] == n and mapping["voxels"] == record["voxels"]
                    and 0 < record["voxels"] <= n and mapping["each_point_once"] is True
                    and mapping["coordinate_identity"] is True and mapping["max_active"] >= 1, "saved native mapping evidence")
            a.check(preprocess["original_points"] == n and preprocess["voxel_scale"] == 50.
                    and preprocess["feature_order"] == "RGB then centered XYZ"
                    and preprocess["float_path"] == "float32 mean/center/multiply/min before int64 truncation",
                    "saved official f32 preprocessing")
            for key in ("axis_alignment", "crop", "augmentation", "x4_split", "GT_read", "source_p0_read"):
                a.check(preprocess[key] is False, "saved preprocessing scope: " + key)
            a.check(np.asarray(preprocess["center"]).shape == (3,) and np.isfinite(preprocess["center"]).all()
                    and np.asarray(preprocess["spatial_shape"]).shape == (3,) and min(preprocess["spatial_shape"]) >= 128
                    and -1 <= preprocess["rgb_range"][0] <= preprocess["rgb_range"][1] <= 1, "saved preprocessing ranges")
            a.check(set(preprocess["array_sha256"]) == {"point_id", "grid", "features", "center", "grid_shift", "spatial_shape"}
                    and all(valid_sha(v) for v in preprocess["array_sha256"].values()), "saved preprocessing array bindings")
            for key in ("input_map_sha256", "voxel_coords_sha256", "rulebook_sha256"):
                a.check(valid_sha(record[key]), "saved full mapping hash: " + key)
            for key in ("forward_seconds", "extract_seconds", "shuffle_seconds"):
                nonnegative(a, record[key], "native saved " + key, positive=True)
            a.check(0 < record["peak_allocated_bytes"] <= record["peak_reserved_bytes"], "saved scene peak memory")
            for key in ("raw_points", "selected_points", "shuffle_seconds", "forward_seconds", "peak_allocated_bytes", "peak_reserved_bytes"):
                a.check(cost[key] == record[key], "native cost/commit binding: " + key)
            a.check(cost["wall_seconds"] >= record["forward_seconds"], "native wall/forward counters")
    a.scene = None
    a.check(np.all(seen == 1), "all7135 rows assigned once and complete")
    return dict(scenes=SCANS, support_rows=POINTS, physical_rooms=ROOMS,
                scene_validation_seconds=time.monotonic() - started,
                probability_sum_max_abs_error=a.prob_max_error if kind == "source" else None,
                replayed_permutation_scenes=a.permutation_scenes, replayed_permutation_points=a.permutation_points,
                donor_vectors_checked_at_support_intersections=a.overlap_donors)


def fingerprint(a, state, expected, name):
    a.check(set(state) == {"sha256", "tensors"} and state["sha256"] == expected, name + " fixed state SHA")
    total = hashlib.sha256()
    for key, row in sorted(state["tensors"].items()):
        a.check(set(row) == {"shape", "dtype", "sha256"} and valid_sha(row["sha256"])
                and type(row["shape"]) is list and all(type(x) is int and x >= 0 for x in row["shape"]), name + " tensor record")
        total.update(json.dumps([key, row], sort_keys=True).encode())
    a.check(total.hexdigest() == expected, name + " aggregate fingerprint")


def execution_record(a, state, source=False):
    a.check(set(state) == {"rng", "backend"}, "saved execution state schema")
    rng = state["rng"]
    a.check(set(rng) == {"python", "numpy", "torch_cpu", "torch_cuda"}, "saved RNG streams")
    for key, value in rng.items():
        a.check(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{%d}" % (128 if key == "numpy" else 64), value) is not None,
                "saved RNG fingerprint: " + key)
    a.check(state["backend"]["default_dtype"] == "torch.float32", "saved default f32 dtype")
    if source:
        a.check(state["backend"]["cpu_threads"] == 4, "saved source CPU4")


def verify_state_records(a, out, kind, manifest, runtime):
    a.phase = "saved_model_RNG_costs"
    state = read_json(out / "model_state.json")
    a.check(state["before"] == state["after"] == SHA[kind + "_model"]
            and state["parameters_and_buffers_unchanged"] is True, "saved unchanged model state")
    if kind == "source":
        a.check(manifest["model_state_before"] == manifest["model_state_after"] == SHA["source_model"]
                and runtime["source_model_state"] == SHA["source_model"] and runtime["seed"] == 20261106
                and runtime["native_model_loaded"] is False, "source-only model provenance")
        a.check(state["RNG_backend_before"] == state["RNG_backend_after"] == runtime["initial"], "saved source RNG/backend unchanged")
        execution_record(a, state["RNG_backend_before"], source=True)
        for name, path in runtime["module_paths"].items():
            a.check((name == "pointcept" or name.startswith("pointcept.")) and HOP.resolve() in Path(path).parents,
                    "saved source import path")
        return dict(model_state_sha256=SHA["source_model"], saved_state_unchanged=True,
                    historical_feature_equality_required=False)
    a.check(manifest["model_state_sha256_before"] == manifest["model_state_sha256_after"] == SHA["native_model"]
            and manifest["model_unchanged"] is True and runtime["source_model_loaded"] is False
            and runtime["physical_gpu"] == 7 and runtime["cpu_threads"] == 4, "native-only model provenance")
    a.check(state["execution_before"] == state["execution_after"] == runtime["initial_execution_state"], "saved native RNG/backend unchanged")
    execution_record(a, state["execution_before"])
    a.check(state["model_before"] == state["model_after"], "native saved tensor states unchanged")
    fingerprint(a, state["model_before"], SHA["native_model"], "native")
    tensors = state["model_before"]["tensors"]
    a.check(len(tensors) == 410 and sum(k.startswith("backbone_3d.") for k in tensors) == 396
            and sum(k.startswith("adapter.") for k in tensors) == 14, "native410 saved states")
    load = read_json(out / "model_load.json")
    a.check(load["total_keys"] == 413 and load["loaded_keys"] == 410 and load["strict"] is True
            and load["automatic_transpose"] is False and set(load["auxiliary_keys"]) == AUX
            and set(load["tensors"]) == set(tensors) | AUX, "saved strict410 plus3 allocation")
    for key, row in tensors.items():
        saved = load["tensors"][key]
        a.check(saved["shape"] == row["shape"] and saved["sha256"] == row["sha256"]
                and saved["dtype"] == "torch." + row["dtype"] and saved["allocation"] == key.split(".")[0], "load/state saved binding")
    auxiliary = a.npz(out / "checkpoint_auxiliary.npz", AUX)
    for key, value in auxiliary.items():
        saved = load["tensors"][key]
        a.check(list(value.shape) == saved["shape"] and "torch." + str(value.dtype) == saved["dtype"]
                and saved["allocation"] == "auxiliary" and np.isfinite(value).all()
                and hashlib.sha256(value.tobytes()).hexdigest() == saved["sha256"], "saved auxiliary bytes")
    text = a.npz(out / "text_embeddings.npz", {"tokens", "embeddings", "labels"})
    emb, tokens = text["embeddings"], text["tokens"]
    a.check(emb.shape == (57, 512) and emb.dtype == np.float32 and np.isfinite(emb).all()
            and np.allclose(np.linalg.norm(emb.astype(np.float64), axis=1), 1, rtol=0, atol=2e-6)
            and array_sha(emb) == state["text_embedding_sha256"], "saved normalized57 text and resident hash")
    a.check(tokens.shape == (57, 77) and tokens.dtype == np.int64
            and np.all((tokens >= 0) & (tokens < 49408)), "saved text token axes/range")
    vocab_path = ROOT / "code/class_vocabulary.json"
    a.file(vocab_path, SHA["vocabulary"])
    a.check(text["labels"].shape == (57,) and text["labels"].tolist() == read_json(vocab_path)["ordered_labels"], "fixed text label order")
    encoder = read_json(out / "text_encoder.json")
    a.check(encoder["state_before"] == encoder["state_after"] and encoder["weight_sha256"] == SHA["clip"]
            and encoder["encode_text_count"] == 1 and encoder["encode_image_count"] == 0
            and encoder["template"] == "identity" and encoder["autocast"] is False, "saved text encoder scope/state")
    fingerprint(a, encoder["state_before"], SHA["clip_model"], "CLIP")
    # Native operator arrays are already included in the exact seal; A's numerical
    # operator audit is not repeated. This record is explicitly saved evidence.
    operator = read_json(out / "native_operator_smoke.json")
    a.check(operator["passed"] is True and operator["mode"] == 4
            and operator["each_point_once"] is True and operator["coordinate_identity"] is True
            and math.isfinite(operator["max_abs_error"]) and operator["max_abs_error"] >= 0, "saved native operator gate")
    cost = read_json(out / "native_cost.json")
    a.check(cost["cache_kind"] == "native" and cost["source_cost_included"] is False
            and cost["scene_costs"] == manifest["scene_costs"] and cost["model_load_count"] == manifest["model_load_count"] == 1
            and cost["text_encode_count"] == manifest["text_encode_count"] == 1
            and cost["scene_forward_count"] == manifest["forward_count"] == SCANS, "saved single-model/full-scene costs")
    a.check(cost["initialization_seconds"] == manifest["initialization_seconds"]
            and cost["total_scene_forward_seconds"] == manifest["total_forward_seconds"], "native aggregate costs")
    for field, total in (("forward_seconds", "total_scene_forward_seconds"), ("shuffle_seconds", "total_shuffle_seconds")):
        expected = math.fsum(row[field] for row in cost["scene_costs"])
        a.check(math.isclose(cost[total], expected, rel_tol=1e-12, abs_tol=1e-8), "scene cost sum: " + field)
    a.check(0 < cost["elapsed_before_final_seal_seconds"] <= manifest["elapsed_seconds"], "saved preseal deadline")
    return dict(model_state_sha256=SHA["native_model"], saved_state_unchanged=True,
                native_state_keys=410, checkpoint_allocations=413, clip_state_sha256=SHA["clip_model"])


def terminal_records(a, out, kind, manifest):
    a.phase = "saved_terminal_and_deadline"
    run, progress = read_json(out / "run.json"), read_json(out / "progress.json")
    a.check(run == progress, "identical final run/progress records")
    for key, value in dict(status="completed", completed=True, calibration_allowed=True,
                           index=SCANS, total=SCANS, physical_gpu=7, cpu_threads=4,
                           labels_read=False, method_success=False, formal_eligible=False).items():
        a.check(type(run[key]) is type(value) and run[key] == value, "terminal record: " + key)
    a.check(run["phase"] == ("finished" if kind == "source" else "finished_native_cache"), "terminal phase")
    budget = 3600 if kind == "source" else 1800
    a.check(manifest["wall_seconds"] == run["wall_seconds"] == budget
            and 0 < manifest["elapsed_seconds"] <= run["elapsed_seconds"] < budget, "saved completed worker before fixed deadline")
    if kind == "native":
        a.check(run["unlock_locked_validation"] is False, "no locked validation unlock")
    return dict(recorded_worker_seconds=manifest["elapsed_seconds"], recorded_worker_budget_seconds=budget,
                historical_deadline_execution_independently_replayed=False)


def audit_cache(a, args):
    out, kind = Path(args.cache_out).resolve(), args.kind
    a.check(out.parent == (ROOT / "runs").resolve(), "cache in fixed server runs directory")
    manifest, seal, scenes = cache_headers(a, out, kind, args.manifest_sha256, args.cache_seal_sha256)
    bank, memory, plans = bank_identity(a, scenes)
    verify_provenance(a, out, kind, manifest, seal, bank, scenes, plans)
    runtime = read_json(out / "runtime.json")
    statistics = verify_scenes(a, out, kind, manifest, seal, memory, plans, runtime)
    states = verify_state_records(a, out, kind, manifest, runtime)
    terminal = terminal_records(a, out, kind, manifest)
    a.phase = "final_stability"
    a.stable()
    a.file(out / "manifest.json", args.manifest_sha256)
    a.file(out / "cache_seal.json", args.cache_seal_sha256)
    return dict(statistics=statistics, model_state_evidence=states, terminal_evidence=terminal,
                sealed_file_count=len(seal["files"]), total_cache_files=len(seal["files"]) + len(TOP_FILES),
                input_binding_count=len(manifest["input_sha256"]), calibration_allowed_record=True,
                evidence_scope={
                    "bank_members_accessed": list(IDENTITY), "labels_read": False, "GT_read": False,
                    "source_probabilities_accessed": kind == "source", "DEV_query_arrays_read": False,
                    "raw_geometry_access": "coord.npy mmap headers and selected support coordinates only",
                    "geometry_whole_files_rehashed": False, "geometry_input_hashes": "sealed producer input bindings; not an independent repeated content scan",
                    "old_bank_features_read_or_required_equal": False,
                    "model_or_producer_imported_or_forwarded": False, "fit_executed": False,
                    "native_donor_permutations_independently_replayed": kind == "native",
                    "native_donor_score_origins_outside_saved_support": "saved producer evidence; full-scene scores not stored",
                    "scene_voxelization_and_preprocessing": "saved records; full scene intermediates not replayed",
                    "state_RNG_timing_and_historical_label_access": "saved evidence, not independent historical execution proof",
                    "A_assets_or_source_algorithm_reaudited": False, "method_success": False,
                    "formal_eligible": False, "unlock_locked_validation": False,
                })


def self_test(deadline):
    names = []
    def fresh():
        value = Audit(deadline)
        value.sealed = True
        return value
    def reject(action):
        try:
            action()
        except (AssertionError, ValueError):
            return
        raise AssertionError("tamper was not rejected")
    with tempfile.TemporaryDirectory(prefix="n7_cache_verify_") as folder:
        root = Path(folder)
        (root / "one.npz").write_bytes(b"sealed bytes")
        hashes = {"one.npz": digest(root / "one.npz")}
        verify_files(fresh(), root, hashes, {"one.npz"}, extra=set())
        (root / "one.npz").write_bytes(b"tampered bytes")
        reject(lambda: verify_files(fresh(), root, hashes, {"one.npz"}, extra=set()))
        reject(lambda: verify_files(fresh(), root, {"../escape": "a" * 64}, {"one.npz"}, extra=set()))
        names.append("sealed_byte_tamper_and_exact_set_rejected")
        mem = dict(scene=np.asarray(["scene0000_00", "scene0000_00"]),
                   point_id=np.asarray([1, 3], dtype=np.int64), coord=np.zeros((2, 3), dtype=np.float32))
        ids = np.arange(2, dtype=np.int64)
        payload = dict(mem, row_index=ids, prob=np.full((2, 57), 1 / 57, dtype=np.float32),
                       feat=np.zeros((2, 256), dtype=np.float32))
        check_payload(fresh(), "source", payload, mem, ids)
        reject(lambda: check_payload(fresh(), "source", dict(payload, row_index=ids[::-1]), mem, ids))
        reject(lambda: check_payload(fresh(), "source", dict(payload, prob=payload["prob"] * 2), mem, ids))
        names.append("row_alignment_and_probability_sum_rejected")
        scene, n = "scene0000_00", 7
        a = fresh()
        permutation = replay_permutation(a, scene, n)
        donors = permutation[mem["point_id"]]
        meta = dict(raw_points=n, seed=permutation_seed(scene), algorithm="Sattolo", bit_generator="PCG64",
                    numpy_version=np.__version__, mapping_sha256=hashlib.sha256(permutation.tobytes()).hexdigest())
        check_shuffle(fresh(), scene, n, mem["point_id"], donors, meta, np.__version__)
        reject(lambda: check_shuffle(fresh(), scene, n, mem["point_id"], mem["point_id"], meta, np.__version__))
        reject(lambda: check_shuffle(fresh(), scene, n, mem["point_id"], donors, dict(meta, mapping_sha256="a" * 64), np.__version__))
        names.append("PCG64_Sattolo_donor_and_mapping_tamper_rejected")
        class IdentityOnly:
            def __getitem__(self, key):
                if key not in IDENTITY:
                    raise AssertionError("forbidden bank member accessed: " + key)
                return mem[key]
        selected = read_identity_members(IdentityOnly())
        for key in IDENTITY:
            fresh().exact(selected[key], mem[key], "selected bank identity")
        reject(lambda: check_payload(fresh(), "source", dict(payload, label=np.array([0, 1])), mem, ids))
        with (root / "fit_payload.npz").open("wb") as stream:
            np.savez(stream, **dict(payload, label=np.array([0, 1])))
        reject(lambda: fresh().npz(root / "fit_payload.npz", FIELDS["source"]))
        names.append("bank_label_feature_isolation_and_fit_payload_rejected")
        np.save(root / "coord.npy", np.zeros((7, 3), dtype=np.float32))
        check_raw_selected(fresh(), mem, ids, root / "coord.npy", 7)
        bad_mem = dict(mem, coord=np.ones((2, 3), dtype=np.float32))
        reject(lambda: check_raw_selected(fresh(), bad_mem, ids, root / "coord.npy", 7))
        names.append("selected_raw_mmap_coordinate_identity")
    return dict(passed=False, real_result_audited=False, synthetic_tests_passed=True,
                synthetic_test_count=len(names), tests=names)


def alarm_handler(signum, frame):
    raise TimeoutError("295-second cache audit deadline")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--kind", choices=("source", "native"))
    parser.add_argument("--cache-out")
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--cache-seal-sha256")
    parser.add_argument("--output-json")
    args = parser.parse_args(argv)
    if args.self_test:
        if any((args.kind, args.cache_out, args.manifest_sha256, args.cache_seal_sha256, args.output_json)):
            parser.error("self-test accepts no real-cache arguments")
    elif not all((args.kind, args.cache_out, valid_sha(args.manifest_sha256),
                  valid_sha(args.cache_seal_sha256), args.output_json)):
        parser.error("real audit requires kind, cache-out, both external SHA256 values and fresh output-json")
    output = None
    if not args.self_test:
        output = Path(args.output_json).resolve()
        if output.exists() or output.parent != (ROOT / "runs/audits").resolve() or output.suffix != ".json":
            parser.error("output must be a new JSON in fixed runs/audits")
        output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    a = Audit(started + INTERNAL_SECONDS)
    result = dict(passed=False, cache_out=str(Path(args.cache_out).resolve()) if args.cache_out else None,
                  cache_kind=args.kind, manifest_sha256=args.manifest_sha256, cache_seal_sha256=args.cache_seal_sha256,
                  verifier_sha256=digest(__file__), mode="synthetic_self_test" if args.self_test else "saved_cache_audit",
                  real_result_audited=False, cpu_threads=4)
    timer = hasattr(signal, "setitimer") and hasattr(signal, "SIGALRM")
    if timer:
        signal.signal(signal.SIGALRM, alarm_handler)
        signal.setitimer(signal.ITIMER_REAL, INTERNAL_SECONDS)
    rc = 1
    try:
        if args.self_test:
            result.update(self_test(started + INTERNAL_SECONDS))
            result["status"] = "synthetic_checks_passed"
        else:
            result.update(audit_cache(a, args))
            a.check(True, "final audit deadline")
            result.update(passed=True, status="passed", real_result_audited=True)
        rc = 0
    except Exception as error:
        result.update(passed=False, status="failed", error=dict(type=type(error).__name__, message=str(error),
                      phase=a.phase, scene=a.scene))
    finally:
        if timer:
            signal.setitimer(signal.ITIMER_REAL, 0)
    elapsed = time.monotonic() - started
    result.update(counts=dict(assertions=a.count, file_SHA_verified=len(a.hashes), checks_by_phase=dict(a.groups),
                              replayed_permutation_scenes=a.permutation_scenes, replayed_permutation_points=a.permutation_points),
                  time=dict(elapsed_seconds=elapsed, internal_wall_seconds=INTERNAL_SECONDS, external_budget_seconds=300),
                  elapsed_seconds=elapsed, verified_file_hashes_manifest_sha256=canonical_sha(a.hashes))
    if output is not None:
        with output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        result.update(audit_json=str(output), audit_json_sha256=digest(output))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
