#!/usr/bin/env python3
"""Independent N5-B saved-output audit; no producer import, model, or forward."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
import traceback

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
ROOT = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_conditioned_mask_20261107")
SELECTIVE = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs")
DEV = SELECTIVE / "dev"
DATA = Path("/datasets/public/ScanNet200/train")
OUT = ROOT / "runs/probe"
SMOKE = ROOT / "runs/smoke_attempt1"
SCENES = ("scene0392_00", "scene0181_01", "scene0276_00", "scene0445_01", "scene0336_01", "scene0656_01", "scene0617_00")
BRANCHES = ("source", "positive_only", "negative_shuffled", "geometry_pool", "conditioned")
ROOT_FILES = ("input_identity.json", "runtime.json", "model_load.json", "model_before.json", "model_after.json", "equivalence.npz", "equivalence.json")
SCENE_FILES = ("sample.npz", "prompts.npz", "prompts.json", "masks.npz", "predictions.npz", "record.json")
A_FILES = {"inputs.npz", "preprocess.json", "prompts.json", "input_identity.json", "runtime.json", "model_load.json", "model_before.json", "model_after.json", "outputs.npz"}
DEV_SHA = "329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921"
A_SEAL_SHA = "ad2155ac9b2f7dd7b7a3136d4da36a8587f61fbfcb297d586bcf944f745fce20"
A_SUMMARY_SHA = "63b10fdc3f0a3214ff7d0059e1e00ef6a29cb66ac0edb404d90a3719c72c156a"
STATE_SHA = "05ef23aacf9f87a46d82a597ae79597050ca4fb1bb9b57ecf036c9fa6ff9d637"
OLD_SHA = "219397a39fe9f0c3aa6516ac7c9494b4a515281ccb2db24e27b1d6153b4c5643"
OLD_MACRO = 92.40153554657172
SOURCE = {"run_probe.py": "6d08808d7aba8456119beeb81b9bc024a53c42b6e554e0a68e83eac961920103",
          "test_probe.py": "8c468d0b72f843013ad55fd7e43ff27a86b15489f4bd059e9e3901e0856549a2"}
HELPERS = {"smoke_pointsam.py": "be782de27468cc53b84bc36c29e17ab1d68b3ad7ae419fb6ff71262d6be97765",
           "test_smoke.py": "c24cf0ad67caddd60125c3dc383716a02d1f69511b615adfcd5a346be754def5",
           "prepare_runtime.py": "1ec55066d00e5cc4c9806ec192f8e17c2da5425487e9d493794a80d5240fe6dd"}
TOP_SHA = {"summary.json": "d16a8f0b246be37aa4d834df78c927081174d6a2117c397207645ac7ed03a12c",
           "prediction_seal.json": "5d4e8e1dbe1ed3c27369e847a25ee9f9325f1edb190277c4da510cb98dd3d113",
           "evaluation.npz": "98297547ae677779e75e1d0ad1a062dada4c69bf21968aa29abf2eda45b08374",
           "run.json": "7ff2850a22cee4a3619ea3847943b6e65456ee94ee8aca68ad9270a30d1b27cb",
           "progress.json": "7ff2850a22cee4a3619ea3847943b6e65456ee94ee8aca68ad9270a30d1b27cb"}
PARAMETERS = dict(sample_points=10000, anchors=32, prompt_batch_max=4,
    seed_rule="first four SHA256 bytes big endian: 20261107|N5B|scene", branches=list(BRANCHES), model_threshold=0.,
    mask_class="float64 mean of full 57D p0, argmax smallest ID", overlap="maximum mean probability confidence; exact ties lowest prompt number",
    negative_assignment="maximum coordinate-changed legal assignment, then lexicographically minimum original negative ordinal permutation",
    equality=dict(atol=1e-5, rtol=1e-5, threshold_identical=True), old_strong_macro=OLD_MACRO,
    gates=dict(macro_gain_pp=.10, min_positive_scenes=5, min_changed_negatives_every_scene=16))


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            result.update(block)
    return result.hexdigest()


def js(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def array_sha(value):
    value = np.ascontiguousarray(value)
    result = hashlib.sha256(json.dumps([str(value.dtype), list(value.shape)]).encode())
    result.update(value.tobytes())
    return result.hexdigest()


class Audit:
    def __init__(self, started):
        self.started, self.phase, self.count = started, "seal_and_fixed_identity", 0
        self.groups, self.hashes, self.stats = collections.Counter(), {}, {}
        self.gt_barrier = None

    def check(self, ok, name):
        self.count += 1
        self.groups[self.phase] += 1
        if not bool(ok):
            raise AssertionError(self.phase + ": " + name)

    def file(self, path, expected):
        path = Path(path)
        key = str(path)
        if key not in self.hashes:
            self.hashes[key] = digest(path)
            stat = path.stat()
            self.stats[key] = (stat.st_size, stat.st_mtime_ns)
        self.check(self.hashes[key] == expected, "file SHA " + key)
        return self.hashes[key]

    def array(self, actual, expected, name, bits=False):
        actual, expected = np.asarray(actual), np.asarray(expected)
        valid = actual.shape == expected.shape and np.array_equal(actual, expected)
        if bits:
            valid = valid and actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes()
        self.check(valid, name)

    def close(self, actual, expected, name, atol=1e-10):
        actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
        self.check(actual.shape == expected.shape and np.isfinite(actual).all() and np.isfinite(expected).all()
                   and np.allclose(actual, expected, rtol=0, atol=atol), name)

    def tree(self, actual, expected, name):
        if isinstance(expected, dict):
            self.check(isinstance(actual, dict) and set(actual) == set(expected), name + " keys")
            for key, value in expected.items():
                self.tree(actual[key], value, name + "/" + str(key))
        elif isinstance(expected, list):
            self.check(isinstance(actual, list) and len(actual) == len(expected), name + " length")
            for index, value in enumerate(expected):
                self.tree(actual[index], value, name + "/" + str(index))
        elif isinstance(expected, float):
            self.close(actual, expected, name)
        else:
            self.check(type(actual) is type(expected) and actual == expected, name)

    def npz(self, path, keys):
        with np.load(path, allow_pickle=False) as archive:
            self.check(len(archive.files) == len(set(archive.files)) and set(archive.files) == set(keys), "exact NPZ keys " + str(path))
            return {key: archive[key] for key in archive.files}


def seal_and_identity(a, transfer):
    names = set(ROOT_FILES) | {"scenes/%s/%s" % (scene, name) for scene in SCENES for name in SCENE_FILES}
    for name, value in TOP_SHA.items():
        a.file(OUT/name, value)
    seal, summary = js(OUT/"prediction_seal.json"), js(OUT/"summary.json")
    a.check(len(names) == 49 and set(seal["artifacts"]) == names, "exact49 pre-GT artifacts")
    a.check(len(summary["artifact_sha256"]) == 50 and set(summary["artifact_sha256"]) == names | {"evaluation.npz"}, "exact50 post-evaluation artifacts")
    a.check(summary["prediction_seal_sha256"] == TOP_SHA["prediction_seal.json"] and seal["predictions_before_GT"] is True, "seal binding/declaration")
    for name in sorted(names):
        a.check(summary["artifact_sha256"][name] == seal["artifacts"][name], "summary/seal digest " + name)
        a.file(OUT/name, seal["artifacts"][name])
    a.check(summary["artifact_sha256"]["evaluation.npz"] == TOP_SHA["evaluation.npz"], "saved evaluation digest")
    a.check({p.relative_to(OUT).as_posix() for p in OUT.rglob("*") if p.is_file()} == names | set(TOP_SHA), "exact54 stored files")
    local_map = {name: a.hashes[str(OUT/name)] for name in sorted(names | set(TOP_SHA))}
    a.check(hashlib.sha256(json.dumps(local_map, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == transfer, "local54 transfer manifest")
    ident = js(OUT/"input_identity.json")
    for record in (ident, seal, summary):
        a.check(record["source_sha256"] == SOURCE and record["helper_sha256"] == HELPERS and record["parameters"] == PARAMETERS, "frozen code and protocol parameters")
    a.check(seal["scenes"] == list(SCENES) and seal["branches"] == list(BRANCHES), "fixed scene and branch order")
    a.check(seal["decode_count"] == summary["total_decoded_masks"] == 896 and seal["model_unchanged"] is True and seal["equivalence_passed"] is True, "recorded complete decode/seal")
    a.check(summary["status"] == "completed" and summary["completed"] is True and summary["model_unchanged"] is True, "completed saved summary")
    for key in ("method_success", "formal_eligible", "unlock_locked_validation"):
        a.check(summary[key] is False, "limited scientific scope " + key)
    a.check(0 < summary["elapsed_seconds"] <= summary["wall_seconds"] == 900, "recorded total budget")
    a.check(summary["main_stage_encoder_forwards"] == 7 and summary["additional_equivalence_encoder_forwards"] == 2, "recorded encoder counts")
    a.check(0 < summary["peak_memory"]["allocated_bytes"] <= summary["peak_memory"]["reserved_bytes"], "recorded memory counters")
    run, progress = js(OUT/"run.json"), js(OUT/"progress.json")
    a.check(run == progress and run["status"] == "completed" and run["index"] == run["total"] == 7 and run["mask_index"] == run["mask_total"] == 896, "terminal record consistency")
    a.check(run["decision"] == summary["decision"] and run["elapsed_seconds"] <= 900, "terminal decision/budget")
    a.file(SMOKE/"output_seal.json", A_SEAL_SHA)
    a.file(SMOKE/"summary.json", A_SUMMARY_SHA)
    aseal, asm = js(SMOKE/"output_seal.json"), js(SMOKE/"summary.json")
    a.check(set(aseal["artifacts"]) == A_FILES and asm["artifact_sha256"] == aseal["artifacts"], "successful A exact9")
    a.check(asm["output_seal_sha256"] == A_SEAL_SHA and asm["smoke_passed"] is True and asm["status"] == "completed" and asm["model_state_sha256"] == STATE_SHA, "A success identity")
    a.check(ident["runtime_manifest"] == asm["runtime_manifest"] and ident["dependency_manifest"] == asm["dependency_manifest"] and ident["model_config"] == asm["model_config"], "same A resources/config")
    a.check(ident["query_GT_read"] is False and ident["source_model_loaded"] is False, "recorded generation input boundary")
    initial = {str(SMOKE/"output_seal.json"): A_SEAL_SHA, str(SMOKE/"summary.json"): A_SUMMARY_SHA, str(DEV/"run.json"): DEV_SHA}
    initial.update({str(SMOKE/name): value for name, value in aseal["artifacts"].items()})
    rroot, droot = ROOT/"runtime/pointsam_25f4_py38_v1", ROOT/"dependencies/torkit3d_235e_v1"
    rmeta, dmeta = ident["runtime_manifest"], ident["dependency_manifest"]
    initial[str(rroot/"runtime_manifest.json")] = "7b85c0a06e0c48571ad4aa5ae352ab2b966a8e5f9b45cdab30d35172e8c5a35e"
    initial[str(droot/"dependency_manifest.json")] = "f55f71f71c883ab5e32e48975f38f2dad879b80e6cad26e1435567a8383b4ab8"
    a.check(len(rmeta["files"]) == 9 and len(dmeta["files"]) == 35, "fixed runtime/private file counts")
    for relative, row in rmeta["files"].items():
        a.check(not Path(relative).is_absolute() and ".." not in Path(relative).parts, "runtime relative path")
        initial[str(rroot/relative)] = row["runtime_sha256"]
    for relative, value in dmeta["files"].items():
        a.check(relative.startswith("torkit3d/") and ".." not in Path(relative).parts, "private relative path")
        initial[str(droot/relative)] = value
    initial[str(ROOT/"assets/official_25f4_fb2c_v1/model.safetensors")] = "bfe0aa4fee2d3c08251271e597954e6a2d26209d003c724d0ff049f578410ab2"
    initial.update({str(ROOT/"code"/name): value for name, value in dict(HELPERS, **SOURCE).items()})
    a.check(len(initial) == 64 and ident["input_sha256"] == initial, "exact64 initial non-GT inputs")
    for path, value in initial.items():
        a.file(path, value)
    a.check(js(rroot/"runtime_manifest.json") == rmeta and js(droot/"dependency_manifest.json") == dmeta, "runtime manifests unchanged")
    a.check({p.relative_to(rroot).as_posix() for p in rroot.rglob("*") if p.is_file()} == set(rmeta["files"]) | {"runtime_manifest.json"}, "runtime exact set")
    actual = {p.relative_to(droot).as_posix() for p in (droot/"torkit3d").rglob("*") if p.is_file() and (p.suffix == ".py" or (p.name.startswith("_C") and p.suffix == ".so"))}
    a.check(actual == set(dmeta["files"]) and not list((droot/"torkit3d").rglob("*.pyc")), "private executable exact set/no pyc")
    runtime = js(OUT/"runtime.json")
    aruntime = js(SMOKE/"runtime.json")
    a.check(runtime["versions"] == aruntime["versions"] and runtime["gpu_uuid"] == aruntime["gpu_uuid"] and runtime["physical_gpu"] == 7 and runtime["cpu_threads"] == 4, "recorded runtime same as A")
    dev = js(DEV/"run.json")
    a.check(dev["status"] == "completed" and dev["identity"]["partition"] == "development" and dev["identity"]["split"] == "train", "fixed dev root")
    a.check([entry["scene"] for entry in dev["identity"]["scenes"]] == list(SCENES), "fixed7 development scene list")
    expected, commits, target_map = dict(initial), {}, {}
    for scene in SCENES:
        cpath = DEV/("scenes/%s/commit.json" % scene)
        value = dev["scene_commit_sha256"][scene]
        a.file(cpath, value)
        commit = js(cpath)
        a.check(commit["scene"] == scene and commit["status"] == "committed" and commit["identity_sha256"] == dev["identity_sha256"], "scene identity " + scene)
        expected[str(cpath)] = value
        expected[str(DEV/("scenes/%s/query.npz" % scene))] = commit["files"]["query.npz"]
        for field in ("coord", "color"):
            path = str(DATA/scene/(field + ".npy"))
            expected[path] = dev["identity"]["query_input_sha256"][path]
        relative = "evaluator/targets_%s.npz" % scene
        a.check(set(commit["evaluator_files"]) == {relative}, "only authorized base evaluator " + scene)
        target_map[str(DEV/relative)] = commit["evaluator_files"][relative]
        commits[scene] = commit
    a.check(len(expected) == 92 and seal["input_sha256"] == expected and not set(expected) & set(target_map), "exact92 pre-GT inputs with no evaluator")
    a.check(summary["input_sha256"] == dict(expected, **target_map) and len(summary["input_sha256"]) == 99, "only seven evaluator identities added after seal")
    for path, value in expected.items():
        a.file(path, value)
    return summary, commits, target_map


def equivalence_and_state(a, summary):
    a.phase = "saved_equivalence_and_state_metadata"
    eq = a.npz(OUT/"equivalence.npz", ("official_logits", "cached_logits", "official_quality", "cached_quality", "point_id"))
    with np.load(SMOKE/"inputs.npz", allow_pickle=False) as f:
        ids, coords, clicks, indices, labels = (f[k] for k in ("point_id", "coord", "prompt_coords", "prompt_sample_index", "prompt_labels"))
    a.array(eq["point_id"], ids, "equivalence uses fixed A sample", bits=True)
    a.array(clicks, coords[indices], "A prompt coordinates mapped", bits=True)
    a.array(labels, [1, 0], "A fixed positive/negative prompt labels")
    for field in ("official_logits", "cached_logits", "official_quality", "cached_quality"):
        a.check(eq[field].shape == ((1, 1, 10000) if field.endswith("logits") else (1, 1)) and eq[field].dtype == np.float32 and np.isfinite(eq[field]).all(), "equivalence array schema " + field)
    logits_close = bool(np.allclose(eq["official_logits"], eq["cached_logits"], atol=1e-5, rtol=1e-5))
    quality_close = bool(np.allclose(eq["official_quality"], eq["cached_quality"], atol=1e-5, rtol=1e-5))
    threshold = bool(np.array_equal(eq["official_logits"] > 0, eq["cached_logits"] > 0))
    report = dict(passed=logits_close and quality_close and threshold, logits_allclose=logits_close, quality_allclose=quality_close,
        threshold_identical=threshold, logits_max_abs_error=float(np.max(np.abs(eq["official_logits"]-eq["cached_logits"]))),
        atol=1e-5, rtol=1e-5, GT_used=False, A_seal_sha256=A_SEAL_SHA, A_seed=20261107, additional_encoder_forwards=2, query_GT_used=False)
    a.tree(js(OUT/"equivalence.json"), report, "saved cache equivalence")
    a.tree(summary["equivalence"], report, "summary cache equivalence")
    a.check(report["passed"], "cached-decoder saved evidence passes fixed gate")
    before, after, load = (js(OUT/name) for name in ("model_before.json", "model_after.json", "model_load.json"))
    a.check(before == after == js(SMOKE/"model_before.json"), "saved A/B beforeafter state records identical")
    combined = hashlib.sha256()
    for name, row in sorted(before["tensors"].items()):
        combined.update(json.dumps([name, row], sort_keys=True).encode())
    a.check(combined.hexdigest() == before["sha256"] == STATE_SHA, "state metadata combined hash")
    aload = js(SMOKE/"model_load.json")
    for key in ("strict", "key_count", "all_keys_shapes_match", "missing", "unexpected", "key_shapes"):
        a.check(load[key] == aload[key], "recorded strict metadata " + key)
    a.check(load["key_count"] == len(before["tensors"]) == 620 and load["strict"] is True and load["missing"] == load["unexpected"] == [], "620 strict state keys")
    a.check(load["native_LayerNorm_eps"] == {name: row["eps"] for name, row in aload["layernorms"].items()}, "87 native norm epsilon records")
    return report


def independent_prompts(a, raw, prob, ids):
    xyz = raw.astype(np.float64)
    count = len(ids)
    nearest = np.full(count, np.inf)
    anchor, used = [], np.zeros(count, dtype=bool)
    current = int(np.argmin(ids))
    for step in range(32):
        anchor.append(current)
        used[current] = True
        delta = xyz - xyz[current]
        nearest = np.minimum(nearest, np.sum(delta * delta, axis=1))
        if step < 31:
            candidates = np.flatnonzero(~used)
            best = nearest[candidates].max()
            choices = candidates[nearest[candidates] == best]
            current = int(choices[np.argmin(ids[choices])])
    anchor = np.asarray(anchor, dtype=np.int64)
    a.check(len(np.unique(anchor)) == 32, "32 unique geometry FPS anchors")
    distances = np.empty((count, 32), dtype=np.float64)
    for j, index in enumerate(anchor):
        delta = xyz - xyz[index]
        distances[:, j] = np.sum(delta * delta, axis=1)
    cell = np.argmin(distances, axis=1).astype(np.int64)
    top = prob.argmax(axis=1)
    classes = top[anchor]
    positive, negative = [], []
    for j, label in enumerate(classes):
        eligible = np.flatnonzero((cell == j) & (top == label))
        a.check(len(eligible) > 0, "legal positive in anchor cell")
        winners = eligible[prob[eligible, label] == prob[eligible, label].max()]
        pos = int(winners[np.argmin(ids[winners])])
        alternatives = np.flatnonzero(top != label)
        a.check(len(alternatives) > 0, "legal non-target negative exists")
        difference = xyz[alternatives] - xyz[pos]
        d2 = np.sum(difference * difference, axis=1)
        winners = alternatives[d2 == d2.min()]
        positive.append(pos)
        negative.append(int(winners[np.argmin(ids[winners])]))
    positive, negative = np.asarray(positive, dtype=np.int64), np.asarray(negative, dtype=np.int64)
    legal = top[negative][None, :] != classes[:, None]
    positions = xyz[negative]
    moved = np.any(positions[:, None, :] != positions[None, :, :], axis=2)
    a.check(np.all(np.diag(legal)), "original negative assignment feasible")
    def capacity(first_row, columns):
        if first_row == 32:
            return 0
        sublegal = legal[first_row:, columns]
        rewards = moved[first_row:, columns]
        cost = np.where(sublegal, 1 - rewards.astype(np.int64), 1000)
        row, col = linear_sum_assignment(cost)
        if not sublegal[row, col].all():
            return -10000
        return int(rewards[row, col].sum())
    optimum = capacity(0, np.arange(32))
    remaining, permutation, achieved = list(range(32)), [], 0
    for row in range(32):
        options = []
        for column in remaining:
            if not legal[row, column]:
                continue
            suffix = [v for v in remaining if v != column]
            if achieved + int(moved[row, column]) + capacity(row + 1, suffix) == optimum:
                options.append(column)
                break
        a.check(bool(options), "lexicographic optimum has feasible continuation")
        column = options[0]
        permutation.append(column)
        achieved += int(moved[row, column])
        remaining.remove(column)
    permutation = np.asarray(permutation, dtype=np.int64)
    a.check(achieved == optimum and len(np.unique(permutation)) == 32 and legal[np.arange(32), permutation].all(), "maximum legal coordinate-change bijection")
    result = dict(anchor_index=anchor, cell_index=cell, target_class=classes, positive_index=positive, negative_index=negative,
                  negative_permutation=permutation, shuffled_negative_index=negative[permutation])
    for prefix in ("anchor", "positive", "negative", "shuffled_negative"):
        result[prefix + "_point_id"] = ids[result[prefix + "_index"]]
    report = dict(maximum_changed=optimum, actual_changed=achieved, changed_by_prompt=moved[np.arange(32), permutation].tolist(),
                  identifiable=achieved >= 16, optimization="exact maximum then lexicographic minimum", legal_assignment=True)
    return result, report


def assign(a, masks, p0, base):
    sizes = masks.sum(axis=1)
    labels = np.full(32, -1, dtype=np.int16)
    confidence = np.full(32, -1., dtype=np.float64)
    for j in range(32):
        if sizes[j]:
            mean = p0[masks[j]].astype(np.float64).mean(axis=0)
            labels[j] = int(np.argmax(mean))
            confidence[j] = mean[labels[j]]
    # Matrix argmax independently enforces highest confidence, then first prompt.
    competition = np.where(masks, confidence[:, None], -np.inf)
    winner = competition.argmax(axis=0)
    covered = masks.any(axis=0)
    prediction = base.copy()
    prediction[covered] = labels[winner[covered]]
    a.check(np.all((prediction >= 0) & (prediction < 57)), "full57 assigned classes")
    return prediction, labels, confidence, sizes, covered


def verify_scene(a, scene, commit, summary):
    a.phase = "sample_fps_prompts_assignment"
    root = OUT/("scenes/" + scene)
    with np.load(DEV/("scenes/%s/query.npz" % scene), allow_pickle=False) as f:
        a.check(set(f.files) == {"coord", "prob", "point_id", "feat"} and len(f.files) == 4, "query schema; feat not loaded")
        coord, prob, ids = (f[k] for k in ("coord", "prob", "point_id"))
    rawcoord = np.load(DATA/scene/"coord.npy", allow_pickle=False)
    color = np.load(DATA/scene/"color.npy", allow_pickle=False)
    n = len(ids)
    a.check(n == commit["n_points"] and coord.shape == color.shape == (n, 3) and prob.shape == (n, 57), "original input shapes " + scene)
    a.array(coord, rawcoord, "full raw/cache coordinate correspondence " + scene, bits=True)
    a.array(ids, np.arange(n, dtype=np.int64), "full original point IDs " + scene, bits=True)
    a.check(all(np.isfinite(x).all() for x in (coord, color, prob)) and np.all((color >= 0) & (color <= 255)), "finite coordinates/colors/probability")
    a.check(np.all((prob >= 0) & (prob <= 1)) and np.allclose(prob.sum(axis=1), 1, atol=1e-5, rtol=0), "p0 simplex not re-softmaxed")
    seed = int.from_bytes(hashlib.sha256(("20261107|N5B|" + scene).encode()).digest()[:4], "big")
    sample_ids = np.sort(np.random.default_rng(seed).choice(n, 10000, replace=False))
    raw = coord[sample_ids].copy()
    center = raw.astype(np.float32).mean(axis=0)
    shifted = raw.astype(np.float32) - center
    radius = float(np.linalg.norm(shifted, axis=1).max())
    a.check(np.isfinite(radius) and radius > 1e-12, "valid scene radius")
    expected_sample = dict(point_id=ids[sample_ids], raw_coord=raw, coord=shifted/radius,
                           color=color[sample_ids].astype(np.float32)/255., source_prob=prob[sample_ids])
    sample = a.npz(root/"sample.npz", expected_sample)
    for key, value in expected_sample.items():
        a.array(sample[key], value, "reconstructed shared sample " + key, bits=True)
    prompt, shuffle = independent_prompts(a, raw, sample["source_prob"], sample["point_id"])
    saved_prompt = a.npz(root/"prompts.npz", prompt)
    for key, value in prompt.items():
        a.array(saved_prompt[key], value, "independent fixed prompt " + key, bits=True)
    a.tree(js(root/"prompts.json"), dict(shuffle=shuffle, positive_label=1, negative_label=0, prompt_masks=None, multimask_output=False, seed=seed), "prompt contract")
    record = js(root/"record.json")
    fixed = dict(scene=scene, seed=seed, raw_points=n, sample_points=10000, coverage_fraction=10000/n,
                 center=center.tolist(), radius=radius, shuffle=shuffle, query_GT_used=False,
                 array_sha256={key: array_sha(value) for key, value in expected_sample.items()})
    for key, value in fixed.items():
        a.tree(record[key], value, "scene preparation " + key)
    a.check(record == summary["scene_diagnostics"][scene], "sealed record/summary diagnostics agree")
    data = a.npz(root/"masks.npz", ("logits", "masks", "quality_prediction", "point_id", "branches"))
    a.check(data["logits"].shape == (4, 32, 10000) and data["logits"].dtype == np.float32 and np.isfinite(data["logits"]).all(), "128 finite mask logits")
    a.check(data["quality_prediction"].shape == (4, 32) and data["quality_prediction"].dtype == np.float32 and np.isfinite(data["quality_prediction"]).all(), "finite predicted quality only")
    a.array(data["masks"], data["logits"] > 0, "unmodified strict-zero threshold", bits=True)
    a.array(data["point_id"], sample_ids, "mask original sample identity", bits=True)
    a.array(data["branches"], BRANCHES[1:], "mask branch order")
    source = prob.argmax(axis=1).astype(np.int16)
    full = np.repeat(source[None, :], 5, axis=0)
    branch_info = {}
    for bi, branch in enumerate(BRANCHES[1:]):
        sample_pred, classes, confidence, counts, covered = assign(a, data["masks"][bi], sample["source_prob"], source[sample_ids])
        full[bi+1, sample_ids] = sample_pred
        post = dict(mask_class=classes.tolist(), mask_confidence=confidence.tolist(), mask_points=counts.tolist(),
                    covered_points=int(covered.sum()), target_mask_class_disagreements=int(np.sum((classes >= 0) & (classes != prompt["target_class"]))),
                    diagnostic_target="source class at common geometric anchor; never forced output class")
        a.tree(record["postprocess"][branch], post, "full57 mean/confidence/tie " + branch)
        branch_info[branch] = dict(changed_vs_source=int(np.count_nonzero(full[bi+1] != source)), covered_sample_points=int(covered.sum()),
                                  nonempty_masks=int(np.count_nonzero(counts)), target_mask_class_disagreements=post["target_mask_class_disagreements"])
        if branch in ("negative_shuffled", "conditioned"):
            negatives = prompt["shuffled_negative_index"] if branch == "negative_shuffled" else prompt["negative_index"]
            branch_info[branch]["negative_clicks_still_inside_mask"] = int(np.count_nonzero(data["masks"][bi, np.arange(32), negatives]))
    stored = a.npz(root/"predictions.npz", ("point_id", "sample_point_id", "predictions", "branches"))
    a.array(stored["point_id"], ids, "full prediction original IDs", bits=True)
    a.array(stored["sample_point_id"], sample_ids, "prediction sample IDs", bits=True)
    a.array(stored["branches"], BRANCHES, "five prediction branch order")
    a.array(stored["predictions"], full, "all five full original predictions independently reconstructed", bits=True)
    outside = np.ones(n, dtype=bool)
    outside[sample_ids] = False
    a.check(np.all(full[:, outside] == source[outside]), "all branches outside sample fall back to source")
    main_shuffle = int(np.count_nonzero(full[4] != full[2]))
    main_pool = int(np.count_nonzero(full[4] != full[3]))
    a.check(record["main_vs_shuffle_changed_points"] == main_shuffle and record["main_vs_geometry_changed_points"] == main_pool, "mechanism output differences")
    a.check(record["full_prediction_shape"] == list(full.shape) and record["source_query_sha256"] == commit["files"]["query.npz"], "full output/schema source binding")
    a.check(record["outside_sample_unchanged"] is True and record["quality_is_true_IoU"] is False, "saved output boundary")
    a.check(np.isfinite(record["encode_seconds"]) and record["encode_seconds"] > 0 and set(record["decode_seconds"]) == set(BRANCHES[1:]) and all(np.isfinite(t) and t > 0 for t in record["decode_seconds"].values()), "recorded branch timings finite")
    report = dict(scene=scene, raw_points=n, sample_points=10000, shuffle=shuffle,
                  branches=branch_info, main_vs_shuffle_changed_points=main_shuffle, main_vs_geometry_changed_points=main_pool,
                  outside_sample_unchanged=True)
    return stored, report


def metric(cm):
    target = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    correct = np.diag(cm)[:12]
    union = target[:12] + predicted[:12] - correct
    values = np.zeros(12, dtype=np.float64)
    active = union > 0
    values[active] = correct[active] * 100. / union[active]
    return dict(macro_iou=float(values.mean()), class_iou=values.tolist(), target_counts=target[:12].tolist(),
                prediction_counts=predicted.tolist(), classes_present=bool(np.all(target[:12] > 0)))


def evaluate(a, summary, commits, target_map, saved, reports):
    a.phase = "authorized_base_GT_after_all_saved_checks"
    a.gt_barrier = dict(seal_exact49_verified=True, pre_gt_input_files_verified=92, all_seven_scenes_reconstructed=True,
                        equivalence_verified=True, assertions_before_first_target=a.count, elapsed_before_first_target=time.monotonic()-a.started)
    cm = np.zeros((7, 5, 57, 57), dtype=np.int64)
    sample_cm = np.zeros_like(cm)
    changes = np.zeros((7, 5, 5, 3, 12), dtype=np.int64)
    for si, scene in enumerate(SCENES):
        path = DEV/("evaluator/targets_%s.npz" % scene)
        a.file(path, target_map[str(path)])
        target = a.npz(path, ("point_id", "target"))
        stored, report = saved[scene], reports[scene]
        a.array(target["point_id"], stored["point_id"], "authorized target original alignment " + scene, bits=True)
        y, predictions, sample_ids = target["target"], stored["predictions"], stored["sample_point_id"]
        a.check(y.shape == (len(stored["point_id"]),) and y.dtype.kind in "iu" and np.all((y >= -1) & (y < 12)), "only base0..11 or unlabeled -1")
        keep = y >= 0
        sample_valid = sample_ids[y[sample_ids] >= 0]
        for b in range(5):
            np.add.at(cm[si, b], (y[keep], predictions[b, keep]), 1)
            np.add.at(sample_cm[si, b], (y[sample_valid], predictions[b, sample_valid]), 1)
        a.array(cm[si, 0].sum(axis=1)[:12], commits[scene]["base_counts"], "authorized per-class denominators")
        for reference in range(5):
            old = predictions[reference]
            for candidate in range(5):
                new = predictions[candidate]
                flags = ((old != y) & (new == y), (old == y) & (new != y), (old != y) & (new != y) & (new != old))
                for kind, flag in enumerate(flags):
                    changes[si, reference, candidate, kind] = np.bincount(y[keep & flag], minlength=12)
        for bi, branch in enumerate(BRANCHES[1:], 1):
            info = report["branches"][branch]
            changed = predictions[bi] != predictions[0]
            info.update(changed_authorized_base_points=int(np.count_nonzero(changed & keep)), changed_unlabeled_points=int(np.count_nonzero(changed & ~keep)),
                        corrected_vs_source=int(changes[si, 0, bi, 0].sum()), damaged_vs_source=int(changes[si, 0, bi, 1].sum()),
                        changed_wrong_to_wrong_vs_source=int(changes[si, 0, bi, 2].sum()))
            a.check(info["changed_authorized_base_points"] == int(changes[si, 0, bi].sum()), "all authorized changes classified")
    a.phase = "independent_CM_pairs_metrics_and_fixed_gates"
    evaluation = a.npz(OUT/"evaluation.npz", ("cm", "pair_changes", "sample_cm", "scene", "branch"))
    for key, value in (("cm", cm), ("sample_cm", sample_cm), ("pair_changes", changes)):
        a.array(evaluation[key], value, "entire independently recomputed " + key, bits=True)
    a.array(evaluation["scene"], SCENES, "evaluation scene order")
    a.array(evaluation["branch"], BRANCHES, "evaluation branch order")
    pooled, sampled = cm.sum(axis=0), sample_cm.sum(axis=0)
    metrics = [metric(item) for item in pooled]
    a.check(len(summary["results"]) == 5, "five result rows")
    for bi, branch in enumerate(BRANCHES):
        row = summary["results"][bi]
        a.check(row["branch"] == branch, "result branch order")
        a.array(row["cm"], pooled[bi], "pooled57 CM " + branch)
        for key, value in metrics[bi].items():
            a.tree(row[key], value, "pooled full point metric " + branch + "/" + key)
        a.tree(row["sample_only_diagnostic"], metric(sampled[bi]), "sample-only diagnostic " + branch)
        a.array(row["class_corrected_vs_source"], changes[:, 0, bi, 0].sum(axis=0), "class corrections " + branch)
        a.array(row["class_damaged_vs_source"], changes[:, 0, bi, 1].sum(axis=0), "class damage " + branch)
        a.check(set(row["per_scene"]) == set(SCENES), "all scene metrics present")
        for si, scene in enumerate(SCENES):
            expected = dict(metric(cm[si, bi]), corrected_vs_source=changes[si, 0, bi, 0].tolist(),
                            damaged_vs_source=changes[si, 0, bi, 1].tolist(), changed_wrong_to_wrong_vs_source=changes[si, 0, bi, 2].tolist(),
                            sample_only=metric(sample_cm[si, bi]))
            a.tree(row["per_scene"][scene], expected, "per-scene metrics/changes " + scene + "/" + branch)
    # Frozen earlier strong-simple result is read only; no method is rerun.
    oldpath = SELECTIVE/"selection/summary.json"
    a.file(oldpath, OLD_SHA)
    old = js(oldpath)
    a.check(old["cache_run_sha256"] == DEV_SHA and old["bank_manifest_sha256"] == "ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42" and old["best_strong_simple"] == "control_mean_margin", "frozen old strong identity")
    ref = old["frozen_outputs"]["control_mean_margin"]["base12"]
    oldcm = np.zeros((57, 57), dtype=np.int64)
    rawcm = np.asarray(ref["cm"], dtype=np.int64)
    a.check(rawcm.shape == (12, 57), "old strong CM schema")
    oldcm[:12] = rawcm
    oldmacro = metric(oldcm)["macro_iou"]
    a.close(oldmacro, OLD_MACRO, "fixed old strong macro independently recomputed")
    a.close(ref["macro_iou"], oldmacro, "old strong recorded metric")
    a.array(ref["baseline"]["cm"], pooled[0, :12], "old strong and current exact source baseline")
    best = 0
    for candidate in (1, 2, 3):
        if metrics[candidate]["macro_iou"] > metrics[best]["macro_iou"]:
            best = candidate
    delta = metrics[4]["macro_iou"] - metrics[best]["macro_iou"]
    current = changes[:, best, 4]
    net = current[:, 0].sum(axis=1) - current[:, 1].sum(axis=1)
    gates = dict(base_classes_present=metrics[0]["classes_present"], macro_gain_at_least_010pp=delta >= .10,
        cumulative_net_positive=int(net.sum()) > 0, at_least_five_positive_scenes=int(np.count_nonzero(net > 0)) >= 5,
        every_shuffle_at_least16=all(reports[s]["shuffle"]["actual_changed"] >= 16 for s in SCENES),
        main_not_identical_to_shuffle=any(reports[s]["main_vs_shuffle_changed_points"] > 0 for s in SCENES),
        main_not_identical_to_geometry_pool=any(reports[s]["main_vs_geometry_changed_points"] > 0 for s in SCENES),
        not_below_old_strong=metrics[4]["macro_iou"] >= oldmacro)
    comparison = dict(macro_gain_pp=delta, net_corrected=int(net.sum()), corrected=int(current[:, 0].sum()), damaged=int(current[:, 1].sum()),
        positive_net_scenes=int(np.count_nonzero(net > 0)), class_corrected=current[:, 0].sum(axis=0).tolist(), class_damaged=current[:, 1].sum(axis=0).tolist(),
        class_changed_wrong_to_wrong=current[:, 2].sum(axis=0).tolist(),
        per_scene={scene: dict(net_corrected=int(net[si]), corrected=int(current[si, 0].sum()), damaged=int(current[si, 1].sum()),
                              macro_gain_pp=metric(cm[si, 4])["macro_iou"]-metric(cm[si, best])["macro_iou"]) for si, scene in enumerate(SCENES)})
    decision = "continue_conditional" if all(gates.values()) else "stop"
    a.tree(summary["gates"], gates, "same best control fixed gates")
    a.tree(summary["main_comparison"], comparison, "same best control full comparison")
    a.check(summary["best_control_index"] == best and summary["best_control"] == BRANCHES[best], "fixed best control/tie order")
    a.check(summary["decision"] == decision, "independent fixed scientific decision")
    a.close(summary["old_strong_macro"], oldmacro, "old strong gate reference")
    rows = []
    for bi, branch in enumerate(BRANCHES):
        rows.append(dict(branch=branch, macro_iou=metrics[bi]["macro_iou"], sample_only_macro_iou=metric(sampled[bi])["macro_iou"],
            changed_vs_source=sum(reports[s]["branches"][branch]["changed_vs_source"] for s in SCENES) if bi else 0,
            corrected_vs_source=int(changes[:, 0, bi, 0].sum()), damaged_vs_source=int(changes[:, 0, bi, 1].sum()),
            changed_wrong_to_wrong_vs_source=int(changes[:, 0, bi, 2].sum()),
            changed_authorized_base_points=int(changes[:, 0, bi].sum())))
    return dict(decision=decision, gates=gates, best_control=BRANCHES[best], best_control_index=best, main_comparison=comparison,
                old_strong_macro=oldmacro, main_minus_old_strong_pp=metrics[4]["macro_iou"]-oldmacro, branches=rows,
                negative_control_identifiable_all_scenes=gates["every_shuffle_at_least16"],
                cm_shape=list(cm.shape), sample_cm_shape=list(sample_cm.shape), pair_changes_shape=list(changes.shape),
                all_saved_evaluation_tensors_exact=True, total_original_points=sum(reports[s]["raw_points"] for s in SCENES),
                total_sample_points=70000, total_decoded_masks=896)


def run(a, local_transfer):
    global np, linear_sum_assignment
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    summary, commits, target_map = seal_and_identity(a, local_transfer)
    equivalence = equivalence_and_state(a, summary)
    saved, reports = {}, {}
    for scene in SCENES:
        saved[scene], reports[scene] = verify_scene(a, scene, commits[scene], summary)
    scientific = evaluate(a, summary, commits, target_map, saved, reports)
    a.phase = "final_identity_checks"
    # Rehash the compact output/source/label evidence; avoid another large weight scan.
    for filename, expected in list(a.hashes.items()):
        path = Path(filename)
        if OUT in path.parents or ROOT/"code" in path.parents or DEV/"evaluator" in path.parents:
            a.check(digest(path) == expected, "final content identity " + filename)
        else:
            stat = path.stat()
            a.check((stat.st_size, stat.st_mtime_ns) == a.stats[filename], "final input metadata stability " + filename)
    return dict(scientific=scientific, scenes=reports, saved_cache_equivalence=equivalence,
        pre_gt_artifact_count=49, post_gt_artifact_count=50, local_transfer_verified=True, local_transfer_file_count=54,
        local_transfer_manifest_sha256=local_transfer, pre_gt_gate=a.gt_barrier, numpy_version=np.__version__,
        evidence_limits=[
            "No producer/helper/model import, training, encoder or decoder forward. Saved logits were not regenerated.",
            "All49 sealed artifacts,92 pre-GT inputs, A seal/private runtime and saved equivalence were verified before seven authorized base target arrays were read.",
            "Geometry sampling/FPS/prompts/exact legal maximum lexicographic permutation and common57-class mask postprocessing were independently recomputed from permitted inputs.",
            "Model state, strict loading, runtime identity, time and memory are checks of saved records and hashes, not independently replayed runtime behavior.",
            "The audit order does not independently establish the historical producer GT-access chronology or that saved logits were produced by the recorded model.",
            "The large checkpoint is hashed once. End-of-audit checks for non-output inputs use size/mtime stability and do not claim a second content-hash pass.",
            "Seven repeatedly exposed development scenes; base-only evaluation,57 prediction columns, no novel/HM claim. Sample-only metrics are diagnostic, never replacement success gates.",
        ])


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-transfer-sha256", required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError("Preserve existing audit: " + str(output))
    if output.parent != ROOT/"runs/audits" or not re.fullmatch("[0-9a-f]{64}", args.local_transfer_sha256):
        raise ValueError("Require isolated audit JSON and verified local transfer digest")
    output.parent.mkdir(parents=True, exist_ok=True)
    a = Audit(started)
    report = dict(status="running", audit_script_sha256=digest(__file__), cpu_threads=4, cuda_visible_devices="", wall_limit_seconds=110,
                  metric_atol=1e-10, metric_rtol=0)
    def timeout(signum, frame):
        raise TimeoutError("N5-B independent CPU audit exceeded110s")
    old_handler = signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, 110)
    try:
        report.update(run(a, args.local_transfer_sha256))
        a.check(digest(__file__) == report["audit_script_sha256"], "audit script unchanged")
        a.check(time.monotonic()-started <= 110, "total audit wall budget")
        report["status"], code = "passed", 0
    except Exception as error:
        report.update(status="failed", error=type(error).__name__ + ": " + str(error), traceback=traceback.format_exc())
        code = 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
    report.update(assertions=a.count, assertions_by_phase=dict(a.groups), last_phase=a.phase, verified_file_count=len(a.hashes),
                  verified_file_sha256=a.hashes, base_GT_access_gate=a.gt_barrier, elapsed_seconds=time.monotonic()-started)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(status=report["status"], assertions=a.count, verified_files=len(a.hashes), elapsed_seconds=report["elapsed_seconds"],
        decision=report.get("scientific", {}).get("decision"), output=str(output), output_sha256=digest(output),
        audit_script_sha256=report["audit_script_sha256"], error=report.get("error"))), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
