#!/usr/bin/env python3
"""Independent N4 saved-output audit. No producer import, fitting, or inference."""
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

SEEDS = (20261107, 20261108)
BRANCHES = ("raw_cosine", "linear_relation", "embedding_cosine", "nonlinear_relation")
A = ("scene0055", "scene0066", "scene0115", "scene0118", "scene0126", "scene0201")
B = ("scene0078", "scene0173", "scene0467", "scene0487", "scene0489", "scene0602")
COUNTS = {"linear_relation": 513, "embedding_cosine": 33088, "nonlinear_relation": 32897}
SOURCE_SHA = {
    "run_probe.py": "898513ce9a39d7064f41c4abbe22bf14bada94dea43d37f7b9a16cead31083f1",
    "test_probe.py": "c719dbb8304b44a94c14755a319608547c538cb55d0312be16eb5fc7be130f20",
    "dispatch_probe.py": "e7666f1fcef52c066627c7a91271051a844f8b0ab050d3dfd9f0f0436ce65e2f",
    "test_dispatch.py": "bc5eeccf957895ab84c923d746c58bf9b74c106f19c5efa6e94c44a8e913b8a9",
}
INPUT_SHA = {
    "control_memory": "0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a",
    "manifest": "ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42",
}
SNAPSHOT_SHA = {
    "summary.json": "e92a1451d8c9a9e8d555a1c32bbaaea99eed046ea5777381c92cb8978150e43f",
    "prediction_seal.json": "2cbb12328ce09a5d348f5500252cad800dc10aa96f36b8a8231fa7de913bbef4",
    "evaluation.npz": "e95699746371f742bdc6a75c6712b9fdebf02aa1d16fe5fc0a0509771565d29e",
    "data_boundary.json": "8a246afdc486982c1cdb95e8ba58ed380ed2d1ddd92a9d63637d9c19661e7b4c",
    "runtime.json": "f284856596402e365c8c43b267af3d308a6a44828f89e6bb682f6efe96d61244",
    "run.json": "55d3bfb6e2b8ccbabeb49438343cc98d78c33965830dab4f87d4cca448f9ec6b",
    "progress.json": "55d3bfb6e2b8ccbabeb49438343cc98d78c33965830dab4f87d4cca448f9ec6b",
}
PARAMETERS = dict(
    seeds=list(SEEDS), steps=600, way=4, support=16, query=16, input_dim=256, hidden=64,
    optimizer="AdamW", lr=.001, weight_decay=.0001, logit_scale=10., grad_clip=5., dtype="float32",
    AMP=False, scheduler=False, dropout=False, early_stopping=False,
    room_sides=dict(A=list(A), B=list(B)),
    episode_rng="numpy.default_rng(seed), class choice then independent equal-probability A/B direction",
    control_tie_order=list(BRANCHES[:3]), room_score_weight="equal weight per remaining physical room within class",
    raw_normalization="row L2, zero stays zero; float32 norm floor 1e-12",
    support_summary="mean raw-L2 support then L2; no source prototype edits",
)
MODEL_SHAPES = {
    "linear_relation": {"weight": (1, 512), "bias": (1,)},
    "embedding_cosine": {"0.weight": (64, 256), "0.bias": (64,), "2.weight": (256, 64), "2.bias": (256,)},
    "nonlinear_relation": {"0.weight": (64, 512), "0.bias": (64,), "2.weight": (1, 64), "2.bias": (1,)},
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Audit:
    def __init__(self, started):
        self.started = started
        self.phase = "identity_and_seal"
        self.count = 0
        self.groups = collections.Counter()
        self.hashes = {}
        self.label_access = None

    def check(self, condition, name):
        self.count += 1
        self.groups[self.phase] += 1
        if not bool(condition):
            raise AssertionError(self.phase + ": " + name)

    def array(self, actual, expected, name, bits=False):
        actual, expected = np.asarray(actual), np.asarray(expected)
        good = actual.shape == expected.shape and np.array_equal(actual, expected)
        if bits:
            good = good and actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes()
        self.check(good, name)

    def close(self, actual, expected, name):
        actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
        self.check(actual.shape == expected.shape and np.isfinite(actual).all() and np.isfinite(expected).all()
                   and np.allclose(actual, expected, rtol=0, atol=1e-10), name)

    def file(self, path, expected=None):
        path = Path(path)
        actual = digest(path)
        self.check(bool(re.fullmatch("[0-9a-f]{64}", actual)), "SHA format " + path.name)
        if expected is not None:
            self.check(actual == expected, "SHA mismatch " + str(path))
        self.hashes[str(path)] = actual
        return actual

    def npz(self, path, keys=None):
        with np.load(path, allow_pickle=False) as archive:
            self.check(len(archive.files) == len(set(archive.files)), "unique NPZ fields " + Path(path).name)
            if keys is not None:
                self.check(set(archive.files) == set(keys), "exact NPZ schema " + Path(path).name)
            return {key: archive[key] for key in archive.files}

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


def required_artifacts():
    names = {"split_identity.npz", "candidate_room_indices.npz"}
    for seed in SEEDS:
        names.update("seed_%d/%s" % (seed, name) for name in ("episodes.npz", "predictions.npz"))
        for branch in BRANCHES[1:]:
            names.add("seed_%d/%s.pt" % (seed, branch))
            names.add("seed_%d/%s_training.json" % (seed, branch))
    return names


def verify_seal(audit, root, bank):
    out = root / "runs/probe"
    for name, value in SOURCE_SHA.items():
        audit.file(root / "code" / name, value)
    audit.file(bank / "control_memory.npz", INPUT_SHA["control_memory"])
    audit.file(bank / "manifest.json", INPUT_SHA["manifest"])
    for name, value in SNAPSHOT_SHA.items():
        audit.file(out / name, value)
    seal, summary = json_read(out / "prediction_seal.json"), json_read(out / "summary.json")
    names = required_artifacts()
    audit.check(len(names) == 18 and set(seal["artifacts"]) == names, "exact 18 pre-evaluation artifacts")
    audit.check(len(summary["artifact_sha256"]) == 19 and set(summary["artifact_sha256"]) == names | {"evaluation.npz"}, "exact 19 summary artifacts")
    audit.check(summary["prediction_seal_sha256"] == SNAPSHOT_SHA["prediction_seal.json"], "summary binds complete seal")
    for name in sorted(names):
        audit.check(summary["artifact_sha256"][name] == seal["artifacts"][name], "summary/seal artifact binding " + name)
        audit.file(out / name, seal["artifacts"][name])
    audit.check(summary["artifact_sha256"]["evaluation.npz"] == SNAPSHOT_SHA["evaluation.npz"], "evaluation SHA binding")
    for key, filename in (("data_boundary_sha256", "data_boundary.json"), ("runtime_sha256", "runtime.json")):
        audit.check(seal[key] == SNAPSHOT_SHA[filename], key)
    science_source = {name: SOURCE_SHA[name] for name in ("run_probe.py", "test_probe.py")}
    boundary = json_read(out / "data_boundary.json")
    for name, record in (("seal", seal), ("summary", summary), ("boundary", boundary)):
        audit.check(record["source_sha256"] == science_source, name + " fixed scientific source")
        audit.check(record["input_sha256"] == INPUT_SHA, name + " fixed inputs")
        audit.check(record["parameters"] == PARAMETERS, name + " fixed parameters")
    audit.check(seal["seeds"] == list(SEEDS) and seal["branches"] == list(BRANCHES), "two seeds/four branches")
    audit.check(seal["predictions_before_query_evaluation"] is True, "recorded global seal declaration")
    audit.check(seal["total_steps"] == summary["total_steps"] == 3600, "recorded 3600 steps")
    audit.check(summary["trained_models"] == seal["trained_models"] and len(seal["trained_models"]) == 6, "six model record bindings")
    for field in ("method_success", "formal_eligible", "unlock_locked_validation", "encoder_unseen", "source_model_loaded"):
        audit.check(summary[field] is False, "summary scope " + field)
    audit.check(summary["status"] == "completed" and summary["completed"] is True, "completed summary")
    audit.check(0 < summary["elapsed_seconds"] <= summary["wall_seconds"] == 900, "recorded producer budget")
    for key, value in (("base_train_points", 1529), ("excluded_novel_points", 62), ("query_points", 5544), ("candidate_pool_points", 7073)):
        audit.check(boundary[key] == value, "boundary " + key)
    run, progress = json_read(out / "run.json"), json_read(out / "progress.json")
    audit.check(run == progress and run["status"] == "completed" and run["completed"] is True, "terminal status agreement")
    audit.check(run["index"] == run["total"] == run["total_steps"] == 3600, "terminal fixed step count")
    audit.check(run["decision"] == summary["decision"] and 0 < run["elapsed_seconds"] <= 900, "terminal decision/budget")
    runtime = json_read(out / "runtime.json")
    audit.check(summary["runtime"] == runtime and runtime["physical_gpu"] == 7 and runtime["cpu_threads"] == 4 and runtime["AMP"] is False, "recorded runtime binding")
    for name in ("probe.launch.json", "probe.json"):
        audit.file(root / "jobs" / name)
    launch, job = json_read(root / "jobs/probe.launch.json"), json_read(root / "jobs/probe.json")
    audit.check(launch["source_sha256"] == SOURCE_SHA, "launch binds all four reviewed source files")
    audit.check(launch["input_sha256"] == {"control_memory.npz": INPUT_SHA["control_memory"], "manifest.json": INPUT_SHA["manifest"]}, "launch fixed inputs")
    audit.check(launch["gpu"] == 7 and launch["cpu_threads"] == 4 and launch["wall_seconds"] == 900 and launch["outer_wall_seconds"] == 930, "dispatch limits")
    audit.check(launch["automatic_next_stage"] is False, "no automatic next stage")
    audit.check(launch["argv"][1:] == ["-I", "-B", str(root / "code/run_probe.py"), "--bank-dir", str(bank), "--out-dir", str(out), "--wall-seconds", "900"], "launched exact probe paths/arguments")
    audit.check(job["status"] == "completed" and job["returncode"] == 0 and job["child_pid"] == run["pid"], "owned worker rc0 identity")
    audit.check(0 < job["elapsed_seconds"] <= 930, "dispatch recorded wall budget")
    return seal, summary


def verify_outputs_before_labels(audit, root, seal):
    audit.phase = "sealed_arrays_before_labels"
    out = root / "runs/probe"
    split = audit.npz(out / "split_identity.npz", ("base_index", "excluded_index", "query_index", "candidate_pool_index", "scene", "room", "point_id", "coord"))
    for key, size in (("base_index", 1529), ("excluded_index", 62), ("query_index", 5544), ("candidate_pool_index", 7073)):
        index = split[key]
        audit.check(index.shape == (size,) and index.dtype.kind in "iu", "split index shape/type " + key)
        audit.check(np.all((index >= 0) & (index < 7135)) and np.all(np.diff(index) > 0), "split sorted unique bounds " + key)
    audit.check(split["scene"].shape == split["room"].shape == split["point_id"].shape == (7135,), "all original identities present")
    audit.check(split["coord"].shape == (7135, 3) and np.isfinite(split["coord"]).all(), "original coordinates finite")
    query, pool = split["query_index"], split["candidate_pool_index"]
    scores = []
    for seed in SEEDS:
        saved = audit.npz(out / ("seed_%d/predictions.npz" % seed), ("scores", "predictions", "query_index", "candidate_pool_index", "query_scene", "query_room", "query_point_id", "candidate_scene", "candidate_room", "candidate_point_id"))
        audit.check(saved["scores"].shape == (4, 5544, 57) and saved["scores"].dtype == np.float32 and np.isfinite(saved["scores"]).all(), "all four complete score arrays " + str(seed))
        audit.check(saved["predictions"].shape == (4, 5544) and saved["predictions"].dtype.kind in "iu", "prediction schema " + str(seed))
        audit.array(saved["predictions"], np.argmax(saved["scores"], axis=2), "argmax with smallest-class tie " + str(seed))
        audit.array(saved["query_index"], query, "saved query index " + str(seed), bits=True)
        audit.array(saved["candidate_pool_index"], pool, "saved pool index " + str(seed), bits=True)
        for prefix, index in (("query", query), ("candidate", pool)):
            for key in ("scene", "room", "point_id"):
                audit.array(saved[prefix + "_" + key], split[key][index], prefix + " identity " + key, bits=True)
        scores.append(saved)
    audit.array(scores[0]["scores"][0], scores[1]["scores"][0], "raw cosine scores identical across seeds", bits=True)
    audit.array(scores[0]["predictions"][0], scores[1]["predictions"][0], "raw cosine predictions identical across seeds", bits=True)
    evaluation = audit.npz(out / "evaluation.npz", ("cm", "seeds", "branches"))
    audit.check(evaluation["cm"].shape == (2, 4, 57, 57) and evaluation["cm"].dtype.kind in "iu", "saved CM shape/type")
    audit.array(evaluation["seeds"], np.asarray(SEEDS), "evaluation seed order")
    audit.array(evaluation["branches"], np.asarray(BRANCHES), "evaluation branch order")
    return split, scores, evaluation


def read_authorized_bank_after_seal(audit, bank):
    audit.phase = "authorized_bank_and_split"
    audit.check(audit.label_access is None, "single authorized label-read barrier")
    audit.label_access = dict(full_seal_verified=True, pre_gt_artifacts_verified=18, summary_artifacts_verified=19,
                              all_eight_saved_scores_verified=True, checks_before_label_read=audit.count,
                              elapsed_before_label_read=time.monotonic() - audit.started,
                              allowed_npz_fields=["label", "scene", "point_id", "coord"], feature_array_read=False)
    with np.load(bank / "control_memory.npz", allow_pickle=False) as archive:
        audit.check(len(archive.files) == len(set(archive.files)), "bank NPZ unique fields")
        data = {key: archive[key] for key in ("label", "scene", "point_id", "coord")}
    labels, scans, ids = data["label"], data["scene"], data["point_id"]
    audit.check(labels.shape == scans.shape == ids.shape == (7135,) and labels.dtype.kind in "iu" and ids.dtype.kind in "iu", "bank label/identity schema")
    audit.array(np.unique(labels), np.arange(57), "all bank classes")
    audit.check(all(re.fullmatch(r"scene\d{4}_\d{2}", str(scan)) for scan in scans), "bank scan syntax")
    audit.check(np.all(ids >= 0) and len(set(zip(scans.tolist(), ids.tolist()))) == 7135, "7135 unique original points")
    audit.check(data["coord"].shape == (7135, 3) and np.isfinite(data["coord"]).all(), "bank coordinate schema")
    rooms = np.asarray([str(scan)[:9] for scan in scans])
    manifest = json_read(bank / "manifest.json")
    encoded = json.dumps(manifest["identity"], sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    audit.check(hashlib.sha256(encoded).hexdigest() == manifest["identity_sha256"] == "628d8e43e66779aa0b7801a2ee751b5230efcba7c8351f7df754d0792c0b37d9", "bank identity chain")
    audit.check(manifest["control_memory_sha256"] == INPUT_SHA["control_memory"] and manifest["control_nodes"] == 7135, "bank memory binding")
    audit.check(manifest["num_base"] == 12 and manifest["num_classes"] == 57, "bank base-first class counts")
    audit.check(all(manifest["physical_scene_by_scene"][str(scan)] == str(room) for scan, room in zip(scans, rooms)), "manifest physical rooms")
    return data, rooms


def verify_split_and_candidates(audit, out, split, data, rooms):
    labels, scans = data["label"], data["scene"]
    for key in ("scene", "point_id", "coord"):
        audit.array(split[key], data[key], "split/bank original " + key, bits=True)
    audit.array(split["room"], rooms, "physical room derived from every scan", bits=True)
    base = np.where(labels < 12)[0]
    training_rooms = set(rooms[base].tolist())
    audit.check(training_rooms == set(A) | set(B) and len(training_rooms) == 12, "fixed base training rooms")
    in_training_room = np.isin(rooms, sorted(training_rooms))
    excluded = np.where((labels >= 12) & in_training_room)[0]
    query = np.where((labels >= 12) & ~in_training_room)[0]
    pool = np.sort(np.concatenate((base, query)))
    for key, value, size in (("base_index", base, 1529), ("excluded_index", excluded, 62), ("query_index", query, 5544), ("candidate_pool_index", pool, 7073)):
        audit.check(len(value) == size, "independent split count " + key)
        audit.array(split[key], value, "independent split index " + key)
    audit.check({str(r): int(np.count_nonzero(rooms[excluded] == r)) for r in np.unique(rooms[excluded])} == {"scene0126": 30, "scene0487": 32}, "both overlap rooms fully excluded")
    audit.check(len(np.unique(scans[query])) == 223 and len(np.unique(rooms[query])) == 179, "eligible query scans/rooms")
    audit.array(np.unique(labels[query]), np.arange(12, 57), "45 eligible novel classes")
    class_rooms = [set(rooms[pool[labels[pool] == c]].tolist()) for c in range(57)]
    for c in range(57):
        if c < 12:
            audit.check(len(class_rooms[c]) == 2 and len(class_rooms[c] & set(A)) == len(class_rooms[c] & set(B)) == 1, "base class has one room on each side " + str(c))
        else:
            audit.check(4 <= len(class_rooms[c]) <= 5 and not class_rooms[c] & training_rooms, "novel class authorized room pool " + str(c))
    query_rooms = np.unique(rooms[query])
    candidates = audit.npz(out / "candidate_room_indices.npz", ["query_rooms"] + ["room_%03d_candidate_index" % i for i in range(len(query_rooms))])
    audit.array(candidates["query_rooms"], query_rooms, "candidate query-room order", bits=True)
    audit.phase = "whole_room_exclusion_and_57_classes"
    retained = []
    for i, room in enumerate(query_rooms):
        actual = candidates["room_%03d_candidate_index" % i]
        expected = pool[rooms[pool] != room]
        audit.check(actual.dtype.kind in "iu", "candidate integer indices " + str(room))
        audit.array(actual, expected, "exact all-class/all-scan room exclusion " + str(room))
        audit.check(not np.any(rooms[actual] == room), "no same-room support " + str(room))
        audit.check(not np.intersect1d(actual, query[rooms[query] == room]).size, "no query original point in support " + str(room))
        audit.array(np.unique(labels[actual]), np.arange(57), "complete57 " + str(room))
        remaining = [len(class_rooms[c] - {str(room)}) for c in range(57)]
        audit.check(all(n == 2 for n in remaining[:12]) and min(remaining[12:]) >= 3, "remaining class-room counts " + str(room))
        retained.append(len(actual))
    return dict(base_points=len(base), excluded_novel_points=len(excluded), query_points=len(query), candidate_pool_points=len(pool),
                query_scans=223, query_physical_rooms=len(query_rooms), complete_classes_per_query_room=57,
                candidate_points_min=min(retained), candidate_points_max=max(retained), overlap_room_points={"scene0126": 30, "scene0487": 32})


def verify_episodes_and_models(audit, out, split, labels, rooms, seal):
    audit.phase = "base_only_episodes"
    base = split["base_index"]
    base_labels, base_rooms = labels[base], rooms[base]
    records = []
    models = []
    import torch
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    audit.check(torch.get_num_threads() == 4 and os.environ["CUDA_VISIBLE_DEVICES"] == "", "audit CPU4/GPU hidden")
    for seed in SEEDS:
        audit.phase = "base_only_episodes"
        prefix = "seed_%d/" % seed
        episode = audit.npz(out / (prefix + "episodes.npz"), ("support_local_index", "query_local_index", "support_bank_index", "query_bank_index", "classes", "direction", "local_query_target"))
        for key in ("support_local_index", "query_local_index", "support_bank_index", "query_bank_index"):
            audit.check(episode[key].shape == (600, 4, 16) and episode[key].dtype.kind in "iu", "episode schema " + key)
        audit.check(episode["classes"].shape == (600, 4) and episode["classes"].dtype.kind in "iu" and np.all((episode["classes"] >= 0) & (episode["classes"] < 12)), "600 base-only four-way class selections")
        audit.check(episode["direction"].shape == (600,) and np.isin(episode["direction"], (0, 1)).all(), "600 fixed two-side directions")
        audit.array(episode["local_query_target"], np.repeat(np.arange(4), 16), "64 four-way local training targets")
        for side in ("support", "query"):
            local = episode[side + "_local_index"]
            audit.check(np.all((local >= 0) & (local < len(base))), "base matrix bounds " + side)
            audit.array(episode[side + "_bank_index"], base[local], "local-to-original base identity " + side)
            audit.array(base_labels[local], np.broadcast_to(episode["classes"][:, :, None], local.shape), "episode points match selected base class " + side)
            audit.check(np.all(labels[episode[side + "_bank_index"]] < 12), "no novel original points " + side)
        for step in range(600):
            sup, qry = episode["support_local_index"][step], episode["query_local_index"][step]
            cs = episode["classes"][step]
            allowed_s, allowed_q = (set(A), set(B)) if episode["direction"][step] == 0 else (set(B), set(A))
            srooms = set(base_rooms[sup.ravel()].tolist())
            qrooms = set(base_rooms[qry.ravel()].tolist())
            audit.check(len(set(cs.tolist())) == 4, "four distinct base classes")
            audit.check(srooms <= allowed_s and qrooms <= allowed_q, "global room sides for all classes")
            audit.check(not srooms & qrooms, "no cross-class support/query room overlap")
            for c in range(4):
                audit.check(len(np.unique(sup[c])) == 16, "support without replacement")
                audit.check(len(np.unique(qry[c])) == 16, "query without replacement")
        audit.phase = "six_saved_models_and_training_records"
        for branch in BRANCHES[1:]:
            record = json_read(out / (prefix + branch + "_training.json"))
            audit.check(record["seed"] == seed and record["steps"] == 600, "fixed model seed/steps")
            audit.check(record["episode_sha256"] == seal["artifacts"][prefix + "episodes.npz"], "three branches share sealed episode identity")
            audit.array(record["training_bank_index"], base, "recorded base-only original training points")
            audit.check(record["training_physical_rooms"] == sorted(set(A) | set(B)), "recorded 12 training rooms")
            audit.check(record["train_classes"] == list(range(12)), "recorded training classes0..11")
            for key in ("base_only_training", "no_early_stopping", "eval", "frozen"):
                audit.check(record[key] is True, "recorded declaration " + key)
            for key in ("novel_used_for_training", "query_used_for_early_stop"):
                audit.check(record[key] is False, "recorded declaration " + key)
            audit.check(record["optimizer"] == dict(name="AdamW", lr=.001, weight_decay=.0001) and record["logit_scale"] == 10 and record["clip_norm"] == 5, "recorded fixed training settings")
            audit.check(record["source_sha256"] == seal["source_sha256"], "training source binding")
            for key in ("loss", "preclip_gradient_norm"):
                values = np.asarray(record[key], dtype=np.float64)
                audit.check(values.shape == (600,) and np.isfinite(values).all() and np.all(values >= 0), "600 finite nonnegative " + key)
            weights = torch.load(out / (prefix + branch + ".pt"), map_location="cpu", weights_only=True)
            audit.check(isinstance(weights, dict) and set(weights) == set(MODEL_SHAPES[branch]), "exact saved parameter keys " + branch)
            state_digest = hashlib.sha256()
            count = 0
            for key in sorted(weights):
                tensor = weights[key]
                audit.check(isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu" and tensor.dtype == torch.float32 and tuple(tensor.shape) == MODEL_SHAPES[branch][key], "saved parameter type/shape " + branch + "/" + key)
                array = tensor.detach().contiguous().numpy()
                audit.check(np.isfinite(array).all(), "finite saved parameters " + branch + "/" + key)
                count += array.size
                state_digest.update(json.dumps([key, str(array.dtype), list(array.shape)]).encode())
                state_digest.update(array.tobytes())
            audit.check(count == record["parameter_count"] == COUNTS[branch], "actual saved parameter count " + branch)
            audit.check(state_digest.hexdigest() == record["final_state_sha256"], "actual final model-state digest " + branch)
            audit.check(bool(re.fullmatch("[0-9a-f]{64}", record["initial_state_sha256"])) and record["initial_state_sha256"] != record["final_state_sha256"], "recorded initial/final state differ")
            records.append(dict(seed=seed, branch=branch, episode_sha256=record["episode_sha256"], parameter_count=count))
            models.append(dict(seed=seed, branch=branch, parameter_count=count, saved_state_sha256=state_digest.hexdigest(),
                               finite_training_losses=600, finite_preclip_gradient_norms=600))
            del weights
    audit.check(records == seal["trained_models"], "all six sealed model/episode records")
    audit.check(seal["artifacts"]["seed_20261107/episodes.npz"] != seal["artifacts"]["seed_20261108/episodes.npz"], "distinct two-seed episode artifacts")
    return models, dict(torch=torch.__version__, numpy=np.__version__, cpu_threads=torch.get_num_threads(), cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"])


def recompute_metrics(audit, saved, split, labels, summary, evaluation):
    audit.phase = "independent_saved_prediction_metrics"
    y = labels[split["query_index"]]
    query_rooms = split["room"][split["query_index"]]
    all_cm = np.zeros((2, 4, 57, 57), dtype=np.int64)
    seed_reports = []
    passed = []
    audit.check([row["seed"] for row in summary["seeds"]] == list(SEEDS), "summary seed order")
    for s, seed in enumerate(SEEDS):
        observed = summary["seeds"][s]
        audit.check(len(observed["rows"]) == 4, "four summary rows per seed")
        recomputed = []
        for b, branch in enumerate(BRANCHES):
            prediction = saved[s]["predictions"][b]
            cm = all_cm[s, b]
            np.add.at(cm, (y, prediction), 1)
            counts = cm.sum(axis=1)[12:]
            correct = np.diag(cm)[12:]
            audit.check(np.all(counts > 0) and int(cm.sum()) == 5544 and not cm[:12].any(), "all45 novel denominators/full57 columns")
            class_accuracy = 100. * correct / counts
            per_room = {}
            for room in np.unique(query_rooms):
                mask = query_rooms == room
                n = int(np.count_nonzero(mask))
                ncorrect = int(np.count_nonzero(prediction[mask] == y[mask]))
                per_room[str(room)] = dict(points=n, correct=ncorrect, accuracy=100. * ncorrect / n,
                                           novel_to_base=int(np.count_nonzero(prediction[mask] < 12)))
            row = dict(branch=branch, macro_accuracy=float(np.mean(class_accuracy)), micro_accuracy=float(100. * int(correct.sum()) / len(y)),
                       class_accuracy=class_accuracy.tolist(), class_counts=counts.tolist(),
                       novel_to_base_percent=float(100. * int(cm[:, :12].sum()) / len(y)), cm=cm.tolist(), per_room=per_room)
            actual = observed["rows"][b]
            audit.check(set(actual) == set(row), "metric field coverage " + branch)
            audit.array(actual["cm"], cm, "independent CM equals summary " + branch)
            audit.array(evaluation["cm"][s, b], cm, "independent CM equals evaluation " + branch)
            audit.array(actual["class_counts"], counts, "45 exact class denominators " + branch)
            audit.close(actual["class_accuracy"], class_accuracy, "45 class accuracies " + branch)
            audit.check(actual["branch"] == branch, "branch order")
            for key in ("macro_accuracy", "micro_accuracy", "novel_to_base_percent"):
                audit.close(actual[key], row[key], key + "/" + branch)
            audit.tree(actual["per_room"], per_room, "per-room metrics/" + branch)
            recomputed.append(row)
        control = 0
        for index in (1, 2):
            if recomputed[index]["macro_accuracy"] > recomputed[control]["macro_accuracy"]:
                control = index
        main, ref = recomputed[3], recomputed[control]
        macro_gain = main["macro_accuracy"] - ref["macro_accuracy"]
        micro_gain = main["micro_accuracy"] - ref["micro_accuracy"]
        improved = int(np.count_nonzero(np.asarray(main["class_accuracy"]) > np.asarray(ref["class_accuracy"])))
        gates = dict(macro_at_least_one_pp=macro_gain >= 1., micro_not_lower=main["micro_accuracy"] >= ref["micro_accuracy"], at_least_23_classes=improved >= 23)
        mainpred, refpred = saved[s]["predictions"][3], saved[s]["predictions"][control]
        masks = dict(corrected=(mainpred == y) & (refpred != y), damaged=(mainpred != y) & (refpred == y),
                     changed_wrong_to_wrong=(mainpred != y) & (refpred != y) & (mainpred != refpred))
        class_changes = {name: [int(np.count_nonzero(mask & (y == c))) for c in range(12, 57)] for name, mask in masks.items()}
        room_changes = {str(room): {name: int(np.count_nonzero(mask & (query_rooms == room))) for name, mask in masks.items()} for room in np.unique(query_rooms)}
        comparison = dict(best_control=BRANCHES[control], best_control_index=control, macro_gain_pp=macro_gain, micro_gain_pp=micro_gain,
                          strictly_improved_classes=improved, gates=gates, passed=all(gates.values()), class_changes=class_changes, room_changes=room_changes)
        audit.tree(observed["comparison"], comparison, "fixed best-control tie/three gates/changes")
        audit.check(int(np.count_nonzero(masks["corrected"])) - int(np.count_nonzero(masks["damaged"])) == int(np.trace(all_cm[s, 3]) - np.trace(all_cm[s, control])), "correction/damage count identity")
        passed.append(comparison["passed"])
        concise_rows = [{key: row[key] for key in ("branch", "macro_accuracy", "micro_accuracy", "novel_to_base_percent", "class_accuracy", "class_counts")} for row in recomputed]
        concise_comparison = {key: value for key, value in comparison.items() if key not in ("class_changes", "room_changes")}
        concise_comparison["change_totals"] = {name: int(np.count_nonzero(mask)) for name, mask in masks.items()}
        seed_reports.append(dict(seed=seed, rows=concise_rows, comparison=concise_comparison))
    decision = "continue_conditional" if all(passed) else "stop"
    audit.check(summary["decision"] == decision, "independent two-seed scientific decision")
    audit.array(evaluation["cm"], all_cm, "entire CM[2,4,57,57] exact")
    return dict(decision=decision, seeds=seed_reports, cm_shape=list(all_cm.shape), all_cm_exact=True,
                query_points=5544, novel_classes=45, candidate_classes=57, evaluated_query_rooms=179,
                all_per_room_metrics_and_class_room_changes_match=True, raw_cosine_cross_seed_bitwise_equal=True)


def run_audit(audit, root, bank):
    global np
    import numpy as np
    seal, summary = verify_seal(audit, root, bank)
    split, saved, evaluation = verify_outputs_before_labels(audit, root, seal)
    data, rooms = read_authorized_bank_after_seal(audit, bank)
    split_report = verify_split_and_candidates(audit, root / "runs/probe", split, data, rooms)
    models, runtime = verify_episodes_and_models(audit, root / "runs/probe", split, data["label"], rooms, seal)
    scientific = recompute_metrics(audit, saved, split, data["label"], summary, evaluation)
    audit.phase = "end_identity_recheck"
    for filename, expected in list(audit.hashes.items()):
        audit.check(digest(filename) == expected, "unchanged throughout audit " + filename)
    return dict(split=split_report, saved_models=models, audit_runtime=runtime, scientific=scientific,
                pre_gt_artifact_count=18, summary_artifact_count=19,
                producer_recorded_elapsed_seconds=summary["elapsed_seconds"], producer_recorded_steps=summary["total_steps"],
                evidence_limits=[
                    "This audit reads saved artifacts only; no producer import, model construction, forward, training, or prediction regeneration.",
                    "All 18 pre-evaluation artifacts, the seal, and the 19-entry summary artifact map were verified before this audit read bank labels.",
                    "The producer loaded authorized bank labels for split/support grouping before sealing. Saved declarations and hashes do not independently prove historical label-access timing, absence of leakage, or actual optimizer execution.",
                    "Episodes, loss records and final parameter tensors are checked; their historical use at every step and scores originating from those weights are not dynamically replayed.",
                    "This is a 5544-point support-bank novel-class diagnostic with an exposed source encoder, not dev/locked/val scene evaluation, formal HM, or base retention.",
                ])


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--bank", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seconds", type=float, default=110.)
    parser.add_argument("--local-transfer-digest", required=True)
    parser.add_argument("--local-transfer-count", type=int, required=True)
    parser.add_argument("--local-snapshot", required=True)
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{64}", args.local_transfer_digest) or args.local_transfer_count != 25:
        raise ValueError("Require the independently measured local 25-file transfer manifest digest")
    root, bank, output = Path(args.root).resolve(), Path(args.bank).resolve(), Path(args.output).resolve()
    if not 0 < args.seconds <= 115:
        raise ValueError("Audit limit must be in (0,115] with an external 120-second timeout")
    if output.exists():
        raise FileExistsError("Preserve existing audit output: " + str(output))
    if output.parent != root / "runs/audits":
        raise ValueError("Audit JSON must be isolated in ROOT/runs/audits")
    output.parent.mkdir(parents=True, exist_ok=True)
    audit = Audit(started)
    report = dict(status="running", audit_script=str(Path(__file__).resolve()), audit_script_sha256=digest(__file__),
                  root=str(root), bank=str(bank), wall_limit_seconds=args.seconds, numeric_tolerance_atol=1e-10, numeric_tolerance_rtol=0)

    def timeout_handler(signum, frame):
        raise TimeoutError("Independent audit wall budget exhausted")

    old_handler = signal.signal(signal.SIGALRM, timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, args.seconds)
    try:
        report.update(run_audit(audit, root, bank))
        audit.phase = "local_transfer_identity"
        probe = root / "runs/probe"
        transfer_names = required_artifacts() | set(SNAPSHOT_SHA)
        remote_transfer = {name: audit.hashes[str(probe / name)] for name in sorted(transfer_names)}
        transfer_digest = hashlib.sha256(json.dumps(remote_transfer, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        audit.check(len(remote_transfer) == args.local_transfer_count == 25, "complete 25-file local transfer manifest")
        audit.check(transfer_digest == args.local_transfer_digest, "local copy and remote sealed output manifest agree")
        report.update(local_transfer_verified=True, local_transfer_file_count=25, local_snapshot_path=args.local_snapshot,
                      local_transfer_manifest_sha256=args.local_transfer_digest, remote_transfer_manifest_sha256=transfer_digest,
                      local_transfer_evidence="Independent local SHA-only check of 18 sealed artifacts and seven metadata/evaluation files; no repeated metrics.")
        audit.check(time.monotonic() - started <= args.seconds, "audit total wall budget")
        audit.check(digest(__file__) == report["audit_script_sha256"], "audit script unchanged")
        report["status"] = "passed"
        code = 0
    except Exception as error:
        report.update(status="failed", error=type(error).__name__ + ": " + str(error), traceback=traceback.format_exc())
        code = 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
    report.update(assertions=audit.count, assertions_by_phase=dict(audit.groups), last_phase=audit.phase,
                  verified_file_count=len(audit.hashes), verified_file_sha256=audit.hashes,
                  label_access_barrier=audit.label_access, elapsed_seconds=time.monotonic() - started)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(status=report["status"], assertions=audit.count, verified_files=len(audit.hashes),
                          elapsed_seconds=report["elapsed_seconds"], decision=report.get("scientific", {}).get("decision"),
                          output=str(output), output_sha256=digest(output), audit_script_sha256=report["audit_script_sha256"],
                          error=report.get("error")), ensure_ascii=False), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
