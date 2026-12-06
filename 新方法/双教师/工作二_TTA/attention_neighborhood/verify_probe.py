#!/usr/bin/env python3
"""Independent CPU verification of saved N8 evidence; never imports the producer.

Only saved files beneath --out-dir are read. No GPU, model, remote GT, training,
or attention recomputation is used. Run with Python -I -B.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import sys
import time
import zipfile

sys.dont_write_bytecode = True
import numpy as np

BRANCHES = ("source", "global_geometry", "window_geometry", "shuffled_geometry")
SCENES = ("scene0392_00", "scene0181_01", "scene0276_00", "scene0445_01",
          "scene0336_01", "scene0656_01", "scene0617_00")
ROOT_FILES = ("runtime.json", "input_identity.json", "model_state.json", "costs.json")
SCENE_FILES = ("predictions.npz", "fragment_parity.json", "costs.json", "commit.json")
PREDICTION_KEYS = {"branch", "prob", "pred", "counts", "coord", "point_id", "replay_pred"}
HISTORICAL_SIMPLE = 92.40153554657172
MODEL_SHA = "a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b"
FIXED_INPUTS = {
    "feature_io.py": "1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360",
    "cfg_regis1.py": "4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2",
    "regis1_model_last.pth": "9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65",
    "work2_selective_20261106/runs/bank/manifest.json": "ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42",
    "work2_selective_20261106/runs/dev/run.json": "329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921",
    "pointcept/datasets/defaults.py": "8fa1174d41d00960496f7087718557e73f77acb28719ce257a2b581fb51a76f3",
    "pointcept/datasets/preprocessing/scannet/meta_data/scannet200_constants.py": "868ee0946d7aa382526d858fe89377a567da2761518bfffa9194d0253187f362",
    "pointcept/datasets/scannet.py": "22e0866f25174b5c9fea75fcb62c97911ced16a4369c70d8956f1c5165387934",
    "pointcept/datasets/transform.py": "96102149811374dd7420c2d588d25aa5f4da9269605d627f1cb3f9bbbfb362f7",
    "pointcept/datasets/utils.py": "5b28af152dd072088162583902ba7594611c6e4ca8fe277728787e76379cae6e",
    "pointcept/engines/test.py": "7fd9f152a3e272a04bbc8052bcddeda13bd6655802148ae8028538e7c8a71084",
    "pointcept/models/default.py": "1e3b44e4ffc9404e02cccd5999584ebac2997bd7e8a3574a48488d64fb90128b",
    "pointcept/models/point_transformer_v3/point_transformer_v3m1_base.py": "226b5876367e1f7a4ae789bd3ad8c1e2fde4406d88d3e07e685274fec74c8b0b",
    "pointcept/models/utils/structure.py": "ef926b65f7ccdf7c384e44cf75946d4cbd6061459581ae5e3c0606b78b223e90",
}
REGISTRATION_SHA = "b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945"
HOOKS = ("norm1", "attn", "qkv", "proj", "block", "model")
PRODUCER_SHAS = {
    "adapter.py": "00a3e4f6b0a6ed8e3fc5c50c7dc93ae5442fbed7e40141da2958a1babb2b4e02",
    "neighbors.py": "d489209b87fb3cb38127aaa701ec8d0e28843f76a806e4837d14b7b92acd2145",
    "run_probe.py": "8626cb1f6e4cb8ad989f3275e82386813fd356222d6d6409e32a600495d716e2",
    "test_run_probe.py": "e76f9a1ab8adfad652e9c816a80ee7298284517cd68eb69775e1f3f89288ea7c",
}
LIMITATIONS = [
    "Saved artifacts cannot independently prove the historical absence of GT access, "
    "the order of execution, or that a producer assertion describes a real forward.",
    "No saved QKV/model activations are available: attention, QKV call counts, tensor "
    "SHA claims and exact intermediate parity are consistency-checked, not recomputed.",
    "Original remote coordinates, inputs and GT are not reopened. Saved point IDs, "
    "coordinate hashes and identities are internally checked, not independently tied "
    "to a remote dataset.",
    "Any saved masked labels and GT-derived confusion/change counts are evaluation "
    "evidence from the producer, not an independent source of ground truth.",
    "Saved timing and model-state receipts are checked for arithmetic, fixed identity "
    "and consistency; physical runtime and live model state are not measured.",
    "Passing verifies this saved attempt only; it grants no locked-data access and "
    "makes no formal efficacy claim.",
]


class VerificationError(ValueError):
    pass


def require(condition, message):
    if not bool(condition):
        raise VerificationError(message)


def valid_sha(value):
    return (isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def sha(path, check=lambda: None):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            check()
            digest.update(block)
    return digest.hexdigest()


def strict_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "duplicate JSON key: " + str(key))
            result[key] = value
        return result

    def constant(value):
        raise VerificationError("nonfinite JSON number: " + value)

    path = Path(path)
    require(path.stat().st_size <= 64 * 1024 * 1024, "oversized JSON: " + str(path))
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs,
                      parse_constant=constant)


def safe_child(root, relative):
    require(isinstance(relative, str) and relative != "", "empty artifact path")
    posix = PurePosixPath(relative)
    windows = PureWindowsPath(relative)
    require("\\" not in relative and ":" not in relative and "\x00" not in relative
            and not posix.is_absolute() and not windows.drive
            and all(part not in ("", ".", "..") for part in relative.split("/"))
            and posix.as_posix() == relative, "unsafe artifact path: " + relative)
    root = Path(root)
    path = root
    require(not root.is_symlink(), "symlink output directory")
    for part in posix.parts:
        path = path / part
        require(not path.is_symlink(), "symlink artifact: " + relative)
    require(path.resolve().is_relative_to(root.resolve()) if hasattr(Path, "is_relative_to")
            else os.path.commonpath((str(root.resolve()), str(path.resolve()))) == str(root.resolve()),
            "artifact escapes output directory")
    require(path.is_file(), "missing artifact: " + relative)
    return path


def load_npz(path, keys=None):
    # Inspect ZIP names but never extract or unpickle anything.
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "duplicate NPZ member")
        require(all(name.endswith(".npy") and "/" not in name and "\\" not in name
                    for name in names), "unsafe NPZ member")
        if keys is not None:
            require(set(names) == {key + ".npy" for key in keys}, "NPZ member inventory mismatch")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def integer(value, name, minimum=0):
    require(type(value) is int and value >= minimum, "invalid integer: " + name)
    return value


def number(value, name, minimum=None):
    require(type(value) in (int, float) and math.isfinite(value), "invalid number: " + name)
    if minimum is not None:
        require(value >= minimum, "negative/out-of-range number: " + name)
    return float(value)


def boolean(value, name):
    require(type(value) is bool, "non-boolean: " + name)
    return value


def same(actual, expected, name, atol=1e-9):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected), name + " keys mismatch")
        for key in expected:
            same(actual[key], expected[key], name + "." + key, atol)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), name + " length mismatch")
        for index, value in enumerate(expected):
            same(actual[index], value, name + "[" + str(index) + "]", atol)
    elif type(expected) is bool:
        require(type(actual) is bool and actual == expected, name + " boolean mismatch")
    elif type(expected) is int:
        require(type(actual) is int and actual == expected, name + " integer mismatch")
    elif type(expected) is float:
        value = number(actual, name)
        require(abs(value - expected) <= atol, name + " numeric mismatch")
    else:
        require(type(actual) is type(expected) and actual == expected, name + " mismatch")


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def prediction_arrays(path):
    data = load_npz(path, PREDICTION_KEYS)
    branch, prob, pred = data["branch"], data["prob"], data["pred"]
    require(branch.dtype.kind == "U" and branch.shape == (4,)
            and branch.tolist() == list(BRANCHES), "prediction branch names/order mismatch")
    require(prob.dtype == np.dtype("float32") and prob.ndim == 3
            and prob.shape[0] == 4 and prob.shape[2] == 57 and prob.shape[1] > 0,
            "prob must be float32[4,N,57]")
    n = prob.shape[1]
    require(pred.dtype == np.dtype("int64") and pred.shape == (4, n), "pred must be int64[4,N]")
    require(data["counts"].dtype == np.dtype("int32") and data["counts"].shape == (n,)
            and np.all(data["counts"] >= 1), "counts must cover every original point")
    require(data["coord"].dtype == np.dtype("float32") and data["coord"].shape == (n, 3)
            and np.isfinite(data["coord"]).all(), "invalid original-point coordinates")
    require(data["point_id"].dtype == np.dtype("int64") and data["point_id"].shape == (n,)
            and np.array_equal(data["point_id"], np.arange(n, dtype=np.int64)),
            "point_id must exactly preserve original identity order")
    require(data["replay_pred"].dtype == np.dtype("int64") and data["replay_pred"].shape == (n,)
            and np.array_equal(data["replay_pred"], pred[0]), "replayed prediction differs from source")
    max_simplex_error = 0.0
    for start in range(0, n, 8192):
        rows = prob[:, start:start + 8192]
        require(np.isfinite(rows).all() and np.all(rows >= 0) and np.all(rows <= 1),
                "invalid/nonfinite probabilities")
        error = float(np.abs(rows.sum(axis=2, dtype=np.float64) - 1.0).max())
        max_simplex_error = max(max_simplex_error, error)
        require(error <= 2e-5, "probability rows do not sum to one within float32 tolerance")
        require(np.array_equal(rows.argmax(axis=2), pred[:, start:start + 8192]),
                "saved prediction differs from probability argmax")
    return data, dict(points=n, coordinate_bytes_sha256=array_sha(data["coord"]),
                      point_id_bytes_sha256=array_sha(data["point_id"]),
                      max_probability_row_sum_error=max_simplex_error,
                      source_replay_prediction_equal=True)


def base_metrics(cm):
    cm = np.asarray(cm)
    require(cm.shape == (57, 57) and cm.dtype.kind in "iu" and np.all(cm >= 0),
            "invalid confusion matrix")
    hit = np.diag(cm)[:12]
    target, predicted = cm.sum(axis=1), cm.sum(axis=0)
    union = target[:12] + predicted[:12] - hit
    iou = np.divide(100.0 * hit, union, out=np.zeros(12), where=union > 0)
    return dict(macro_iou=float(iou.mean()), class_iou=iou.tolist(),
                target_counts=target[:12].tolist(), prediction_counts=predicted.tolist(),
                classes_present=bool(np.all(target[:12] > 0)))


def label_counts(labels, pred):
    labels, pred = np.asarray(labels), np.asarray(pred)
    require(labels.ndim == 1 and labels.dtype.kind in "iu" and pred.shape == (4, len(labels)),
            "saved label/prediction axes mismatch")
    require(np.all((labels >= -1) & (labels < 12)), "saved labels outside authorized base/ignore")
    require(pred.dtype.kind in "iu" and np.all((pred >= 0) & (pred < 57)), "invalid class predictions")
    mask = labels >= 0
    y, p = labels[mask].astype(np.int64), pred[:, mask]
    cm = np.zeros((4, 57, 57), dtype=np.int64)
    # reference x candidate x (corrected, damaged, wrong-to-wrong) x GT base class
    changes = np.zeros((4, 4, 3, 12), dtype=np.int64)
    for candidate in range(4):
        cm[candidate] = np.bincount(y * 57 + p[candidate], minlength=57 * 57).reshape(57, 57)
        for reference in range(4):
            flags = ((p[reference] != y) & (p[candidate] == y),
                     (p[reference] == y) & (p[candidate] != y),
                     (p[reference] != y) & (p[candidate] != y) & (p[candidate] != p[reference]))
            for kind, flag in enumerate(flags):
                changes[reference, candidate, kind] = np.bincount(y[flag], minlength=12)
    return cm, changes


def performance_gates(cm, pair_changes, actual_cross, prediction_differs, cost_passed):
    cm, pair_changes = np.asarray(cm), np.asarray(pair_changes)
    require(cm.shape == (7, 4, 57, 57) and cm.dtype.kind in "iu" and np.all(cm >= 0),
            "dev confusion axes mismatch")
    require(pair_changes.shape == (7, 4, 4, 3, 12) and pair_changes.dtype.kind in "iu"
            and np.all(pair_changes >= 0), "dev pair-change axes mismatch")
    met = [base_metrics(row) for row in cm.sum(axis=0)]
    best = min((0, 2, 3), key=lambda index: (-met[index]["macro_iou"], index))
    source_net = pair_changes[:, 0, 1, 0].sum(axis=1) - pair_changes[:, 0, 1, 1].sum(axis=1)
    best_net = pair_changes[:, best, 1, 0].sum(axis=1) - pair_changes[:, best, 1, 1].sum(axis=1)
    gates = dict(base_classes_present=met[0]["classes_present"],
                 macro_gain_at_least_010pp=met[1]["macro_iou"] - met[best]["macro_iou"] >= 0.10,
                 not_below_historical_strong_simple=met[1]["macro_iou"] >= HISTORICAL_SIMPLE,
                 net_positive_vs_source=int(source_net.sum()) > 0,
                 net_positive_vs_same_strongest_control=int(best_net.sum()) > 0,
                 at_least_five_positive_scenes=int(np.count_nonzero(best_net > 0)) >= 5,
                 actual_cross_window_key=bool(actual_cross > 0),
                 main_differs_from_window=bool(prediction_differs),
                 every_scene_conservative_cost_at_most_2=bool(cost_passed),
                 all_fragment_engineering=True)
    return gates, best, met


def canonical_sha(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def typed_array_sha(value):
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256(canonical_sha([value.dtype.str, list(value.shape)]).encode("ascii"))
    digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def sha_map(value, name):
    require(isinstance(value, dict) and bool(value), "missing SHA map: " + name)
    require(all(isinstance(key, str) and valid_sha(digest) for key, digest in value.items()),
            "invalid SHA map: " + name)


def state_receipt(value, name):
    require(isinstance(value, dict) and set(value) == {"rng", "backend"}, "invalid state receipt: " + name)
    rng, backend = value["rng"], value["backend"]
    require(set(rng) == {"python", "numpy", "torch_cpu", "torch_cuda"}, "invalid RNG receipt")
    for key, digest in rng.items():
        require(isinstance(digest, str) and len(digest) == (128 if key == "numpy" else 64)
                and all(char in "0123456789abcdef" for char in digest), "invalid RNG hash")
    for key in ("cudnn_benchmark", "cudnn_deterministic", "cudnn_allow_tf32",
                "matmul_allow_tf32", "deterministic_algorithms"):
        boolean(backend[key], name + "." + key)
    same(backend["cpu_threads"], 4, name + ".cpu_threads")
    require(backend["default_dtype"] == "torch.float32" and isinstance(backend["matmul_precision"], str),
            "unexpected backend dtype/precision")


def adapter_timing(cost, name):
    for key in ("attention_s", "tail_s", "head_s", "transfer_s", "total_s", "external_wall_s"):
        number(cost[key], name + "." + key, 0)
    require(cost["total_s"] + 1e-6 >= cost["attention_s"] + cost["tail_s"] + cost["head_s"],
            name + " drops attention/tail/head cost")
    require(cost["external_wall_s"] + 1e-5 >= cost["total_s"]
            and cost["attention_s"] + 1e-6 >= cost["transfer_s"], name + " invalid wall/transfer accounting")


def fragment_evidence(parity, saved, scene, deadline=lambda: None):
    require(parity["scene"] == scene, "fragment scene mismatch")
    rows, checks = parity["fragments"], parity["checks"]
    require(isinstance(rows, list) and len(rows) > 0, "no saved fragments")
    same(checks["scene"], scene, "checks.scene")
    same(checks["split"], "train", "checks.split")
    expected_seed = int(canonical_sha([20261106, "train", scene])[:8], 16)
    same(checks["scene_seed"], expected_seed, "checks.scene_seed")
    for key, value in {"all_fragment_exact": True, "original_argmax_exact": True,
                       "labels_read": False, "extra_full_model_forwards": 0,
                       "same_prefix_QKV": True}.items():
        same(checks[key], value, "checks." + key)
    same(checks["full_fragments"], len(rows), "full_fragments")
    n = len(saved["point_id"])
    same(checks["raw_points"], n, "raw_points")
    same(checks["min_visits"], int(saved["counts"].min()), "min_visits")
    same(checks["max_visits"], int(saved["counts"].max()), "max_visits")
    require(checks["original_mapping"] in ("identity", "inverse"), "invalid original mapping")
    state_receipt(checks["RNG_backend_before"], "scene_state")
    same(checks["RNG_backend_after"], checks["RNG_backend_before"], "scene RNG/backend restoration")
    actual_cross, tokens_total = 0, 0
    for index, row in enumerate(rows):
        deadline()
        same(row["fragment_index"], index, "fragment index/order")
        tokens = integer(row["tokens"], "fragment tokens", 1)
        require(tokens <= n, "fragment has more tokens than raw points")
        tokens_total += tokens
        for key in ("exact_attention", "exact_feat", "exact_logits", "exact_softmax"):
            same(row[key], True, "fragment." + key)
        for key in ("parity_atol", "parity_rtol"):
            require(type(row[key]) in (int, float) and row[key] == 0, "nonzero parity tolerance")
        same(row["qkv_calls"], 1, "fragment.qkv_calls")
        same(row["calls"], {key: 1 for key in HOOKS}, "fragment.hook_calls")
        hash_names = ("source_index", "source_qkv", "source_attention", "replay_attention", "source_feat",
                      "replay_feat", "source_logits", "replay_logits", "actual_order", "source_inverse")
        for key in hash_names:
            require(valid_sha(row[key + "_sha256"]), "invalid fragment tensor SHA: " + key)
        for key in ("attention", "feat", "logits"):
            same(row["source_" + key + "_sha256"], row["replay_" + key + "_sha256"], "replay SHA." + key)
        k = integer(row["k"], "common K", 1)
        require(k <= min(64, tokens), "common K outside range")
        windows = integer(row["source_windows"], "source_windows", 1)
        cu = row["cu_seqlens"]
        require(isinstance(cu, list) and len(cu) == windows + 1
                and all(type(value) is int for value in cu) and cu[0] == 0
                and all(cu[j] == 1024 * j for j in range(windows))
                and 0 < cu[-1] - cu[-2] <= 1024 and tokens <= cu[-1] <= tokens + 1023,
                "invalid saved packed window boundaries")
        full = number(row["source_full_s"], "source_full_s", 0)
        prefix = number(row["source_prefix_s"], "source_prefix_s", 0)
        require(0 < prefix <= full, "prefix lower-reference timing exceeds full source")
        number(row["shared_neighborhood_setup_s"], "shared_neighborhood_setup_s", 0)
        number(row["replay_debug_s"], "replay_debug_s", 0)
        adapter_timing(row["replay_cost"], "replay_cost")
        same(row["replay_cost"]["external_wall_s"], row["replay_debug_s"], "replay external wall")
        capture = row["capture_cost"]
        integer(capture["clone_calls"], "capture.clone_calls", 1)
        integer(capture["cloned_bytes"], "capture.cloned_bytes", 1)
        number(capture["hook_host_s"], "capture.hook_host_s", 0)
        number(capture["validation_s"], "capture.validation_s", 0)
        require(set(row["neighbors"]) == set(BRANCHES[1:]), "missing/extra geometry branch")
        sizes_reference = None
        for branch in BRANCHES[1:]:
            evidence = row["neighbors"][branch]
            same(evidence["k"], k, branch + ".k")
            same(evidence["queries"], tokens, branch + ".queries")
            for key in ("self_first", "unique_neighbors", "distance_tie_order"):
                same(evidence[key], True, branch + "." + key)
            require(valid_sha(evidence["neighbors_sha256"]), "invalid neighbor SHA")
            cross = integer(evidence["actual_cross_window_keys"], "actual cross keys")
            cross_queries = integer(evidence["queries_with_cross_window_keys"], "actual cross queries")
            require(cross <= tokens * (k - 1) and cross_queries <= min(tokens, cross)
                    and cross <= cross_queries * (k - 1), "cross-window counts inconsistent")
            if branch == "window_geometry":
                require(cross == cross_queries == 0, "window branch crosses actual key membership")
            if branch == "global_geometry":
                actual_cross += cross
            diag = evidence["diagnostics"]
            scope = "window" if branch == "window_geometry" else "global"
            constants = dict(schema_version=1, scope=scope, batch_size=1, points=tokens,
                             requested_k=64, effective_k=k, degree_includes_self=True, self_column=0,
                             coordinate_dtype="float64", coordinates_copied=True,
                             coordinates_shuffled=branch == "shuffled_geometry", workers=4, eps=0, p=2,
                             leafsize=16, balanced_tree=True, compact_nodes=True, query_chunk=512,
                             max_chunk_candidates=2097152, window_count=windows,
                             query_points=tokens, fraction_denominator_includes_self=True)
            for key, value in constants.items():
                same(diag[key], value, branch + ".diagnostics." + key)
            sizes = diag["actual_window_sizes"]
            require(isinstance(sizes, list) and len(sizes) == windows
                    and all(type(size) is int and 1 <= size <= min(tokens, cu[j + 1] - cu[j])
                            for j, size in enumerate(sizes)) and min(64, min(sizes)) == k,
                    "K does not match global minimum actual-window size")
            if sizes_reference is None:
                sizes_reference = sizes
            same(sizes, sizes_reference, "three branches actual windows")
            same(diag["not_in_actual_window_count"], cross, "cross membership diagnostics")
            same(diag["not_in_actual_window_fraction"], cross / (tokens * k), "cross fraction")
            same(diag["not_in_actual_window_fraction_without_self"],
                 cross / (tokens * (k - 1)) if k > 1 else 0.0, "cross fraction without self")
            require(diag["not_in_actual_window_definition"] ==
                    "neighbor not in unique(window_ids[query_window[query]])", "wrong cross membership definition")
            for key in ("max_candidates_per_chunk", "max_ball_candidates_per_chunk"):
                require(integer(diag[key], key) <= 2097152, "neighbor candidate budget exceeded")
            if branch == "shuffled_geometry":
                text = "20261107|N8|geometry_shuffle|%s|%d" % (scene, index)
                seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
                same(evidence["shuffle_seed"], seed, "shuffle_seed")
                shuffle = diag["shuffle"]
                same(shuffle["seed"], seed, "diagnostic shuffle seed")
                same(shuffle["algorithm"], "Sattolo", "shuffle.algorithm")
                same(shuffle["bit_generator"], "PCG64", "shuffle.bit_generator")
                require(valid_sha(shuffle["mapping_sha256"]), "invalid shuffle mapping SHA")
            else:
                require(evidence["shuffle_seed"] is None and diag["shuffle"] is None,
                        "unshuffled branch has a shuffle")
            adapter_timing(evidence["cost"], branch + ".cost")
            number(evidence["cost"]["build_s"], "build_s", 0)
            number(evidence["cost"]["output_s"], "output_s", 0)
    if checks["original_mapping"] == "identity":
        same(int(saved["counts"].sum(dtype=np.int64)), tokens_total, "fragment token/visit total")
    same(checks["actual_cross_window_keys"], actual_cross, "scene actual cross total")
    changed = int(np.count_nonzero(saved["pred"][1] != saved["pred"][2]))
    same(checks["main_vs_window_changed_points"], changed, "scene main/window prediction changes")
    return checks, rows


def scene_cost_evidence(cost, rows, scene):
    same(cost["scene"], scene, "cost.scene")
    same(cost["fragments"], len(rows), "cost.fragments")
    for key in ("preprocess_s", "input_transfer_s", "source_full_s", "source_prefix_s", "source_output_s",
                "shared_neighborhood_setup_s", "replay_debug_s", "replay_output_s", "diagnostic_all_branch_scene_wall_s"):
        number(cost[key], "cost." + key, 0)
    for key in ("source_full_s", "source_prefix_s", "shared_neighborhood_setup_s", "replay_debug_s"):
        same(cost[key], sum(row[key] for row in rows), "scene fragment cost sum." + key, 1e-7)
    require(0 < cost["source_prefix_s"] <= cost["source_full_s"], "invalid source prefix denominator")
    require(set(cost["aggregation_s"]) == set(BRANCHES + ("source_replay",)), "aggregation cost inventory")
    for key, value in cost["aggregation_s"].items():
        number(value, "aggregation_s." + key, 0)
    require(set(cost["branches"]) == set(BRANCHES[1:]), "branch cost inventory")
    for branch in BRANCHES[1:]:
        for key, value in cost["branches"][branch].items():
            number(value, "cost." + branch + "." + key, 0)
            same(value, sum(row["neighbors"][branch]["cost"][key] for row in rows),
                 "scene branch cost sum." + branch + "." + key, 1e-7)
    source = sum(cost[key] for key in ("preprocess_s", "input_transfer_s", "source_full_s", "source_output_s"))
    source += cost["aggregation_s"]["source"]
    reference = source - cost["source_full_s"] + cost["source_prefix_s"]
    main_extra = (cost["shared_neighborhood_setup_s"] + cost["branches"]["global_geometry"]["build_s"]
                  + cost["branches"]["global_geometry"]["external_wall_s"]
                  + cost["branches"]["global_geometry"]["output_s"] + cost["aggregation_s"]["global_geometry"])
    upper = source + main_extra
    require(0 < reference <= source + 1e-6, "invalid lower reference")
    for key, value in dict(source_deployment_s=source, source_full_with_capture_recipe_s=source,
                           reference_lower_s=reference, main_conservative_upper_bound_s=upper,
                           diagnostic_source_with_capture_ratio=upper / source,
                           conservative_lower_reference_ratio=upper / reference,
                           main_cost_ratio=upper / reference, source_prefix_subtraction_s=0.0).items():
        same(cost[key], value, "derived cost." + key, 1e-7)
    same(cost["baseline_full_without_capture_measured"], False, "baseline measurement claim")
    return upper / reference


class Auditor:
    def __init__(self, out_dir, summary_sha256, seal_sha256, budget_seconds=60):
        self.out_dir = str(out_dir)  # preserve the dispatcher's exact path binding
        self.root = Path(out_dir)
        self.expected_summary = summary_sha256
        self.expected_seal = seal_sha256
        self.started = time.monotonic()
        self.budget_seconds = budget_seconds
        self.checks = []
        self.hashes = {}
        self.snapshots = {}
        self.details = {}

    def deadline(self):
        require(time.monotonic() - self.started <= self.budget_seconds, "CPU audit wall budget exceeded")

    def record(self, name):
        self.deadline()
        self.checks.append(dict(name=name, passed=True))

    def bind(self, relative, expected=None, size=None):
        self.deadline()
        path = safe_child(self.root, relative)
        before = path.stat()
        digest = sha(path, self.deadline)
        after = path.stat()
        fingerprint = lambda stat: (stat.st_size, stat.st_mtime_ns, stat.st_ino, stat.st_dev)
        require(fingerprint(before) == fingerprint(after), "artifact changed while hashing: " + relative)
        if expected is not None:
            require(valid_sha(expected) and digest == expected, "artifact SHA mismatch: " + relative)
        if size is not None:
            require(type(size) is int and size >= 0 and after.st_size == size,
                    "artifact size mismatch: " + relative)
        if relative in self.hashes:
            require(self.hashes[relative]["sha256"] == digest, "artifact changed during audit: " + relative)
        self.hashes[relative] = dict(sha256=digest, bytes=after.st_size)
        self.snapshots[relative] = fingerprint(after)
        return path

    def fresh(self):
        for relative, receipt in list(self.hashes.items()):
            self.bind(relative, receipt["sha256"], receipt["bytes"])
        self.record("all_read_artifacts_rehashed_at_end")

    def run(self):
        require(valid_sha(self.expected_summary) and valid_sha(self.expected_seal), "explicit SHA256 bindings required")
        summary = strict_json(self.bind("summary.json", self.expected_summary))
        seal = strict_json(self.bind("prediction_seal.json", self.expected_seal))
        stage = summary["stage"]
        require(stage in ("smoke", "dev"), "unknown stage")
        scenes = SCENES[:1] if stage == "smoke" else SCENES
        expected = set(ROOT_FILES) | {"scenes/%s/%s" % (scene, name)
                                      for scene in scenes for name in SCENE_FILES}
        constants = dict(schema_version=1, status="sealed", stage=stage, scenes=list(scenes),
                         branches=list(BRANCHES), predictions_before_GT=True, labels_read=False,
                         all_fragment_exact=True, point_identity_complete=True, model_state_sha256=MODEL_SHA)
        for key, value in constants.items():
            same(seal[key], value, "seal." + key)
        require(isinstance(seal["files"], dict) and set(seal["files"]) == expected,
                "seal must contain exactly four root plus four files per scene")
        for relative, digest in seal["files"].items():
            self.bind(relative, digest)
        actual_scene_files = set()
        for path in (self.root / "scenes").rglob("*"):
            require(not path.is_symlink(), "symlink in scene inventory")
            if path.is_file():
                actual_scene_files.add(path.relative_to(self.root).as_posix())
        require(actual_scene_files == {value for value in expected if value.startswith("scenes/")},
                "extra/unsealed scene file")
        require(not any(self.root.rglob("*.tmp")) and not (self.root / "traceback.txt").exists(),
                "unfinished/failed attempt artifacts")
        self.record("exact_seal_inventory_paths_sizes_and_SHA256")
        identity = strict_json(self.root / "input_identity.json")
        model = strict_json(self.root / "model_state.json")
        runtime = strict_json(self.root / "runtime.json")
        costs = strict_json(self.root / "costs.json")
        self.verify_identity(identity, model, runtime, seal, stage, scenes)
        records, scene_costs, predictions, ratios = {}, {}, {}, {}
        self.details["scenes"] = {}
        for scene in scenes:
            self.deadline()
            prefix = "scenes/" + scene + "/"
            saved, details = prediction_arrays(self.root / (prefix + "predictions.npz"))
            parity = strict_json(self.root / (prefix + "fragment_parity.json"))
            cost = strict_json(self.root / (prefix + "costs.json"))
            commit = strict_json(self.root / (prefix + "commit.json"))
            checks, rows = fragment_evidence(parity, saved, scene, self.deadline)
            for key, value in dict(status="committed", scene=scene, split="train", labels_read=False,
                                   branches=list(BRANCHES), model_state_sha256=MODEL_SHA,
                                   predictions_sha256=seal["files"][prefix + "predictions.npz"],
                                   fragment_parity_sha256=seal["files"][prefix + "fragment_parity.json"],
                                   costs_sha256=seal["files"][prefix + "costs.json"], checks=checks,
                                   geometry_sha256=identity["geometry_sha256"][scene]).items():
                same(commit[key], value, "commit." + key)
            same(checks["RNG_backend_before"], model["RNG_backend_before"], "scene/global model state")
            ratios[scene] = scene_cost_evidence(cost, rows, scene)
            records[scene], scene_costs[scene] = checks, cost
            predictions[scene] = dict(pred=saved["pred"], point_id=saved["point_id"])
            details.update(fragments=len(rows), actual_cross_window_keys=checks["actual_cross_window_keys"],
                           main_vs_window_changed_points=checks["main_vs_window_changed_points"],
                           conservative_lower_reference_ratio=ratios[scene])
            self.details["scenes"][scene] = details
            self.record(scene + ": arrays_identity_replay_fragments_commit_costs")
            del saved, rows, parity
        self.verify_pooled_costs(costs, scene_costs, runtime)
        engineering = dict(all_fragment_exact=True, original_point_argmax_exact=True,
                           full_fragment_coverage=True,
                           real_cross_window_key=any(records[s]["actual_cross_window_keys"] > 0 for s in scenes),
                           same_prefix_QKV=True, source_state_unchanged=True, all_inputs_unchanged=True,
                           all_predictions_sealed=True)
        require(all(engineering.values()), "saved engineering mechanism did not trigger")
        same(summary["engineering_gates"], engineering, "engineering_gates")
        same(summary["engineering_passed"], True, "engineering_passed")
        for key, value in dict(prediction_seal_sha256=self.expected_seal, scenes=list(scenes),
                               branches=list(BRANCHES), scene_checks=records, scene_costs=scene_costs,
                               costs=costs, model_sha256_before=MODEL_SHA, model_sha256_after=MODEL_SHA,
                               extra_full_model_forwards=0, source_forward_per_fragment=1,
                               prediction_artifacts=len(expected), independent_audit_passed=False,
                               formal_eligible=False, unlock_locked_validation=False,
                               method_success=False).items():
            same(summary[key], value, "summary." + key)
        for key in ("exact_replay_atol", "exact_replay_rtol"):
            require(type(summary[key]) in (int, float) and summary[key] == 0, "summary parity tolerance changed")
        if stage == "smoke":
            for key, value in dict(decision="smoke_passed", smoke_passed=True,
                                   performance_gates={}, performance_gates_passed=False, labels_read=False).items():
                same(summary[key], value, "smoke." + key)
            require(not (self.root / "evaluation.npz").exists()
                    and not (self.root / "base_evaluation.json").exists(), "smoke contains evaluation evidence")
        else:
            self.verify_dev(summary, predictions, records, ratios)
        self.verify_terminal(summary, stage)
        self.details.update(stage=stage, decision=summary["decision"],
                            saved_model_and_tensor_receipts_are_not_live_recomputation=True)
        self.record("all_summary_engineering_and_stage_gates")
        self.fresh()
        self.deadline()
        return self.receipt(True)

    def verify_identity(self, identity, model, runtime, seal, stage, scenes):
        constants = dict(stage=stage, scenes=list(scenes), branches=list(BRANCHES), split="train", seed=20261106,
                         scene_seed_rule="stable_seed(20261106,train,scene)", source_model_sha256=MODEL_SHA,
                         only_last_attention_changed=True, same_prefix_and_QKV=True,
                         source_forward_per_fragment=1, source_replay_atol=0, source_replay_rtol=0,
                         labels_read=False, query_GT_read=False, support_labels_used=False,
                         frozen_parameters_and_buffers=True)
        for key, value in constants.items():
            same(identity[key], value, "identity." + key)
        inputs = identity["input_sha256"]
        sha_map(inputs, "input_identity.input_sha256")
        for suffix, digest in FIXED_INPUTS.items():
            hits = [value for path, value in inputs.items() if path.replace("\\", "/").endswith("/" + suffix)]
            require(hits == [digest], "missing/incorrect fixed input: " + suffix)
        require(REGISTRATION_SHA in inputs.values(), "registration identity missing")
        same(seal["input_sha256"], inputs, "seal input identities")
        for key in ("before", "after"):
            same(model[key], MODEL_SHA, "model_state." + key)
        same(model["parameters_and_buffers_unchanged"], True, "model unchanged")
        same(model["all_inputs_unchanged"], True, "all inputs unchanged")
        same(model["source_sha256_before"], inputs, "model inputs before")
        same(model["source_sha256_after"], inputs, "model inputs after")
        state_receipt(model["RNG_backend_before"], "model state")
        same(model["RNG_backend_after"], model["RNG_backend_before"], "global RNG/backend state")
        require(set(identity["geometry_sha256"]) == set(scenes), "geometry scene identity mismatch")
        for scene, geometries in identity["geometry_sha256"].items():
            require(set(geometries) == {"coord", "color", "normal"}, "geometry field identity mismatch")
            for key, digest in geometries.items():
                require(valid_sha(digest), "invalid geometry SHA")
                hits = [value for path, value in inputs.items()
                        if path.replace("\\", "/").endswith("/train/%s/%s.npy" % (scene, key))]
                require(hits == [digest], "geometry/input binding mismatch")
        for key, filename in (("adapter_sha256", "adapter.py"), ("neighbors_sha256", "neighbors.py")):
            same(identity[key], PRODUCER_SHAS[filename], "frozen helper SHA")
            hits = [value for path, value in inputs.items() if path.replace("\\", "/").endswith("/" + filename)]
            require(hits == [identity[key]], "helper/input SHA mismatch")
        code = identity["source_code_sha256"]
        require(set(code) == {"run_probe.py", "test_run_probe.py"}, "producer source-code inventory mismatch")
        sha_map(code, "source_code_sha256")
        for name, digest in code.items():
            same(digest, PRODUCER_SHAS[name], "frozen producer SHA")
            hits = [value for path, value in inputs.items() if path.replace("\\", "/").endswith("/" + name)]
            require(hits == [digest], "producer code/input SHA mismatch")
        for key, value in dict(physical_gpu=7, device="cuda:0", cpu_threads=4,
                               native_model_loaded=False, scipy="1.10.1").items():
            same(runtime[key], value, "runtime." + key)
        for key in ("python", "executable", "torch", "numpy", "cuda"):
            require(isinstance(runtime[key], str) and runtime[key], "missing runtime version: " + key)
        require(isinstance(runtime["pointcept_modules"], dict) and runtime["pointcept_modules"],
                "missing loaded module receipts")
        number(runtime["initialization_s"], "initialization_s", 0)
        self.record("fixed_input_model_state_and_runtime_receipt_consistency")

    def verify_pooled_costs(self, costs, scene_costs, runtime):
        same(costs["scene_costs"], scene_costs, "pooled.scene_costs")
        source = sum(row["source_full_with_capture_recipe_s"] for row in scene_costs.values())
        reference = sum(row["reference_lower_s"] for row in scene_costs.values())
        upper = sum(row["main_conservative_upper_bound_s"] for row in scene_costs.values())
        for key, value in dict(pooled_source_full_with_capture_recipe_s=source,
                               pooled_reference_lower_s=reference, pooled_main_conservative_upper_bound_s=upper,
                               pooled_diagnostic_source_with_capture_ratio=upper / source,
                               pooled_conservative_lower_reference_ratio=upper / reference).items():
            same(costs[key], value, key, 1e-7)
        same(costs["initialization_s"], runtime["initialization_s"], "initialization cost")
        same(costs["diagnostic_all_branches_are_deployment"], False, "deployment cost claim")
        same(costs["source_replay_is_debug_only"], True, "source_replay cost claim")
        for key in ("io_elapsed_before_cost_receipt_s", "research_elapsed_before_seal_s"):
            number(costs[key], key, 0)
        integer(costs["peak_allocated_bytes"], "peak_allocated_bytes")
        integer(costs["peak_reserved_bytes"], "peak_reserved_bytes")
        require(costs["peak_reserved_bytes"] >= costs["peak_allocated_bytes"], "invalid peak memory receipt")
        require(isinstance(costs["definition"], str) and "lower reference" in costs["definition"],
                "cost receipt must document lower-reference definition")
        self.record("per_scene_and_pooled_conservative_cost_arithmetic")

    def verify_dev(self, summary, predictions, records, ratios):
        evaluation = load_npz(self.bind("evaluation.npz"),
                              {"cm", "pair_changes", "scene", "branch", "label", "point_id", "point_scene", "pred"})
        base = strict_json(self.bind("base_evaluation.json"))
        for key, value in base.items():
            require(key in summary, "base evaluation key missing from summary")
            same(summary[key], value, "base evaluation/summary." + key)
        require(evaluation["scene"].dtype.kind == "U" and evaluation["scene"].shape == (7,)
                and evaluation["scene"].tolist() == list(SCENES), "evaluation scene order")
        require(evaluation["branch"].dtype.kind == "U" and evaluation["branch"].shape == (4,)
                and evaluation["branch"].tolist() == list(BRANCHES), "evaluation branch order")
        total = sum(len(predictions[scene]["point_id"]) for scene in SCENES)
        for key, dtype, shape in (("label", np.int32, (total,)), ("point_id", np.int64, (total,)),
                                   ("pred", np.int64, (4, total)), ("cm", np.int64, (7, 4, 57, 57)),
                                   ("pair_changes", np.int64, (7, 4, 4, 3, 12))):
            require(evaluation[key].dtype == np.dtype(dtype) and evaluation[key].shape == shape,
                    "evaluation dtype/shape mismatch: " + key)
        require(evaluation["point_scene"].dtype.kind == "U" and evaluation["point_scene"].shape == (total,),
                "invalid evaluation point_scene")
        cms, pairs, offset = [], [], 0
        for scene in SCENES:
            self.deadline()
            saved = predictions[scene]
            end = offset + len(saved["point_id"])
            require(np.array_equal(evaluation["point_id"][offset:end], saved["point_id"])
                    and np.all(evaluation["point_scene"][offset:end] == scene)
                    and np.array_equal(evaluation["pred"][:, offset:end], saved["pred"]),
                    "evaluation/prediction identity mismatch: " + scene)
            cm, pair = label_counts(evaluation["label"][offset:end], saved["pred"])
            cms.append(cm)
            pairs.append(pair)
            offset = end
        cms, pairs = np.asarray(cms), np.asarray(pairs)
        require(np.array_equal(evaluation["cm"], cms), "saved CM differs from masked-label recomputation")
        require(np.array_equal(evaluation["pair_changes"], pairs), "saved pair changes differ from masked-label recomputation")
        gates, best, met = performance_gates(cms, pairs,
            sum(records[scene]["actual_cross_window_keys"] for scene in SCENES),
            any(records[scene]["main_vs_window_changed_points"] > 0 for scene in SCENES),
            all(ratios[scene] <= 2.0 for scene in SCENES))
        same(summary["performance_gates"], gates, "recomputed performance gates")
        same(summary["performance_gates_passed"], all(gates.values()), "performance_gates_passed")
        same(summary["decision"], "continue_conditional" if all(gates.values()) else "stop", "dev decision")
        same(summary["best_control"], BRANCHES[best], "best_control")
        same(summary["best_control_index"], best, "best_control_index")
        same(summary["macro_gain_pp"], met[1]["macro_iou"] - met[best]["macro_iou"], "macro_gain_pp")
        same(summary["historical_strong_simple"], HISTORICAL_SIMPLE, "historical threshold")
        same(summary["historical_threshold_is_matched_control"], False, "historical control claim")
        same(summary["labels_read"], True, "dev labels_read")
        sha_map(summary["evaluation_label_sha256"], "evaluation_label_sha256")
        require(len(summary["evaluation_label_sha256"]) == 7, "evaluation label receipt inventory")
        require(len(summary["results"]) == 4, "result branch inventory")
        for index, branch in enumerate(BRANCHES):
            expected = dict(branch=branch, **met[index], cm=cms[:, index].sum(axis=0).tolist(),
                            per_scene={scene: base_metrics(cms[j, index]) for j, scene in enumerate(SCENES)})
            same(summary["results"][index], expected, "results." + branch)
        for reference, key in ((0, "main_vs_source"), (best, "main_vs_best_control")):
            current = pairs[:, reference, 1]
            corrected, damaged = current[:, 0].sum(axis=1), current[:, 1].sum(axis=1)
            comparison = dict(control=BRANCHES[reference], corrected=int(corrected.sum()), damaged=int(damaged.sum()),
                              net_corrected=int((corrected - damaged).sum()),
                              positive_net_scenes=int(np.count_nonzero(corrected > damaged)),
                              per_scene={scene: dict(corrected=int(corrected[j]), damaged=int(damaged[j]),
                                  net_corrected=int(corrected[j] - damaged[j])) for j, scene in enumerate(SCENES)})
            same(summary[key], comparison, key)
        self.details["saved_masked_labels_used"] = True
        self.details["recomputed_performance_gates"] = gates
        self.record("saved_masked_label_identity_CM_metrics_all_pair_changes_gates_and_decision")

    def verify_terminal(self, summary, stage):
        same(summary["status"], "completed", "summary.status")
        same(summary["completed"], True, "summary.completed")
        budget = 300 if stage == "smoke" else 1800
        same(summary["budget_seconds"], float(budget), "summary budget")
        elapsed = number(summary["elapsed_seconds"], "summary elapsed", 0)
        require(elapsed < budget, "summary completed beyond deadline")
        require(summary["costs"]["research_elapsed_before_seal_s"] <= elapsed,
                "cost evidence later than completed summary")
        for name in ("run.json", "progress.json"):
            state = strict_json(self.bind(name))
            for key, value in dict(status="completed", completed=True, stage=stage, phase="finished",
                                   index=1 if stage == "smoke" else 7, total=1 if stage == "smoke" else 7,
                                   physical_gpu=7, device="cuda:0", cpu_threads=4,
                                   decision=summary["decision"], engineering_passed=True,
                                   performance_gates_passed=summary["performance_gates_passed"],
                                   formal_eligible=False, unlock_locked_validation=False, method_success=False).items():
                same(state[key], value, name + "." + key)
            same(state["budget_seconds"], float(budget), name + ".budget")
            require(0 <= number(state["elapsed_seconds"], name + ".elapsed") < budget,
                    "terminal state completed beyond deadline")
            if "success_verified" in state:
                same(state["success_verified"], True, name + ".success_verified")
        self.record("completed_summary_run_progress_budget_consistency")

    def receipt(self, passed, error=None):
        result = dict(passed=bool(passed), out_dir=self.out_dir,
                      summary_sha256=self.expected_summary, seal_name="prediction_seal.json",
                      seal_sha256=self.expected_seal, verifier_sha256=sha(Path(__file__)),
                      checks=self.checks, hashes=self.hashes, details=self.details,
                      limitations=LIMITATIONS, elapsed_seconds=time.monotonic() - self.started,
                      gpu_used=False, producer_imported=False, attention_recomputed=False,
                      remote_GT_read=False, saved_masked_labels_used=self.details.get("saved_masked_labels_used", False))
        if error is not None:
            result["error"] = str(error)
        return result


def verify(out_dir, summary_sha256, seal_sha256, budget_seconds=60):
    audit = Auditor(out_dir, summary_sha256, seal_sha256, budget_seconds)
    try:
        return audit.run()
    except Exception as error:
        audit.checks.append(dict(name="verification_failed", passed=False, error_type=type(error).__name__))
        return audit.receipt(False, error)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--summary-sha256", required=True)
    parser.add_argument("--seal-sha256", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output_json)
    root = Path(args.out_dir).resolve()
    try:
        require(output.resolve() != root and root not in output.resolve().parents,
                "audit JSON must be outside the immutable attempt directory")
        require(not output.exists() and not output.is_symlink(), "audit JSON already exists")
        require(output.parent.is_dir(), "audit output parent must already exist")
    except VerificationError as error:
        print(str(error), file=sys.stderr)
        return 1
    result = verify(args.out_dir, args.summary_sha256, args.seal_sha256)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(passed=result["passed"], checks=len(result["checks"]),
                          output_json=str(output), error=result.get("error")), ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
