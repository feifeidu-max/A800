#!/usr/bin/env python3
"""Freeze seven N2 exploratory inputs only; no prediction, model import, or query GT.
--data-root is the ScanNet200 root containing train/<scene>/coord.npy.
Historical ISB cache/checkpoint identity remains unverified after this freeze.
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import pickletools
import re
import sys
import threading
import time
import zipfile
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_key] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
import numpy as np

DEV_SHA = "329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921"
SCENES = ("scene0392_00", "scene0181_01", "scene0276_00", "scene0445_01", "scene0336_01", "scene0656_01", "scene0617_00")
OUTPUT_KEYS = {"point_id", "coord", "prob", "masks", "confidence", "dc_feat"}
PROVENANCE = "legacy_cache_provenance_partial"
MAX_PROPOSAL_BYTES = 128 * 1024 * 1024  # Both compressed archive and total expanded members.
MAX_PICKLE_OPS = 2000000
MAX_ARRAY_BYTES = 128 * 1024 * 1024  # Aggregate allocations and decoded values.
MAX_VALUES = 2000000
DISCLOSURES = [
    "Historical cache-to-generation-run/checkpoint/input SHA binding is incomplete; known checkpoint candidates were absent.",
    "Current input hashes freeze these bytes only; they do not establish the historical checkpoint identity or full production provenance.",
    "ISBNet used source supervision; predicted semantic foreground filtering and category-specific NMS affect proposals.",
    "Confidence is an NMS-decayed model prediction, not calibrated objectness or GT IoU.",
    "DC32 and proposals share a producer; they are not two independent evidence sources.",
    "Original row alignment is conditional on inspected producer code plus exact source coord/point-ID checks; no ISB re-export was run.",
    "Missing historical provenance is not itself proof of GT leakage. No formal success, locked validation, or novel generalization is authorized.",
]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def scene_path(root, scene, kind):
    require(scene in SCENES, "scene outside fixed seven-development whitelist")
    relative = {"query": f"scenes/{scene}/query.npz", "commit": f"scenes/{scene}/commit.json",
                "coord": f"train/{scene}/coord.npy", "proposal": f"{scene}.pth", "dc": f"{scene}.pth"}
    require(kind in relative, "input kind outside whitelist")
    root = Path(root).resolve()
    path = root / relative[kind]
    resolved = path.resolve()
    require(resolved == root or root in resolved.parents, "input symlink escapes declared root")
    require(not {"groundtruth", "train_infer", "evaluator", "locked", "locked_validation"}.intersection(resolved.parts), "forbidden input location")
    return path


def tensor_array(value):
    """Tensor conversion is CPU-only; no device move or model computation."""
    import torch
    require(type(value) is torch.Tensor and value.device.type == "cpu" and value.layout == torch.strided,
            "expected a plain dense CPU tensor")
    require(not value.requires_grad, "serialized tensor unexpectedly requires gradients")
    return value.numpy()


def safe_load(path):
    import torch
    torch.set_num_threads(4)
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(f"safe weights_only CPU deserialization failed: {path}; no unsafe fallback: {error}") from error


class _NumericDType:
    """Validate NumPy dtype REDUCE/BUILD without exposing a dtype constructor."""
    def __init__(self, code, align=False, copy=False):
        require(type(code) is str and re.fullmatch(r"[<>=|]?[iufc](?:1|2|4|8|16)", code), "proposal nonnumeric/object dtype")
        require(type(align) is bool and type(copy) is bool, "invalid dtype arguments")
        self.value = np.dtype(code)
        require(self.value.kind in "iufc" and not self.value.hasobject and self.value.itemsize <= 16, "proposal nonnumeric dtype")

    def __setstate__(self, state):
        require(type(state) is tuple and len(state) == 8 and state[0] == 3 and state[1] in ("<", ">", "=", "|")
                and state[2:5] == (None, None, None) and state[5:] == (-1, -1, 0), "unsupported dtype state")
        self.value = self.value.newbyteorder(state[1])


def _ndarray_token(*args):
    raise ValueError("direct ndarray construction forbidden")


class _NumericArray:
    def __init__(self, charge):
        self.charge = charge
        self.value = None

    def __setstate__(self, state):
        require(self.value is None and type(state) is tuple and len(state) == 5, "invalid ndarray state")
        version, shape, dtype, fortran, raw = state
        require(version == 1 and type(shape) is tuple and len(shape) <= 2 and all(type(n) is int and 0 <= n <= MAX_ARRAY_BYTES for n in shape), "invalid ndarray shape")
        require(type(dtype) is _NumericDType and type(fortran) is bool and type(raw) is bytes, "invalid numeric ndarray payload")
        size = dtype.value.itemsize
        for n in shape:
            size *= n
        require(size == len(raw), "ndarray byte-size mismatch")
        self.charge(size)
        self.value = np.frombuffer(raw, dtype=dtype.value).reshape(shape, order="F" if fortran else "C")


class _ProposalUnpickler(pickle.Unpickler):
    """Exact symbol lookup; no importing paths named by the serialized input."""
    def __init__(self, stream):
        super().__init__(stream)
        self.allocated = 0

    def charge(self, size):
        self.allocated += size
        require(self.allocated <= MAX_ARRAY_BYTES, "proposal decoded allocation limit exceeded")

    def scalar(self, dtype, raw):
        require(type(dtype) is _NumericDType and type(raw) is bytes and len(raw) == dtype.value.itemsize, "invalid numeric scalar payload")
        self.charge(len(raw))
        return np.frombuffer(raw, dtype=dtype.value, count=1)[0]

    def reconstruct(self, subtype, shape, code):
        require(subtype is _ndarray_token and shape == (0,) and code == b"b", "unsupported ndarray reconstruction")
        return _NumericArray(self.charge)

    def latin1_bytes(self, text, encoding):
        require(type(text) is str and encoding == "latin1" and len(text) <= MAX_ARRAY_BYTES, "only bounded protocol2 latin1 bytes allowed")
        self.charge(len(text))
        return text.encode("latin1")

    def find_class(self, module, name):
        if module == "numpy" and name in ("dtype", "ndarray"):
            return _NumericDType if name == "dtype" else _ndarray_token
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name in ("scalar", "_reconstruct"):
            return self.scalar if name == "scalar" else self.reconstruct
        if (module, name) == ("_codecs", "encode"):
            return self.latin1_bytes
        raise ValueError("forbidden proposal global: " + module + "." + name)

    def persistent_load(self, pid):
        raise ValueError("proposal persistent IDs/tensor storage forbidden")


def _plain_proposal(value):
    active, count, total = set(), 0, 0
    def visit(v, depth=0):
        nonlocal count, total
        count += 1
        require(depth <= 12 and count <= MAX_VALUES, "proposal nesting/value limit exceeded")
        if type(v) in (dict, list):
            require(id(v) not in active, "recursive proposal container forbidden")
            active.add(id(v))
            if type(v) is dict:
                require(all(type(k) is str for k in v), "proposal dictionary keys must be strings")
                result = {k: visit(x, depth + 1) for k, x in v.items()}
            else:
                result = [visit(x, depth + 1) for x in v]
            active.remove(id(v))
            return result
        if type(v) is _NumericArray:
            require(v.value is not None, "uninitialized proposal array")
            v = v.value
        if type(v) is np.ndarray or isinstance(v, np.number):
            require(v.dtype.kind in "iufc" and not v.dtype.hasobject, "proposal nonnumeric/object dtype")
            total += v.nbytes
        else:
            require(type(v) in (str, int, float), "unsupported proposal value type")
            total += len(v) * 4 if type(v) is str else max(8, (v.bit_length() + 7) // 8) if type(v) is int else 8
        require(total <= MAX_ARRAY_BYTES, "proposal decoded size limit exceeded")
        return v
    return visit(value)


def load_proposals(path):
    """Read one bounded data.pkl in place; never extract ZIP or deserialize storage."""
    require(Path(path).stat().st_size <= MAX_PROPOSAL_BYTES, "proposal compressed size limit exceeded")
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        require(1 <= len(members) <= 16 and len({m.filename for m in members}) == len(members), "invalid proposal ZIP members")
        require(sum(m.file_size for m in members) <= MAX_PROPOSAL_BYTES and sum(m.compress_size for m in members) <= MAX_PROPOSAL_BYTES, "proposal expanded size limit exceeded")
        for m in members:
            require(not m.flag_bits & 1 and m.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED), "unsupported proposal ZIP encoding")
            require(m.filename and not m.filename.startswith("/") and all(p not in ("", ".", "..") for p in m.filename.split("/")), "invalid proposal ZIP path")
        data_members = [m for m in members if m.filename.split("/")[-1] == "data.pkl"]
        require(len(data_members) == 1, "proposal ZIP requires unique data.pkl")
        data_member = data_members[0]
        prefix = data_member.filename[:-len("data.pkl")]
        allowed = {prefix + n for n in ("data.pkl", "version", "byteorder", ".data/serialization_id", ".format_version", ".storage_alignment")}
        require(all(m.filename in allowed for m in members), "proposal tensor storage/unknown ZIP member forbidden")
        with archive.open(data_member) as stream:
            payload = stream.read(MAX_PROPOSAL_BYTES + 1)
        require(len(payload) == data_member.file_size and len(payload) <= MAX_PROPOSAL_BYTES, "proposal data.pkl size mismatch")
    stop = None
    for i, (op, arg, pos) in enumerate(pickletools.genops(payload)):
        require(i < MAX_PICKLE_OPS, "proposal pickle operation limit exceeded")
        require(op.name not in ("PERSID", "BINPERSID", "EXT1", "EXT2", "EXT4", "NEXT_BUFFER", "READONLY_BUFFER", "NEWOBJ", "NEWOBJ_EX", "INST", "OBJ"), "proposal storage/extension/object opcode forbidden")
        if op.name in ("PUT", "BINPUT", "LONG_BINPUT", "GET", "BINGET", "LONG_BINGET"):
            require(0 <= int(arg) < MAX_PICKLE_OPS, "proposal pickle memo limit exceeded")
        if op.name == "PROTO":
            require(arg <= 4, "proposal pickle protocol must be <=4")
        if op.name == "STOP":
            stop = pos
    require(stop == len(payload) - 1, "proposal trailing pickle data forbidden")
    value = _plain_proposal(_ProposalUnpickler(io.BytesIO(payload)).load())
    require(type(value) is dict and set(value) == {"ins", "conf"}, "proposal field whitelist mismatch")
    return value


def decode_rle(rle, n):
    require(type(rle) is dict and set(rle) == {"length", "counts"}, "RLE field whitelist mismatch")
    length = rle["length"]
    require(isinstance(length, (int, np.integer)) and not isinstance(length, (bool, np.bool_)) and length == n, "RLE length differs from original points")
    counts = rle["counts"]
    if isinstance(counts, str):
        tokens = counts.split()
        require(all(re.fullmatch(r"[0-9]+", token) for token in tokens), "RLE counts must be decimal integers")
        values = [int(token) for token in tokens]
    else:
        if not isinstance(counts, (list, tuple, np.ndarray)):
            counts = tensor_array(counts)
        require(not isinstance(counts, np.ndarray) or counts.ndim == 1, "RLE counts must be a flat integer sequence")
        require(all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in counts), "RLE counts must be integers")
        values = [int(v) for v in counts]
    require(len(values) % 2 == 0, "RLE start/length pairs must have even size")
    mask, previous_end = np.zeros(n, dtype=bool), 0
    for start, length in zip(values[::2], values[1::2]):
        end = start - 1 + length
        require(start >= 1 and length > 0 and end <= n, "RLE nonpositive or out-of-range start/run length")
        require(start - 1 >= previous_end, "RLE runs overlap or are out of order")
        mask[start - 1:end] = True
        previous_end = end
    return mask  # Empty encodings remain empty masks; never drop a proposal.


def proposal_arrays(value, n):
    require(type(value) is dict and set(value) == {"ins", "conf"}, "proposal field whitelist mismatch")
    ins, conf = value["ins"], value["conf"]
    require(type(ins) is list and len(ins) <= 100, "expected 0..100 proposals; no padding/drop")
    if not isinstance(conf, (list, tuple, np.ndarray)):
        conf = tensor_array(conf)
    require(len(conf) == len(ins), "confidence/proposal count mismatch")
    require(not isinstance(conf, np.ndarray) or conf.ndim == 1, "confidence must be a flat sequence")
    numbers = []
    for v in conf:
        if not isinstance(v, (int, float, np.integer, np.floating)):
            a = tensor_array(v)
            require(a.ndim == 0 and a.dtype.kind in "if", "confidence must contain numeric scalars")
            v = a.item()
        require(not isinstance(v, (bool, np.bool_)), "boolean confidence is invalid")
        numbers.append(float(v))
    confidence = np.asarray(numbers, dtype=np.float64)
    require(np.isfinite(confidence).all(), "confidence contains nonfinite values")
    if confidence.size:
        require(np.all((confidence >= 0) & (confidence <= 1)), f"confidence outside [0,1]: min={confidence.min()}, max={confidence.max()}; no clipping")
    masks = np.stack([decode_rle(rle, n) for rle in ins]) if ins else np.empty((0, n), dtype=bool)
    return masks, confidence


def load_query(path):
    with np.load(path, allow_pickle=False) as f:
        keys = set(f.files)
        require({"point_id", "coord", "prob"} <= keys <= {"point_id", "coord", "prob", "feat"} and len(keys) == len(f.files), "query field whitelist mismatch")
        return {k: f[k] for k in ("point_id", "coord", "prob")}  # Do not decompress unused feat.


def validate_query(query, raw_coord, n):
    require(set(query) == {"point_id", "coord", "prob"}, "selected query fields differ from whitelist")
    ids, coord, prob = (query[k] for k in ("point_id", "coord", "prob"))
    require(n > 0 and ids.shape == (n,) and ids.dtype.kind in "iu" and np.array_equal(ids, np.arange(n)), "point_id must be original arange(N)")
    require(coord.shape == (n, 3) and coord.dtype.kind == "f" and np.isfinite(coord).all(), "invalid query coordinates")
    require(raw_coord.shape == coord.shape and raw_coord.dtype == coord.dtype and raw_coord.tobytes(order="C") == coord.tobytes(order="C"), "raw/query coord must be bitwise identical; no remapping")
    require(prob.shape == (n, 57) and prob.dtype.kind == "f" and np.isfinite(prob).all(), "prob must be finite N x 57")
    require(np.all((prob >= 0) & (prob <= 1)) and np.allclose(prob.sum(1), 1, rtol=0, atol=1e-5), "prob must be normalized without correction")


def freeze_inputs(dev, proposals, dc, data, out, progress, write_manifest):
    before, outputs, scene_records = {}, {}, {}
    def bind(path, expected=None):
        key = str(path)
        require(key not in before, "duplicate input binding")
        actual = sha(path)
        require(expected is None or actual == expected, "SHA256 mismatch: " + key)
        before[key] = actual
        return actual
    progress("verify_development_identity_CPU", 0, 7)
    bind(dev / "run.json", DEV_SHA)
    run = read_json(dev / "run.json"); identity = run["identity"]
    require(run["status"] == "completed" and identity["partition"] == "development" and identity["split"] == "train", "only completed development/train source")
    require(json_sha(identity) == run["identity_sha256"], "source identity SHA mismatch")
    require(tuple(r["scene"] for r in identity["scenes"]) == SCENES and set(run["scene_commit_sha256"]) == set(SCENES), "source seven-development whitelist mismatch")
    commits, files = {}, {}
    for i, scene in enumerate(SCENES):
        progress("hash_inputs_before_CPU", i, 7, scene)
        paths = {"commit": scene_path(dev, scene, "commit"), "query": scene_path(dev, scene, "query"),
                 "proposal": scene_path(proposals, scene, "proposal"), "dc": scene_path(dc, scene, "dc"), "coord": scene_path(data, scene, "coord")}
        bind(paths["commit"], run["scene_commit_sha256"][scene]); rec = read_json(paths["commit"])
        require(rec["status"] == "committed" and rec["identity_sha256"] == run["identity_sha256"] and rec["scene"] == scene and rec["physical_room"] == scene[:9], "query commit identity mismatch")
        require(type(rec["n_points"]) is int and rec["n_points"] > 0 and rec["checks"]["raw_point_alignment"] is True, "query commit point identity invalid")
        target = f"evaluator/targets_{scene}.npz"
        require(set(rec["evaluator_files"]) == {target} and re.fullmatch(r"[0-9a-f]{64}", rec["evaluator_files"][target]), "evaluator metadata whitelist mismatch")
        bind(paths["query"], rec["files"]["query.npz"])
        coord_hashes = [v for k, v in identity["query_input_sha256"].items() if k.endswith(f"/train/{scene}/coord.npy")]
        require(len(coord_hashes) == 1, "source raw coord identity missing or ambiguous")
        bind(paths["coord"], coord_hashes[0]); bind(paths["proposal"]); bind(paths["dc"])
        commits[scene], files[scene] = rec, paths
    source = {p.name: bind(p) for p in (Path(__file__).resolve(), Path(__file__).with_name("test_prepare.py").resolve())}
    manifest = dict(status="preparing", provenance_status=PROVENANCE, conditional_probe_allowed=False, method_success=False,
                    formal_eligible=False, unlock_locked_validation=False, predictions_generated=False, query_gt_loaded=False,
                    device="cpu", threads=4, scenes=list(SCENES), input_sha256_before=dict(before), source_sha256=source,
                    source_dev_dir=str(dev), source_dev_run_sha256=DEV_SHA, source_identity_sha256=run["identity_sha256"], scene_commit_sha256=run["scene_commit_sha256"],
                    evaluator_files_metadata={s: commits[s]["evaluator_files"] for s in SCENES}, evaluator_files_read=False,
                    schema={"point_id": "integer[N] arange", "coord": "source float[N,3] bitwise unchanged", "prob": "source float[N,57] unchanged",
                            "masks": "bool[K,N] original proposal order; 0<=K<=100", "confidence": "float64[K] no clipping", "dc_feat": "float32[N,32] unchanged"},
                    historical_checkpoint_identity_verified=False, historical_cache_provenance_complete=False, disclosures=DISCLOSURES,
                    proposal_deserialization=dict(mode="restricted_numpy_zip_data_pkl", persistent_ids=False, tensor_storage=False,
                                                  protocol2_bytes="bounded_str_latin1_only", max_archive_and_expanded_bytes=MAX_PROPOSAL_BYTES,
                                                  max_decoded_bytes=MAX_ARRAY_BYTES, max_pickle_operations=MAX_PICKLE_OPS, unsafe_fallback=False),
                    torch_deserialization=dict(scope="DC32_only", map_location="cpu", weights_only=True, unsafe_fallback=False))
    write_manifest(manifest)
    for i, scene in enumerate(SCENES):
        progress("validate_and_freeze_scene_CPU", i, 7, scene)
        paths, n = files[scene], commits[scene]["n_points"]
        query = load_query(paths["query"])
        raw_coord = np.load(paths["coord"], allow_pickle=False)
        validate_query(query, raw_coord, n)
        masks, confidence = proposal_arrays(load_proposals(paths["proposal"]), n)
        features = tensor_array(safe_load(paths["dc"]))
        require(features.dtype == np.float32 and features.shape == (n, 32) and np.isfinite(features).all(), "DC must be finite float32[N,32]")
        arrays = dict(query, masks=masks, confidence=confidence, dc_feat=features)
        require(set(arrays) == OUTPUT_KEYS, "output field whitelist mismatch")
        relative = f"inputs/{scene}.npz"; dest = out / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            np.savez(f, **arrays)
        outputs[relative] = sha(dest)
        scene_records[scene] = dict(n_points=n, n_proposals=len(masks), zero_proposals=len(masks) == 0, mask_sizes=masks.sum(1).tolist(),
                                    confidence_min=float(confidence.min()) if confidence.size else None,
                                    confidence_max=float(confidence.max()) if confidence.size else None,
                                    query_coord_equals_train_coord_bitwise=True, point_id_arange=True,
                                    input_paths={k: str(v) for k, v in paths.items()})
    after = {}
    for i, (path, expected) in enumerate(before.items()):
        progress("hash_inputs_after_CPU", i, len(before), Path(path).name)
        after[path] = sha(path)
        require(after[path] == expected, "input changed during freeze: " + path)
    manifest.update(status="completed", conditional_probe_allowed=True, input_sha256_after=after,
                    all_inputs_unchanged=True, output_sha256=outputs, scene_records=scene_records)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dev-dir", "proposal-dir", "dc-dir", "data-root", "out-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--wall-seconds", type=float, default=300.)
    args = parser.parse_args(argv)
    require(math.isfinite(args.wall_seconds) and 0 < args.wall_seconds <= 300, "CPU wall budget must be in (0,300]")
    dev, proposals, dc, data, out = (Path(p).resolve() for p in (args.dev_dir, args.proposal_dir, args.dc_dir, args.data_root, args.out_dir))
    require(all(out != p and out not in p.parents and p not in out.parents for p in (dev, proposals, dc, data)), "OUT must be separate from all input roots")
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), "OUT nonempty: refuse overwrite")
    started, lock = time.monotonic(), threading.RLock()
    state = dict(status="running", phase="start_CPU", index=0, total=7, device="cpu", threads=4, pid=os.getpid(),
                 wall_seconds=args.wall_seconds, provenance_status=PROVENANCE, method_success=False, formal_eligible=False)
    with (out / "run.json").open("x", encoding="utf-8") as f:
        json.dump(state, f)
    def progress(phase, index, total, scene=None, status="running", **extra):
        with lock:
            state.update(phase=phase, index=index, total=total, scene=scene, status=status, elapsed_seconds=time.monotonic() - started, **extra)
            for name in ("run.json", "progress.json"):
                write_json(out / name, state)
            print(f"[CPU] {phase} {index}/{total} {scene or ''} {status}", flush=True)
    def terminal(status, **extra):
        with lock:
            path = out / "manifest.json"
            record = read_json(path) if path.exists() else dict(provenance_status=PROVENANCE, disclosures=DISCLOSURES)
            record.update(status=status, conditional_probe_allowed=False, method_success=False, formal_eligible=False, **extra)
            write_json(path, record)
            progress(state["phase"], state["index"], state["total"], state.get("scene"), status, **extra)
    def write_manifest(record):
        with lock:
            require(state["status"] == "running", "cannot write manifest after terminal state")
            write_json(out / "manifest.json", record)
    def expire():
        with lock:
            if state["status"] == "running":
                try:
                    terminal("budget_exhausted", next_task=False)
                finally:
                    os._exit(2)  # Only this CLI worker, even if writing a terminal record failed.
    timer = threading.Timer(args.wall_seconds, expire); timer.daemon = True
    progress("start_CPU", 0, 7); timer.start()
    try:
        result = freeze_inputs(dev, proposals, dc, data, out, progress, write_manifest)
        with lock:
            if time.monotonic() - started >= args.wall_seconds:
                terminal("budget_exhausted", next_task=False)
                return 2
            result.update(wall_seconds=args.wall_seconds, elapsed_seconds=time.monotonic() - started)
            write_json(out / "manifest.json", result)
            progress("frozen_inputs_CPU", 7, 7, status="completed")
        return 0
    except Exception as error:
        terminal("not_valid", error=str(error), next_task=False)
        return 1
    finally:
        timer.cancel()


if __name__ == "__main__":
    sys.exit(main())
