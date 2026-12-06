#!/usr/bin/env python3
"""N9 CPU-only unlabeled geometry contexts; extraction only, no matching/model/GT.

CLI --bank is the frozen control_memory.npz file, not its directory.
Consumers must require manifest.status=completed AND verify the complete seal.
"""
import os
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "4"
import argparse
import hashlib
import json
from pathlib import Path
import threading
import time
import traceback
import numpy as np
import scipy
from scipy.spatial import cKDTree

BANK_SHA = "0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a"
MANIFEST_SHA = "ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42"
POINTS, SCANS, ROOMS = 7135, 237, 191
RADIUS, CANDIDATE_CAP, CONTEXT_MAX, WALL_SECONDS = 0.3, 8192, 32, 600.0
STATUS = {0: "ok", 1: "budget_abstain", 2: "insufficient_context", 3: "zero_normal"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(str(tmp), str(path))


def save_npz(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("xb") as stream:
        np.savez_compressed(stream, **value)
    os.replace(str(tmp), str(path))


def bank_identity(path):
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key] for key in ("scene", "point_id", "coord")}


def identity(bank, manifest):
    require(sha(bank) == BANK_SHA and sha(manifest) == MANIFEST_SHA, "bank/manifest SHA mismatch")
    data, meta = bank_identity(bank), read_json(manifest)
    require(meta["status"] == "completed" and meta["control_nodes"] == POINTS and
            meta["control_memory_sha256"] == BANK_SHA, "bank manifest mismatch")
    n = len(data["scene"])
    require(n == POINTS and data["coord"].shape == (n, 3) and data["coord"].dtype == np.float32 and
            np.isfinite(data["coord"]).all(), "invalid bank coordinates")
    require(data["point_id"].shape == (n,) and data["point_id"].dtype.kind in "iu" and
            np.all(data["point_id"] >= 0), "invalid bank point IDs")
    require(len(set(zip(data["scene"].tolist(), data["point_id"].tolist()))) == n, "duplicate bank identity")
    scenes = sorted(set(str(s) for s in data["scene"]))
    require(len(scenes) == SCANS and len({s[:9] for s in scenes}) == ROOMS and
            set(scenes) == set(meta["memory_scenes"]), "scene/room coverage mismatch")
    records = {r["scene"]: r for r in meta["scene_records"]}
    require(len(records) == SCANS and set(records) == set(scenes), "scene records mismatch")
    return data, records


def fps(coord, center_id, candidate_ids):
    """At most 32 distinct XYZ; center seeds min-distance and never enters FPS."""
    ids = np.sort(np.asarray(candidate_ids, dtype=np.int64))
    xyz = np.asarray(coord[ids], dtype=np.float64)
    keep = np.any(xyz != np.asarray(coord[center_id], dtype=np.float64), axis=1)
    ids, xyz = ids[keep], xyz[keep]
    if len(ids) == 0:
        return ids
    _, first = np.unique(xyz, axis=0, return_index=True)
    first = np.sort(first)  # IDs were sorted: first occurrence is smallest original point ID.
    ids, xyz = ids[first], xyz[first]
    distances = np.sum((xyz - coord[center_id]) ** 2, axis=1)
    selected = []
    for _ in range(min(CONTEXT_MAX, len(ids))):
        best = int(np.argmax(distances))  # exact ties: original point ID ascending
        selected.append(int(ids[best]))
        distances = np.minimum(distances, np.sum((xyz - xyz[best]) ** 2, axis=1))
        distances[best] = -1.0
    return np.asarray(selected, dtype=np.int64)


def scene_context(coord, normal, bank, rows, check):
    require(coord.ndim == 2 and coord.shape[1] == 3 and coord.dtype == np.float32 and
            normal.shape == coord.shape and normal.dtype in (np.float32, np.float64) and
            np.isfinite(coord).all() and np.isfinite(normal).all(), "invalid raw geometry/normals")
    ids = bank["point_id"][rows].astype(np.int64)
    require(np.all(ids < len(coord)), "center ID exceeds raw cloud")
    selected = np.ascontiguousarray(coord[ids])
    expected = np.ascontiguousarray(bank["coord"][rows])
    require(selected.dtype == expected.dtype and selected.tobytes() == expected.tobytes(), "raw center coord bytes mismatch")
    count = len(rows)
    result = dict(bank_row=np.asarray(rows, dtype=np.int64), scene=bank["scene"][rows], center_point_id=ids,
                  coord=np.zeros((count, 33, 3), dtype=np.float32), normal=np.zeros((count, 33, 3), dtype=np.float64),
                  point_id=np.full((count, 33), -1, dtype=np.int64), valid_count=np.ones(count, dtype=np.int32),
                  status=np.zeros(count, dtype=np.int8), candidate_count=np.zeros(count, dtype=np.int64))
    result["coord"][:, 0], result["normal"][:, 0], result["point_id"][:, 0] = coord[ids], normal[ids], ids
    xyz = np.ascontiguousarray(coord, dtype=np.float64)
    tree = cKDTree(xyz, leafsize=16, compact_nodes=True, balanced_tree=True)
    counts = tree.query_ball_point(xyz[ids], RADIUS, p=2, eps=0, workers=4, return_length=True)
    result["candidate_count"][:] = counts
    for i, center in enumerate(ids):
        check()
        if counts[i] > CANDIDATE_CAP:
            result["status"][i] = 1
            continue
        candidates = np.asarray(tree.query_ball_point(xyz[center], RADIUS, p=2, eps=0, workers=4), dtype=np.int64)
        delta = xyz[candidates] - xyz[center]
        candidates = candidates[np.sum(delta * delta, axis=1) <= RADIUS * RADIUS]
        require(center in candidates, "radius query lost center")
        chosen = fps(xyz, int(center), candidates)
        p = len(chosen) + 1
        result["point_id"][i, 1:p] = chosen
        result["coord"][i, 1:p], result["normal"][i, 1:p] = coord[chosen], normal[chosen]
        result["valid_count"][i] = p
        result["status"][i] = 2 if p < 6 else (3 if np.any(np.all(result["normal"][i, :p] == 0, axis=1)) else 0)
    result["eligible"] = result["status"] == 0
    return result


def execute(bank_path, manifest_path, data_root, out, check, publish):
    bank, records = identity(bank_path, manifest_path)
    geometry = {}
    for scene in sorted(records):
        check()
        folder = data_root / "train" / scene
        geometry[scene] = {key: dict(path=str(folder / (key + ".npy")), sha256=sha(folder / (key + ".npy")))
                           for key in ("coord", "normal")}
    info = dict(status="frozen", bank_sha256=BANK_SHA, bank_manifest_sha256=MANIFEST_SHA, script_sha256=sha(__file__),
                geometry_provenance="new_inputs_hashed_before_and_after_not_bound_by_old_manifest",
                old_manifest_schema="scene_records[].checks.raw_points exists; no raw coord/normal SHA in frozen manifest",
                geometry=geometry, radius_m=RADIUS, candidate_cap=CANDIDATE_CAP, context_max=CONTEXT_MAX,
                normal_policy="raw values preserved losslessly in float64; no unit normalization", coord_policy="original meters; center not subtracted",
                fps_rule="center slot0 excluded from candidates; unique exact XYZ uses smallest raw point ID; seed farthest from center; then max min squared distance including center; ties smallest raw point ID; at most32",
                over_cap_policy="more than8192 raw radius candidates: budget_abstain center, no voxel fallback or truncation",
                status_codes=STATUS, numpy=np.__version__, scipy=scipy.__version__, labels_read=False, rgb_read=False)
    write_json(out / "input_identity.json", info)
    files = {"input_identity.json": sha(out / "input_identity.json")}
    joined = None
    for done, scene in enumerate(sorted(records), 1):
        check()
        spec = geometry[scene]
        require(all(sha(v["path"]) == v["sha256"] for v in spec.values()), "geometry changed before load")
        coord, normal = [np.load(spec[key]["path"], allow_pickle=False) for key in ("coord", "normal")]
        require(len(coord) == int(records[scene]["checks"]["raw_points"]), "raw point count changed")
        rows = np.flatnonzero(bank["scene"] == scene)
        part = scene_context(coord, normal, bank, rows, check)
        require(all(sha(v["path"]) == v["sha256"] for v in spec.values()), "geometry changed after extraction")
        del coord, normal
        if joined is None:
            joined = {k: np.empty((POINTS,) + v.shape[1:], dtype=v.dtype) for k, v in part.items()}
        for key, value in part.items():
            joined[key][rows] = value
        folder = out / "scenes" / scene
        folder.mkdir(parents=True)
        save_npz(folder / "context_rows.npz", part)
        write_json(folder / "commit.json", dict(status="committed", scene=scene, rows=rows.tolist(), geometry=spec,
                   artifact_sha256=sha(folder / "context_rows.npz"), labels_read=False))
        for name in ("context_rows.npz", "commit.json"):
            files[(folder / name).relative_to(out).as_posix()] = sha(folder / name)
        publish(dict(status="running", completed_scenes=done, scene=scene))
    require(np.array_equal(joined["bank_row"], np.arange(POINTS)), "aggregate row identity mismatch")
    save_npz(out / "patches.npz", joined)
    files["patches.npz"] = sha(out / "patches.npz")
    for spec in geometry.values():
        check()
        require(all(sha(v["path"]) == v["sha256"] for v in spec.values()), "geometry changed before seal")
    require(sha(bank_path) == BANK_SHA and sha(manifest_path) == MANIFEST_SHA, "bank inputs changed")
    require(len(files) == 2 + 2 * SCANS and all(sha(out / k) == v for k, v in files.items()), "incomplete artifact set")
    check()
    write_json(out / "context_seal.json", dict(schema_version=1, status="sealed", files=files, labels_read=False,
               model_loaded=False, method_success=False, formal_eligible=False))
    return dict(status="completed", completed=True, completed_scenes=SCANS, rows=POINTS,
                status_counts={name: int(np.sum(joined["status"] == code)) for code, name in STATUS.items()},
                labels_read=False, model_loaded=False, method_success=False, formal_eligible=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "bank-manifest", "data-root", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), "output nonempty; refuse overwrite/resume")
    start = time.perf_counter()
    lock, finished = threading.RLock(), [False]

    def check():
        if time.perf_counter() - start >= WALL_SECONDS:
            raise TimeoutError("fixed context extraction deadline")

    def publish(value):
        with lock:
            state = dict(completed=False, labels_read=False, total=SCANS, total_scenes=SCANS, phase="context_scene")
            state.update(value)
            state["elapsed_s"] = time.perf_counter() - start
            errors = []
            for name in ("manifest.json", "run.json", "progress.json"):
                try:
                    write_json(out / name, state)
                except Exception as error:
                    errors.append(error)
            if errors:
                raise errors[0]

    def watchdog():
        with lock:
            if finished[0]:
                return
            try:
                publish(dict(status="budget_exhausted"))
            finally:
                os._exit(2)  # This extraction worker only; never another process.

    timer = threading.Timer(WALL_SECONDS, watchdog)
    timer.daemon = True
    timer.start()
    try:
        publish(dict(status="preparing"))
        result = execute(args.bank.resolve(), args.bank_manifest.resolve(), args.data_root.resolve(), out, check, publish)
        with lock:
            check()
            publish(result)
            check()  # Final writes are inside the budget, too.
            finished[0] = True
        print(json.dumps(result))
        return 0
    except Exception as error:
        with lock:
            publish(dict(status="budget_exhausted" if isinstance(error, TimeoutError) else "failed",
                         error=repr(error), traceback=traceback.format_exc()))
            finished[0] = True
        return 2 if isinstance(error, TimeoutError) else 1
    finally:
        timer.cancel()


if __name__ == "__main__":
    raise SystemExit(main())
