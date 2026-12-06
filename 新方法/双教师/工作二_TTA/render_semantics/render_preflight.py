#!/usr/bin/env python3
"""N6-A fixed single-view RGB/point-ID geometry preflight, CPU only.
No labels, source probabilities/features, real RGB/depth/masks, or model imports.
--data-root contains train/scene0392_00/{coord,color}.npy.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_key] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
import numpy as np
from PIL import Image

SCENE, FRAME, N_POINTS = "scene0392_00", "00000", 237895
DEV_SHA = "329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921"
POSE_SHA = "74b7356dc9ac612d9e19c7b12f33193a0d6b601afd11c44b3e981fa42df0a56a"
WIDTH, HEIGHT, NEAR = 640, 480, .1
K = np.array([[320., 0., 319.5], [0., 320., 239.5], [0., 0., 1.]])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def under(root, relative):
    path = (root / relative).resolve()
    require(root.resolve() in path.parents, "input path escapes root")
    return path


def load_query_identity(path):
    with np.load(path, allow_pickle=False) as f:
        require(set(f.files) == {"coord", "point_id", "feat", "prob"} and len(f.files) == 4, "query field whitelist mismatch")
        return {k: f[k] for k in ("coord", "point_id")}  # Never request prob/feat members.


def validate_identity(coord, color, query, n):
    require(coord.shape == (n, 3) and coord.dtype == np.float32 and np.isfinite(coord).all(), "raw coord must be finite float32[N,3]")
    require(color.shape == (n, 3) and color.dtype == np.uint8, "color must be uint8[N,3], no clipping")
    require(set(query) == {"coord", "point_id"}, "query identity-only fields required")
    qcoord, ids = query["coord"], query["point_id"]
    require(qcoord.shape == coord.shape and qcoord.dtype == coord.dtype and qcoord.tobytes() == coord.tobytes(), "raw/query coordinates not bitwise identical")
    require(ids.shape == (n,) and ids.dtype.kind in "iu" and np.array_equal(ids, np.arange(n)), "point_id must equal arange(N)")


def validate_camera(t):
    t = np.asarray(t, dtype=np.float64)
    require(t.shape == (4, 4) and np.isfinite(t).all() and np.array_equal(t[3], [0., 0., 0., 1.]), "camera pose finite 4x4/last row invalid")
    rotation = t[:3, :3]
    error = float(np.max(np.abs(rotation.T @ rotation - np.eye(3))))
    determinant = float(np.linalg.det(rotation))
    require(error <= 1e-4 and determinant > 0, "camera rotation not orthogonal/proper; no repair")
    inverse = np.linalg.inv(t)
    require(np.isfinite(inverse).all(), "camera inverse nonfinite")
    return inverse, dict(rotation_orthogonality_max_abs=error, rotation_determinant=determinant,
                         inverse_identity_max_abs=float(np.max(np.abs(inverse @ t - np.eye(4)))))


def camera_coordinates(coord, inverse):
    """Fixed float64 evaluation of inv(T)@[XYZ,1], independent of batch size."""
    x = np.asarray(coord, dtype=np.float64)
    return x[:, 0, None] * inverse[:3, 0] + x[:, 1, None] * inverse[:3, 1] + x[:, 2, None] * inverse[:3, 2] + inverse[:3, 3]


def project(coord, inverse, k, width, height, near):
    camera = camera_coordinates(coord, inverse)
    eligible = np.isfinite(camera).all(1) & (camera[:, 2] >= near)
    ids = np.flatnonzero(eligible)
    z = camera[ids, 2]
    u = k[0, 0] * camera[ids, 0] / z + k[0, 2]
    v = k[1, 1] * camera[ids, 1] / z + k[1, 2]
    inside = np.isfinite(u) & np.isfinite(v) & (u >= -.5) & (u < width - .5) & (v >= -.5) & (v < height - .5)
    ids, u, v, z = ids[inside], u[inside], v[inside], z[inside]
    return dict(point_id=ids.astype(np.int64), x=np.floor(u + .5).astype(np.int64), y=np.floor(v + .5).astype(np.int64), z=z), dict(
        raw_points=len(coord), finite_near_eligible_points=int(eligible.sum()), projected_centers_inside=len(ids))


def rasterize_sort(projected, color, width, height):
    pixel_parts, id_parts, depth_parts = [], [], []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            x, y = projected["x"] + dx, projected["y"] + dy
            keep = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            pixel_parts.append(y[keep] * width + x[keep])
            id_parts.append(projected["point_id"][keep]); depth_parts.append(projected["z"][keep])
    pixels, ids, z = map(np.concatenate, (pixel_parts, id_parts, depth_parts))
    owner = np.full(width * height, -1, dtype=np.int64)
    depth = np.full(width * height, np.inf, dtype=np.float64)
    if len(pixels):
        order = np.lexsort((ids, z, pixels))  # pixel, exact depth, then raw ID.
        ordered_pixels = pixels[order]
        first = np.r_[True, ordered_pixels[1:] != ordered_pixels[:-1]]
        winners = order[first]
        owner[pixels[winners]], depth[pixels[winners]] = ids[winners], z[winners]
    valid = owner >= 0
    rgb = np.zeros((width * height, 3), dtype=np.uint8)
    rgb[valid] = color[owner[valid]]
    return dict(rgb=rgb.reshape(height, width, 3), owner_id=owner.reshape(height, width),
                depth=depth.reshape(height, width), valid=valid.reshape(height, width))


def reference_zbuffer(projected, width, height):
    """Independent two-pass scatter-min, no sorting or shared winner selection."""
    depth = np.full((height, width), np.inf, dtype=np.float64)
    sentinel = np.iinfo(np.int64).max
    owner = np.full((height, width), sentinel, dtype=np.int64)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            row, col = projected["y"] + dy, projected["x"] + dx
            keep = (row >= 0) & (row < height) & (col >= 0) & (col < width) & np.isfinite(projected["z"])
            np.minimum.at(depth, (row[keep], col[keep]), projected["z"][keep])
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            row, col = projected["y"] + dy, projected["x"] + dx
            keep = (row >= 0) & (row < height) & (col >= 0) & (col < width) & np.isfinite(projected["z"])
            indices = np.flatnonzero(keep)
            target_depth = depth[row[indices], col[indices]]
            equal = np.isfinite(target_depth) & (projected["z"][indices] == target_depth)
            indices = indices[equal]
            np.minimum.at(owner, (row[indices], col[indices]), projected["point_id"][indices])
    require(np.array_equal(owner != sentinel, np.isfinite(depth)), "reference valid depth/ID disagreement")
    owner[owner == sentinel] = -1
    return owner, depth


def verify_render(arrays, coord, color, inverse, k, width, height, near, projected):
    require(set(arrays) == {"rgb", "owner_id", "depth", "valid"}, "render field whitelist")
    rgb, owner, depth, valid = (arrays[key] for key in ("rgb", "owner_id", "depth", "valid"))
    require(rgb.shape == (height, width, 3) and rgb.dtype == np.uint8 and owner.shape == depth.shape == valid.shape == (height, width), "render shapes/dtype")
    require(owner.dtype == np.int64 and depth.dtype == np.float64 and valid.dtype == bool, "owner/depth/valid dtype")
    require(np.array_equal(valid, owner >= 0) and np.array_equal(valid, np.isfinite(depth)), "render valid identity inconsistent")
    require(np.all(owner[~valid] == -1) and np.all(np.isposinf(depth[~valid])) and np.all(rgb[~valid] == 0), "invalid RGB/owner/depth inconsistent")
    require(np.all(owner[valid] < len(coord)), "owner outside original point range")
    rows, cols = np.nonzero(valid); ids = owner[valid]
    require(np.array_equal(rgb[valid], color[ids]), "RGB not equal to winning original point color")
    if len(ids):
        cam = camera_coordinates(coord[ids], inverse)
        u, v = k[0, 0] * cam[:, 0] / cam[:, 2] + k[0, 2], k[1, 1] * cam[:, 1] / cam[:, 2] + k[1, 2]
        require(np.isfinite(cam).all() and np.all(cam[:, 2] >= near) and np.array_equal(depth[valid], cam[:, 2]), "winning depth differs from original camera z")
        require(np.all((u >= -.5) & (u < width - .5) & (v >= -.5) & (v < height - .5)), "winning center outside continuous image bounds")
        require(np.all(np.maximum(np.abs(cols - np.floor(u + .5)), np.abs(rows - np.floor(v + .5))) <= 1), "owner reprojection outside 3x3 footprint")
    reference_owner, reference_depth = reference_zbuffer(projected, width, height)
    require(np.array_equal(owner, reference_owner) and np.array_equal(depth, reference_depth), "independent scatter reference disagreement")
    visible = len(np.unique(ids))
    require(len(ids) > 0 and visible > 0, "blocked: fixed view has no valid pixels/owners")
    return dict(valid_pixels=len(ids), valid_pixel_fraction=float(valid.mean()), hole_fraction=float((~valid).mean()),
                unique_visible_points=visible, unique_visible_point_fraction=visible / len(coord),
                depth_quantiles_m={str(q): float(np.quantile(depth[valid], q)) for q in (0., .01, .5, .99, 1.)},
                checks=dict(exact_RGB_owner=True, exact_owner_depth=True, reprojection_3x3=True, invalid_fields_consistent=True,
                            independent_scatter_reference_exact=True),
                caveat="Visibility among sampled points only; splat footprint is not observed surface area or proof of real unobstructed visibility.")


def execute(dev, data, pose, out, progress, publish):
    before = {}
    def bind(path, expected=None):
        actual = sha(path)
        require(expected is None or actual == expected, "input SHA mismatch: " + str(path))
        before[str(path)] = actual
    progress("verify_frozen_identity_CPU", 0, 1)
    run_path = under(dev, "run.json"); bind(run_path, DEV_SHA); run = read_json(run_path)
    require(run["status"] == "completed" and run["identity"]["partition"] == "development" and run["identity"]["split"] == "train", "only fixed completed development/train source")
    commit_path = under(dev, f"scenes/{SCENE}/commit.json")
    bind(commit_path, run["scene_commit_sha256"][SCENE]); commit = read_json(commit_path)
    require(commit["status"] == "committed" and commit["scene"] == SCENE and commit["identity_sha256"] == run["identity_sha256"] and commit["n_points"] == N_POINTS, "scene commit identity mismatch")
    paths = dict(query=under(dev, f"scenes/{SCENE}/query.npz"), coord=under(data, f"train/{SCENE}/coord.npy"),
                 color=under(data, f"train/{SCENE}/color.npy"), pose=pose)
    bind(paths["query"], commit["files"]["query.npz"]); bind(pose, POSE_SHA)
    for key in ("coord", "color"):
        expected = [digest for path, digest in run["identity"]["query_input_sha256"].items() if path.endswith(f"/train/{SCENE}/{key}.npy")]
        require(len(expected) == 1, "geometry source hash missing/ambiguous: " + key)
        bind(paths[key], expected[0])
    code = {p.name: sha(p) for p in (Path(__file__).resolve(), Path(__file__).with_name("test_render.py").resolve())}
    for name, digest in code.items():
        before[str(Path(__file__).resolve().with_name(name))] = digest
    identity = dict(scene=SCENE, frame_id=FRAME, input_paths={key: str(p) for key, p in paths.items()},
                    input_sha256_before=dict(before), source_sha256=code, dev_run_sha256=DEV_SHA, scene_commit_sha256=run["scene_commit_sha256"][SCENE],
                    query_members_read=["coord", "point_id"], prob_feat_read=False, GT_read=False, old_RGB_depth_mask_read=False)
    publish("input_identity.json", identity)
    query = load_query_identity(paths["query"])
    coord, color = np.load(paths["coord"], allow_pickle=False), np.load(paths["color"], allow_pickle=False)
    validate_identity(coord, color, query, N_POINTS)
    t = np.loadtxt(pose, dtype=np.float64); inverse, pose_checks = validate_camera(t)
    camera = dict(scene=SCENE, frame_id=FRAME, camera_to_world=t.tolist(), world_to_camera=inverse.tolist(), K=K.tolist(),
                  width=WIDTH, height=HEIGHT, horizontal_fov_degrees=90., near_m=NEAR, far_m=None, checks=pose_checks,
                  axes="camera x right, y down, z forward", raw_axis_alignment=False, pose_changed=False,
                  transform="X_camera=inv(T_camera_to_world)@[X_raw,1]; float64 fixed elementwise sum",
                  pixel_rule="continuous [-.5,W-.5)x[-.5,H-.5); floor(u+.5),floor(v+.5)",
                  splat="fixed 3x3 centered integer footprint; discard out-of-image pixels",
                  competition="minimum exact float64 camera z, then smallest original point_id; no epsilon",
                  invalid="RGB=0, owner_id=-1, depth=+inf, valid=false", interpolation=False, hole_filling=False)
    publish("camera.json", camera)
    progress("project_all_original_points_CPU", 0, 1)
    projected, stats = project(coord, inverse, K, WIDTH, HEIGHT, NEAR)
    arrays = rasterize_sort(projected, color, WIDTH, HEIGHT)
    progress("independent_zbuffer_and_owner_checks_CPU", 0, 1)
    stats.update(verify_render(arrays, coord, color, inverse, K, WIDTH, HEIGHT, NEAR, projected))
    progress("save_exact_render_CPU", 0, 1)
    with (out / "render_arrays.npz").open("xb") as f:
        np.savez(f, **arrays)
    with (out / "render.png").open("xb") as f:
        Image.fromarray(arrays["rgb"]).save(f, format="PNG")
    with Image.open(out / "render.png") as image:
        require(image.mode == "RGB" and np.array_equal(np.asarray(image), arrays["rgb"]), "PNG roundtrip differs from exact RGB")
    after = {}
    for path, expected in before.items():
        progress("verify_input_SHA_after_CPU", len(after), len(before), Path(path).name)
        after[path] = sha(path)
        require(after[path] == expected, "input changed during render: " + path)
    identity.update(input_sha256_after=after, all_inputs_unchanged=True, raw_points=N_POINTS,
                    coord_bitwise_equal=True, point_id_arange=True, color_dtype="uint8", color_row_identity="same frozen raw geometry hash chain")
    publish("input_identity.json", identity)
    artifacts = {name: sha(out / name) for name in ("render.png", "render_arrays.npz", "camera.json", "input_identity.json")}
    return dict(scene=SCENE, frame_id=FRAME, status="completed", completed=True, geometry_preflight_passed=True,
                method_success=False, formal_eligible=False, unlock_locked_validation=False, model_executed=False, gpu_used=False,
                GT_read=False, prob_feat_read=False, old_RGB_depth_mask_read=False, source_sha256=code, artifact_sha256=artifacts,
                input_sha256_before=before, input_sha256_after=after, statistics=stats, readability_status="not_assessed; one observation by coordinator, no camera tuning",
                semantic_effectiveness="not_tested; geometry passing is not semantic accuracy", next_task_started=False,
                limitations=["RGB was already a source input; no new sensor observation.", "Missing surfaces, holes, and fused RGB noise remain.",
                             "Only this fixed view; hidden points receive no evidence. 3x3 splats are not real surface area."])


class BudgetExceeded(RuntimeError):
    pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dev-dir", "data-root", "pose", "out-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--wall-seconds", type=float, default=120.)
    args = parser.parse_args(argv)
    require(math.isfinite(args.wall_seconds) and 0 < args.wall_seconds <= 120, "CPU wall budget must be in (0,120]")
    dev, data, pose, out = (Path(v).resolve() for v in (args.dev_dir, args.data_root, args.pose, args.out_dir))
    require(all(out != p and p not in out.parents and out not in p.parents for p in (dev, data, pose.parent)), "OUT must be separate from inputs")
    out.mkdir(parents=True, exist_ok=True); require(not any(out.iterdir()), "OUT nonempty; no overwrite")
    started, lock = time.monotonic(), threading.RLock()
    state = dict(status="running", phase="start_CPU", index=0, total=1, device="cpu", threads=4, scene=SCENE, frame_id=FRAME,
                 pid=os.getpid(), wall_seconds=args.wall_seconds, completed=False, method_success=False, formal_eligible=False)
    with (out / "run.json").open("x", encoding="utf-8") as f:
        json.dump(state, f)
    def check():
        if time.monotonic() - started >= args.wall_seconds:
            raise BudgetExceeded("fixed render CPU wall budget exhausted")
    def publish(name, value):
        with lock:
            require(state["status"] == "running", "cannot publish after terminal state")
            check(); write_json(out / name, value); check()
    def progress(phase, index, total, item=None):
        with lock:
            check()
            state.update(phase=phase, index=index, total=total, item=item, elapsed_seconds=time.monotonic() - started)
            for name in ("run.json", "progress.json"):
                write_json(out / name, state)
            check()
            print(f"[CPU] {phase} {index}/{total} {item or ''}", flush=True)
    def terminal(status, error):
        with lock:
            state.update(status=status, completed=False, error=error, elapsed_seconds=time.monotonic() - started, next_task_started=False)
            path = out / "manifest.json"; m = read_json(path) if path.exists() else {}
            m.update(state, geometry_preflight_passed=False, semantic_effectiveness="not_tested")
            write_json(path, m)
            for name in ("run.json", "progress.json"):
                write_json(out / name, state)
    def expire():
        with lock:
            if state["status"] == "running":
                try:
                    terminal("budget_exhausted", "fixed render CPU wall budget exhausted")
                finally:
                    os._exit(2)  # This worker only, even if terminal persistence fails.
    timer = threading.Timer(args.wall_seconds, expire); timer.daemon = True
    timer.start()
    try:
        progress("start_CPU", 0, 1)
        result = execute(dev, data, pose, out, progress, publish)
        with lock:
            check()
            result.update(wall_seconds=args.wall_seconds, elapsed_seconds=time.monotonic() - started)
            write_json(out / "manifest.json", result)
            final = dict(state, status="completed", completed=True, phase="finished_CPU", index=1, total=1, elapsed_seconds=time.monotonic() - started)
            for name in ("run.json", "progress.json"):
                write_json(out / name, final)
            check()  # Completion is accepted only after all final writes, within the budget.
            state.update(final)
        return 0
    except BudgetExceeded as error:
        terminal("budget_exhausted", str(error)); return 2
    except Exception as error:
        terminal("blocked" if "blocked:" in str(error) else "failed", str(error)); return 1
    finally:
        timer.cancel()


if __name__ == "__main__":
    sys.exit(main())
