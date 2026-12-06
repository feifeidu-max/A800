#!/usr/bin/env python3
"""Independent N6-A saved-output audit. CPU<=30s; no renderer import or redraw.
Only query coord/point_id members are materialized. No GT/prob/feat/model reads.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

SCENE, FRAME, N = "scene0392_00", "00000", 237895
W, H, NEAR = 640, 480, .1
REMOTE = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_render_semantics_20261107")
DEV = Path("/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs/dev")
GEO = Path("/datasets/public/ScanNet200/train/scene0392_00")
POSE = Path("/chencen005/users/duqifei/open3dis_data/Scannet200_2D_2interval/train/scene0392_00/pose/00000.txt")
LOCAL_COPY_SHA = {
    "manifest.json": "7639146515ff869c672c338f331e1cca6631c319ec0fc84cb81c83e873c8e842",
    "render.png": "e7bba9f18ef8cc5a7881f25c6c4227998da124c5087dfabc2c0f7ba7139925c7",
    "render_arrays.npz": "4acac1df5e85b0ae63e4a35d60242ebb208caaeb37ff91a72a3c96b1e7857383",
    "camera.json": "f89b726ff32e0f28e8d1317914d8b9fc9a2d3bfa6ae31c5c51ba7baa0b8ea015",
    "input_identity.json": "a2556b3a83aeb209c4f35c9824870d2f33ac7492c4efcd4dfa4682193bda09f0",
    "run.json": "ce8a7789297dfa79dcc641d81aa0aaecff2ae74cc1fb1e365f9412a820aaa84d",
    "progress.json": "ce8a7789297dfa79dcc641d81aa0aaecff2ae74cc1fb1e365f9412a820aaa84d",
}
INPUT_SHA = {
    str(DEV / "run.json"): "329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921",
    str(DEV / "scenes" / SCENE / "commit.json"): "1d2e9b970b9e4e83a6a92338de00376161dacc88e413de5ad28c4601d51446cc",
    str(DEV / "scenes" / SCENE / "query.npz"): "958a789ae3215af90378bbb4122499f0d8762dea78f41f61eebe8893beeb9072",
    str(POSE): "74b7356dc9ac612d9e19c7b12f33193a0d6b601afd11c44b3e981fa42df0a56a",
    str(GEO / "coord.npy"): "ad577c6bd078664d13c0e26a5e8054188b936ac1eda17b370983da241ed9f2c6",
    str(GEO / "color.npy"): "d605b5ca2cee38116c9f68de8e19a250956b52d96bf7e7edfc2dc09c3a34ae50",
    str(REMOTE / "code/render_preflight.py"): "1399266aaabfe14dcfca28718ea6fc137c4645f1e50dec84c12729d71ce70063",
    str(REMOTE / "code/test_render.py"): "6a171d6dbd6c47ae3aa066784f16389b1702369876e895839a46fc7ea462360c",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path, check):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            check()
            h.update(block)
    check()
    return h.hexdigest()


def audit(folder, check):
    import numpy as np
    from PIL import Image
    checks = []
    def verify(name, value):
        check()
        if not bool(value):
            raise ValueError("verification failed: " + name)
        checks.append(name)
    output_before = {name: digest(folder / name, check) for name in LOCAL_COPY_SHA}
    verify("seven_saved_files_equal_pinned_local_copy", output_before == LOCAL_COPY_SHA)
    manifest, camera, identity = (read_json(folder / name) for name in ("manifest.json", "camera.json", "input_identity.json"))
    run, progress = (read_json(folder / name) for name in ("run.json", "progress.json"))
    artifacts = {name: LOCAL_COPY_SHA[name] for name in ("render.png", "render_arrays.npz", "camera.json", "input_identity.json")}
    verify("manifest_exact_four_artifacts", manifest["artifact_sha256"] == artifacts)
    verify("renderer_completed_geometry_only", manifest["status"] == "completed" and manifest["completed"] is True and manifest["geometry_preflight_passed"] is True)
    for key in ("GT_read", "prob_feat_read", "old_RGB_depth_mask_read", "model_executed", "gpu_used", "method_success", "formal_eligible", "unlock_locked_validation", "next_task_started"):
        verify("manifest_false_" + key, manifest[key] is False)
    verify("terminal_run_progress_agree", run == progress and run["status"] == "completed" and run["completed"] is True)
    verify("renderer_budget_and_cpu", manifest["wall_seconds"] == 120. and 0 <= manifest["elapsed_seconds"] < 120. and run["elapsed_seconds"] < 120. and run["device"] == "cpu" and run["threads"] == 4)
    verify("fixed_scene_frame", all(m["scene"] == SCENE and m["frame_id"] == FRAME for m in (manifest, camera, identity, run)))
    verify("input_before_after_fixed", manifest["input_sha256_before"] == manifest["input_sha256_after"] == INPUT_SHA)
    verify("identity_input_hashes_match", identity["input_sha256_before"] == identity["input_sha256_after"] == INPUT_SHA and identity["all_inputs_unchanged"] is True)
    paths = dict(query=str(DEV / "scenes" / SCENE / "query.npz"), coord=str(GEO / "coord.npy"), color=str(GEO / "color.npy"), pose=str(POSE))
    verify("identity_exact_input_paths", identity["input_paths"] == paths)
    verify("identity_read_schema", identity["query_members_read"] == ["coord", "point_id"] and identity["GT_read"] is False and identity["prob_feat_read"] is False and identity["old_RGB_depth_mask_read"] is False)
    source = {name: INPUT_SHA[str(REMOTE / "code" / name)] for name in ("render_preflight.py", "test_render.py")}
    verify("producer_source_identity", manifest["source_sha256"] == identity["source_sha256"] == source)
    input_before = {name: digest(name, check) for name in INPUT_SHA}
    verify("eight_original_inputs_match_frozen_SHA", input_before == INPUT_SHA)
    dev = read_json(DEV / "run.json")
    commit = read_json(DEV / "scenes" / SCENE / "commit.json")
    verify("root_development_train", dev["status"] == "completed" and dev["identity"]["partition"] == "development" and dev["identity"]["split"] == "train")
    verify("root_commit_chain", dev["scene_commit_sha256"][SCENE] == INPUT_SHA[str(DEV / "scenes" / SCENE / "commit.json")] and commit["status"] == "committed" and commit["scene"] == SCENE and commit["identity_sha256"] == dev["identity_sha256"] and commit["n_points"] == N)
    verify("query_commit_chain", commit["files"]["query.npz"] == INPUT_SHA[paths["query"]])
    for name in ("coord", "color"):
        bound = [v for k, v in dev["identity"]["query_input_sha256"].items() if Path(k).resolve() == Path(paths[name])]
        verify("root_binds_" + name, bound == [INPUT_SHA[paths[name]]])
    with np.load(paths["query"], allow_pickle=False) as archive:
        verify("query_four_member_schema", len(archive.files) == 4 and set(archive.files) == {"coord", "point_id", "prob", "feat"})
        query_coord, point_id = archive["coord"], archive["point_id"]
    coord = np.load(paths["coord"], allow_pickle=False)
    color = np.load(paths["color"], allow_pickle=False)
    verify("raw_coord_schema", coord.shape == (N, 3) and coord.dtype == np.float32 and np.isfinite(coord).all())
    verify("raw_color_schema", color.shape == (N, 3) and color.dtype == np.uint8)
    verify("raw_query_coordinates_bitwise", query_coord.shape == coord.shape and query_coord.dtype == coord.dtype and query_coord.tobytes() == coord.tobytes())
    verify("original_point_ids", point_id.shape == (N,) and point_id.dtype.kind in "iu" and np.array_equal(point_id, np.arange(N)))
    pose = np.loadtxt(paths["pose"], dtype=np.float64)
    verify("pose_schema", pose.shape == (4, 4) and np.isfinite(pose).all() and np.array_equal(pose[3], [0., 0., 0., 1.]))
    ortho = float(np.max(np.abs(pose[:3, :3].T @ pose[:3, :3] - np.eye(3))))
    det = float(np.linalg.det(pose[:3, :3]))
    verify("proper_rotation_without_repair", ortho <= 1e-4 and det > 0.)
    inverse = np.linalg.inv(pose)
    verify("saved_camera_matches_pose_inverse", np.array_equal(pose, np.asarray(camera["camera_to_world"])) and np.array_equal(inverse, np.asarray(camera["world_to_camera"])))
    intrinsics = np.array([[320., 0., 319.5], [0., 320., 239.5], [0., 0., 1.]], dtype=np.float64)
    verify("fixed_intrinsics_and_extent", np.array_equal(np.asarray(camera["K"]), intrinsics) and camera["width"] == W and camera["height"] == H and camera["horizontal_fov_degrees"] == 90. and camera["near_m"] == NEAR and camera["far_m"] is None)
    verify("no_camera_or_surface_changes", all(camera[k] is False for k in ("raw_axis_alignment", "pose_changed", "interpolation", "hole_filling")))
    with np.load(folder / "render_arrays.npz", allow_pickle=False) as archive:
        verify("render_exact_schema", len(archive.files) == 4 and set(archive.files) == {"rgb", "owner_id", "depth", "valid"})
        rgb, owner, depth, valid = (archive[k] for k in ("rgb", "owner_id", "depth", "valid"))
    verify("render_rgb_schema", rgb.shape == (H, W, 3) and rgb.dtype == np.uint8)
    verify("render_owner_schema", owner.shape == (H, W) and owner.dtype == np.int64)
    verify("render_depth_schema", depth.shape == (H, W) and depth.dtype == np.float64)
    verify("render_valid_schema", valid.shape == (H, W) and valid.dtype == bool)
    verify("valid_owner_depth_agree", np.array_equal(valid, owner >= 0) and np.array_equal(valid, np.isfinite(depth)))
    verify("invalid_fields", np.all(owner[~valid] == -1) and np.isposinf(depth[~valid]).all() and np.all(rgb[~valid] == 0))
    verify("valid_owner_range", np.all((owner[valid] >= 0) & (owner[valid] < N)))
    with Image.open(folder / "render.png") as image:
        verify("PNG_saved_RGB_exact", image.format == "PNG" and image.mode == "RGB" and image.size == (W, H) and np.array_equal(np.asarray(image), rgb))
    # Reconstruct each camera coordinate separately, preserving specified float64
    # addition order. No producer module, projected arrays, sort, or renderer call.
    raw = coord.astype(np.float64)
    cam = np.empty((N, 3), dtype=np.float64)
    for axis in range(3):
        cam[:, axis] = raw[:, 0] * inverse[axis, 0]
        cam[:, axis] += raw[:, 1] * inverse[axis, 1]
        cam[:, axis] += raw[:, 2] * inverse[axis, 2]
        cam[:, axis] += inverse[axis, 3]
    homogeneous = np.column_stack((raw, np.ones(N))) @ inverse.T
    verify("camera_transform_independent_matmul_check", np.allclose(cam, homogeneous[:, :3], atol=1e-12, rtol=1e-12))
    eligible = np.isfinite(cam).all(axis=1) & (cam[:, 2] >= NEAR)
    submitted = np.flatnonzero(eligible)
    u = 320. * cam[submitted, 0] / cam[submitted, 2] + 319.5
    v = 320. * cam[submitted, 1] / cam[submitted, 2] + 239.5
    inside = np.isfinite(u) & np.isfinite(v) & (u >= -.5) & (u < W - .5) & (v >= -.5) & (v < H - .5)
    submitted, u, v = submitted[inside], u[inside], v[inside]
    cx, cy = np.floor(u + .5).astype(np.int64), np.floor(v + .5).astype(np.int64)
    full_x = np.full(N, -100, dtype=np.int64); full_y = full_x.copy()
    full_x[submitted], full_y[submitted] = cx, cy
    submitted_flag = np.zeros(N, dtype=bool); submitted_flag[submitted] = True
    rows, cols = np.nonzero(valid); visible_ids = owner[valid]
    verify("owners_pass_near_and_continuous_bounds", submitted_flag[visible_ids].all())
    verify("owner_depth_exact", np.array_equal(depth[valid], cam[visible_ids, 2]))
    verify("owner_RGB_exact", np.array_equal(rgb[valid], color[visible_ids]))
    verify("owner_fixed_3x3_footprint", np.all((np.abs(cols - full_x[visible_ids]) <= 1) & (np.abs(rows - full_y[visible_ids]) <= 1)))
    # Vectorized candidate enumeration, two independent scatter reductions:
    # first min(z), then min(raw_id) only among candidates exactly at that z.
    offsets = np.array([(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)], dtype=np.int64)
    candidate_x, candidate_y = cx[:, None] + offsets[:, 0], cy[:, None] + offsets[:, 1]
    keep = (candidate_x >= 0) & (candidate_x < W) & (candidate_y >= 0) & (candidate_y < H)
    candidate_pixel = (candidate_y * W + candidate_x)[keep]
    candidate_id = np.broadcast_to(submitted[:, None], keep.shape)[keep]
    candidate_z = cam[candidate_id, 2]
    minimum = np.full(H * W, np.inf, dtype=np.float64)
    np.minimum.at(minimum, candidate_pixel, candidate_z)
    check()
    sentinel = np.iinfo(np.int64).max
    minimum_id = np.full(H * W, sentinel, dtype=np.int64)
    tied = candidate_z == minimum[candidate_pixel]
    np.minimum.at(minimum_id, candidate_pixel[tied], candidate_id[tied])
    minimum_id[minimum_id == sentinel] = -1
    verify("independent_min_depth_all_pixels", np.array_equal(depth.ravel(), minimum))
    verify("independent_min_id_all_pixels", np.array_equal(owner.ravel(), minimum_id))
    verify("independent_coverage_all_pixels", np.array_equal(valid.ravel(), np.isfinite(minimum)))
    count, unique = int(valid.sum()), int(len(np.unique(visible_ids)))
    verify("fixed_observed_counts", len(coord) == 237895 and count == 173507 and unique == 32845)
    statistics = dict(raw_points=N, finite_near_eligible_points=int(eligible.sum()), projected_centers_inside=int(len(submitted)),
        valid_pixels=count, valid_pixel_fraction=count / (H * W), hole_fraction=(H * W - count) / (H * W),
        unique_visible_points=unique, unique_visible_point_fraction=unique / N,
        depth_quantiles_m={str(q): float(np.quantile(depth[valid], q)) for q in (0., .01, .5, .99, 1.)})
    for name, value in statistics.items():
        verify("recomputed_statistic_" + name, manifest["statistics"][name] == value)
    output_after = {name: digest(folder / name, check) for name in LOCAL_COPY_SHA}
    input_after = {name: digest(name, check) for name in INPUT_SHA}
    verify("saved_files_unchanged", output_before == output_after == LOCAL_COPY_SHA)
    verify("original_inputs_unchanged", input_before == input_after == INPUT_SHA)
    return dict(status="completed", completed=True, audit_passed=True, scene=SCENE, frame_id=FRAME,
        checks_passed=len(checks), checks=checks, checked_valid_pixels=count, checked_total_pixels=H * W,
        submitted_3x3_candidates=int(len(candidate_id)), statistics=statistics,
        input_sha256_before=input_before, input_sha256_after=input_after,
        saved_sha256_before=output_before, saved_sha256_after=output_after,
        local_copy_sha256=LOCAL_COPY_SHA, local_copy_matches_remote=True,
        manifest_exact_four_artifacts=True, original_inputs_count=len(INPUT_SHA), saved_files_count=len(LOCAL_COPY_SHA),
        winner_reference="Independent candidate enumeration and two np.minimum.at reductions; exact float64 z then original ID; no sorting",
        query_members_loaded=["coord", "point_id"], GT_read=False, p0_read=False, prob_feat_loaded=False,
        renderer_imported=False, producer_source_read="SHA bytes only; not imported or re-reviewed", model_executed=False,
        image_redrawn=False, readability_reassessed=False, readability_owner="coordinator's prior single observation only",
        device="cpu", cpu_threads=4, gpu_used=False,
        interpretation="Saved mapping and point-splat winner correctness only; not proof of real unobstructed visibility or semantic effectiveness.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--wall-seconds", type=float, default=30.)
    args = parser.parse_args()
    if not (0 < args.wall_seconds <= 30.):
        raise ValueError("audit wall budget must be in (0,30]")
    folder, output = Path(args.result_dir).resolve(), Path(args.out_json).resolve()
    if output == folder or folder in output.parents or not output.parent.is_dir():
        raise ValueError("audit JSON must be outside saved render directory, in existing parent")
    started = time.monotonic()
    lock = threading.RLock()
    verified = threading.Event()
    report = dict(status="running", completed=False, audit_passed=False, wall_seconds=args.wall_seconds,
                  device="cpu", cpu_threads=4, gpu_used=False, GT_read=False, p0_read=False, prob_feat_loaded=False)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream)
    def check():
        if time.monotonic() - started >= args.wall_seconds:
            raise TimeoutError("independent audit exceeded fixed 30-second wall budget")
    def save():
        report["elapsed_seconds"] = time.monotonic() - started
        temp = output.with_name(output.name + ".tmp")
        with temp.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(temp, output)
    def expire():
        with lock:
            if verified.is_set():
                return
            try:
                report.update(status="budget_exhausted", completed=False, audit_passed=False)
                save()
            finally:
                os._exit(2)
    timer = threading.Timer(args.wall_seconds, expire)
    timer.daemon = True
    timer.start()
    try:
        script_before = digest(__file__, check)
        result = audit(folder, check)
        script_after = digest(__file__, check)
        if script_before != script_after:
            raise ValueError("audit script changed while running")
        with lock:
            check()
            report.update(result, verifier_sha256=script_before, verifier_unchanged=True)
            save()
            check()
            verified.set()
        print(json.dumps(dict(status=report["status"], checks=report["checks_passed"], elapsed_seconds=report["elapsed_seconds"], output=str(output))))
        return 0
    except Exception as error:
        with lock:
            report.update(status="budget_exhausted" if isinstance(error, TimeoutError) else "failed", completed=False,
                          audit_passed=False, error=type(error).__name__ + ": " + str(error))
            save()
        print(json.dumps(dict(status=report["status"], error=report["error"], output=str(output))))
        return 2 if isinstance(error, TimeoutError) else 1
    finally:
        timer.cancel()


if __name__ == "__main__":
    sys.exit(main())
