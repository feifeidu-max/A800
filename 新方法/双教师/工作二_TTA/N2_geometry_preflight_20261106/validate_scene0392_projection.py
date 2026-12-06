#!/usr/bin/env python3
"""CPU-only geometry preflight for the one authorized development scene.

Loads only xyz, raw point IDs, camera metadata, one RGB-D frame, and inert
mask-cache metadata. Does not load features/probabilities, GT, or any other
scene. Executes only the existing mapper class and scaling function via AST.
"""
import argparse
import ast
import codecs
import collections
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import resource
import signal
import struct
import sys
import time
import traceback
import zipfile

START = time.monotonic()
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
if hasattr(os, "sched_getaffinity"):
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))


def deadline(_sig, _frame):
    raise TimeoutError("175-second internal wall-clock limit")


signal.signal(signal.SIGALRM, deadline)
signal.alarm(175)

import numpy as np
from PIL import Image
import torch

torch.set_num_threads(4)
torch.set_num_interop_threads(1)

SCENE = "scene0392_00"
ROOT = Path("/duqifei/duqifei/fewshot/HOP3D")
BASE = Path("/chencen005/users/duqifei")
REPO = BASE / "open3dis_repo"
FRAME_ROOT = BASE / "open3dis_data/Scannet200_2D_2interval/train" / SCENE
PLY = BASE / "open3dis_data/Scannet200_3D/original_ply_files" / (SCENE + ".ply")
RAW_META = PLY.resolve().with_name(SCENE + ".txt")
SENS = PLY.resolve().with_name(SCENE + ".sens")
COORD = ROOT / "data/ScanNet200/train" / SCENE / "coord.npy"
QUERY_DIR = ROOT / "dual_teacher_v4/work2_selective_20261106/runs/dev/scenes" / SCENE
QUERY = QUERY_DIR / "query.npz"
MASKS = BASE / "open3dis_exp/train_isb_v1/mask2d" / (SCENE + ".pth")
MAPPER = REPO / "open3dis/src/mapper.py"
LOADER = REPO / "open3dis/dataset/scannet_loader.py"
GROUNDER = REPO / "util2d/grounded_sam.py"
PREPROCESS = ROOT / "pointcept/datasets/preprocessing/scannet/preprocess_scannet.py"
FIXED_READS = {str(p) for p in (
    PLY, RAW_META, COORD, QUERY, QUERY_DIR / "query.json", MASKS,
    MAPPER, LOADER, GROUNDER, PREPROCESS, FRAME_ROOT / "intrinsic.txt")}
READS = []
RESULT = {
    "scene": SCENE, "purpose": "point_identity_and_visibility_only",
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "status": "running", "checks": {}, "blockers": [],
    "data_boundary": {
        "query_arrays_allowlist": ["coord", "point_id"],
        "tensor_storage_loaded_from_mask_cache": False,
        "gt_loaded": False, "locked_or_val_loaded": False,
        "predictions_generated": False, "model_loaded": False,
    },
}


def open_data(path, mode="rb"):
    path = Path(path)
    name = str(path)
    frame_ok = (path.parent in {FRAME_ROOT / "pose", FRAME_ROOT / "depth", FRAME_ROOT / "color"}
                and path.suffix in {".txt", ".png", ".jpg"}
                and path.stem.isdigit())
    if name not in FIXED_READS and not frame_ok:
        raise ValueError("Read not in explicit scene/source allowlist: " + name)
    if mode != "rb":
        raise ValueError("Read-only handle required")
    READS.append(name)
    return path.open(mode)


def read_bytes(path):
    with open_data(path) as stream:
        return stream.read()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def array_id(a):
    a = np.ascontiguousarray(a)
    return {"shape": list(a.shape), "dtype": a.dtype.str,
            "sha256_array_bytes": digest(a.tobytes())}


def matrix_txt(path):
    return np.loadtxt(io.BytesIO(read_bytes(path)))


def stats(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"count": 0}
    return {"count": int(len(values)), "min": float(values.min()),
            "mean": float(values.mean()), "p50": float(np.quantile(values, .5)),
            "p95": float(np.quantile(values, .95)), "max": float(values.max())}


def compare_rows(a, b):
    if a.shape != b.shape:
        return {"shape_match": False, "a_shape": list(a.shape), "b_shape": list(b.shape)}
    delta = a.astype(np.float64) - b.astype(np.float64)
    equal = np.all(a == b, axis=1)
    return {"shape_match": True, "rows": len(a), "exact_equal": bool(equal.all()),
            "nonidentical_rows": int((~equal).sum()),
            "max_abs_per_axis_m": np.max(np.abs(delta), axis=0).tolist(),
            "euclidean_error_m": stats(np.linalg.norm(delta, axis=1))}


def read_ply_xyz():
    types = {"float": "<f4", "float32": "<f4", "double": "<f8",
             "uchar": "u1", "uint8": "u1", "int": "<i4"}
    with open_data(PLY) as stream:
        header, fields, n, current = [], [], None, None
        for _ in range(100):
            line = stream.readline().decode("ascii").strip()
            header.append(line)
            words = line.split()
            if words[:2] == ["format", "binary_little_endian"]:
                pass
            elif words and words[0] == "element":
                current = words[1]
                if current == "vertex":
                    n = int(words[2])
            elif words and words[0] == "property" and current == "vertex":
                if len(words) != 3 or words[1] not in types:
                    raise ValueError("Unexpected vertex schema")
                fields.append((words[2], types[words[1]]))
            if line == "end_header":
                break
        if "format binary_little_endian 1.0" not in header or n is None:
            raise ValueError("Unsupported PLY header")
        if [x[0] for x in fields] != ["x", "y", "z", "red", "green", "blue", "alpha"]:
            raise ValueError("PLY fields differ from inspected geometry-only schema")
        dtype = np.dtype(fields)
        raw = stream.read(n * dtype.itemsize)
        if len(raw) != n * dtype.itemsize:
            raise ValueError("Truncated PLY vertex data")
    verts = np.frombuffer(raw, dtype=dtype)
    xyz = np.column_stack([verts[k] for k in ("x", "y", "z")])
    return xyz, {"path": str(PLY), "resolved_path": str(PLY.resolve()),
                 "vertex_count": n, "header": header,
                 "vertex_records_sha256": digest(raw), "xyz": array_id(xyz)}


class TensorMeta:
    def __init__(self, shape, dtype):
        self.shape = tuple(shape)
        self.dtype = dtype


class MetadataOnlyUnpickler(pickle.Unpickler):
    def persistent_load(self, pid):
        return pid

    def find_class(self, module, name):
        if (module, name) == ("_codecs", "encode"):
            return codecs.encode
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if module == "torch" and name.endswith("Storage"):
            return name
        if module == "torch._utils" and name in ("_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_tensor_v3"):
            return lambda storage, offset, size, stride, *args: TensorMeta(size, storage[1])
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name in ("_reconstruct", "scalar"):
            return getattr(np.core.multiarray, name)
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        raise ValueError("Unapproved serialization symbol: " + module + "." + name)


def named_literal(tree, owner, target):
    target_ast = ast.parse(target, mode="eval").body
    array_ast = ast.parse("np.array", mode="eval").body
    for node in ast.walk(owner):
        if isinstance(node, ast.Assign):
            for item in node.targets:
                # Normalize assignment Store context for Python 3.8 compatibility.
                item_copy = ast.parse(target, mode="eval").body
                if isinstance(item, ast.Attribute):
                    same = (isinstance(target_ast, ast.Attribute) and item.attr == target_ast.attr
                            and ast.dump(item.value) == ast.dump(target_ast.value))
                elif isinstance(item, ast.Subscript):
                    same = (isinstance(target_ast, ast.Subscript)
                            and ast.dump(item.value) == ast.dump(target_ast.value)
                            and ast.dump(item.slice) == ast.dump(target_ast.slice))
                else:
                    same = ast.dump(item) == ast.dump(item_copy)
                if same:
                    value = node.value
                    if isinstance(value, ast.Call) and ast.dump(value.func) == ast.dump(array_ast):
                        value = value.args[0]
                    return ast.literal_eval(value)
    raise ValueError("Expected source assignment missing: " + target)


def main():
    source = {str(p): read_bytes(p) for p in (MAPPER, LOADER, GROUNDER, PREPROCESS)}
    RESULT["source_sha256"] = {p: digest(v) for p, v in source.items()}
    mapper_tree = ast.parse(source[str(MAPPER)])
    mapper_class = next(n for n in mapper_tree.body if isinstance(n, ast.ClassDef) and n.name == "PointCloudToImageMapper")
    loader_tree = ast.parse(source[str(LOADER)])
    reader_class = next(n for n in loader_tree.body if isinstance(n, ast.ClassDef) and n.name == "ScanNetReader")
    scale_fn = next(n for n in loader_tree.body if isinstance(n, ast.FunctionDef) and n.name == "scaling_mapping")
    kd_loader = np.asarray(named_literal(loader_tree, reader_class, 'frame[\'scannet_depth_intrinsic\']'), dtype=np.float64)
    global_k = np.asarray(named_literal(loader_tree, reader_class, "self.global_intrinsic"), dtype=np.float64)
    depth_scale = float(named_literal(loader_tree, reader_class, "self.depth_scale"))
    scope = {"np": np, "torch": torch}
    selected = ast.Module(body=[mapper_class, scale_fn], type_ignores=[])
    exec(compile(ast.fix_missing_locations(selected), "audited_mapper_nodes", "exec"), scope)
    mapper_type, scaling = scope["PointCloudToImageMapper"], scope["scaling_mapping"]
    RESULT["source_contract"] = {
        "executed_nodes": ["PointCloudToImageMapper.compute_mapping_torch (CPU tensors)", "scaling_mapping"],
        "source_imports_executed": False,
        "pose_direction": "camera_to_world; mapper explicitly takes its inverse",
        "pixel_axis": "mapping[:,0]=row(v), mapping[:,1]=column(u)",
        "depth_scale": depth_scale,
        "depth_K_from_loader": kd_loader.tolist(),
        "constructor_global_K_overridden_by_frame_K": global_k.tolist(),
        "rounding": "torch.round (ties-to-even); integer depth pixels, then resize and integer truncation",
        "occlusion": "torch path: abs(depth_m - camera_z_m) <= 0.1 m (absolute), no z-buffer",
        "numpy_path_not_used": "relative 0.1*depth plus rounded-z scatter_min; differs from torch path",
        "cache_generation_config_bound": False,
        "boundary_policy": "diagnostics at mapper default cut=0 and previously inspected repository example cut=10; neither inferred from GT or selected by score",
    }

    metadata_text = read_bytes(RAW_META)
    meta = dict(line.split(" = ", 1) for line in metadata_text.decode().splitlines() if " = " in line)
    axis = np.fromstring(meta["axisAlignment"], sep=" ").reshape(4, 4)
    kd = np.array([[float(meta["fx_depth"]), 0, float(meta["mx_depth"])],
                   [0, float(meta["fy_depth"]), float(meta["my_depth"])], [0, 0, 1]])
    kc = np.array([[float(meta["fx_color"]), 0, float(meta["mx_color"])],
                   [0, float(meta["fy_color"]), float(meta["my_color"])], [0, 0, 1]])
    kfile = matrix_txt(FRAME_ROOT / "intrinsic.txt")
    RESULT["calibration"] = {
        "metadata_path": str(RAW_META), "metadata_sha256": digest(metadata_text),
        "axis_alignment": axis.tolist(), "K_depth_metadata": kd.tolist(),
        "K_color_metadata": kc.tolist(), "intrinsic_txt": kfile.tolist(),
        "intrinsic_txt_matches_color_K": bool(np.allclose(kfile[:3, :3], kc, atol=1e-9, rtol=0)),
        "loader_depth_K_matches_metadata": bool(np.allclose(kd, kd_loader, atol=1e-9, rtol=0)),
        "color_to_depth_extrinsics_in_text_metadata": [k for k in meta if "extrinsic" in k.lower()],
        "known_raw_sens_path": str(SENS), "known_raw_sens_exists": SENS.is_file(),
    }
    if not RESULT["calibration"]["loader_depth_K_matches_metadata"]:
        raise ValueError("Loader depth intrinsics disagree with scene metadata")

    xyz, ply_record = read_ply_xyz()
    with open_data(COORD) as f:
        coord = np.load(f, allow_pickle=False)
    with open_data(QUERY) as f, zipfile.ZipFile(f) as archive:
        schema = archive.namelist()
        loaded = {}
        for key in ("coord", "point_id"):
            member = archive.read(key + ".npy")
            loaded[key] = np.load(io.BytesIO(member), allow_pickle=False)
            RESULT.setdefault("query_member_sha256", {})[key] = digest(member)
    RESULT["point_identity"] = {
        "ply": ply_record, "hop3d_coord_path": str(COORD),
        "hop3d_coord": array_id(coord), "query_path": str(QUERY),
        "query_archive_schema": schema, "query_arrays_actually_loaded": ["coord", "point_id"],
        "query_coord": array_id(loaded["coord"]), "query_point_id": array_id(loaded["point_id"]),
        "point_id_is_arange": bool(np.array_equal(loaded["point_id"], np.arange(len(xyz)))),
        "ply_vs_hop3d_all_rows": compare_rows(xyz, coord),
        "hop3d_vs_query_all_rows": compare_rows(coord, loaded["coord"]),
        "ply_vs_query_all_rows": compare_rows(xyz, loaded["coord"]),
    }
    identity = RESULT["point_identity"]
    identity_ok = (identity["point_id_is_arange"] and identity["ply_vs_hop3d_all_rows"].get("exact_equal", False)
                   and identity["hop3d_vs_query_all_rows"].get("exact_equal", False))
    RESULT["checks"]["exact_row_identity"] = identity_ok
    identity["axis_alignment_required"] = not identity_ok
    identity["preprocess_axis_alignment_block_is_commented_out"] = b"#     rot_matrix = info_dict['axisAlignment']" in source[str(PREPROCESS)]
    if not identity_ok:
        aligned = xyz.astype(np.float64) @ axis[:3, :3].T + axis[:3, 3]
        identity["metadata_axis_alignment_diagnostic"] = compare_rows(aligned, coord)
        raise ValueError("Raw point identity failed; metadata candidate reported, no automatic remapping")

    mask_blob = read_bytes(MASKS)
    with zipfile.ZipFile(io.BytesIO(mask_blob)) as z:
        key = next(k for k in z.namelist() if k.endswith("/data.pkl"))
        masks = MetadataOnlyUnpickler(io.BytesIO(z.read(key))).load()
    cache_ids = sorted(masks)
    RESULT["mask_cache"] = {"path": str(MASKS), "sha256": digest(mask_blob),
                            "frames": len(cache_ids), "masks": sum(len(v["masks"]) for v in masks.values()),
                            "frame_selection": "lexicographically first cached frame with nonempty masks, finite invertible pose, valid nonempty depth, RGB size matching masks; no GT or visibility ranking"}
    attempts = []
    for fid in cache_ids:
        row = {"frame_id": fid}
        attempts.append(row)
        if not fid.isdigit() or not masks[fid]["masks"]:
            row["rejected"] = "no masks or unsupported frame name"
            continue
        paths = {"pose": FRAME_ROOT / "pose" / (fid + ".txt"),
                 "depth": FRAME_ROOT / "depth" / (fid + ".png"),
                 "color": FRAME_ROOT / "color" / (fid + ".jpg")}
        if not all(p.is_file() for p in paths.values()):
            row["rejected"] = "missing geometry input"
            continue
        pose = matrix_txt(paths["pose"])
        if pose.shape != (4, 4) or not np.isfinite(pose).all() or abs(np.linalg.det(pose)) < 1e-8:
            row["rejected"] = "invalid pose"
            continue
        dep_bytes = read_bytes(paths["depth"])
        depth_raw = np.array(Image.open(io.BytesIO(dep_bytes)))
        color_bytes = read_bytes(paths["color"])
        color_image = Image.open(io.BytesIO(color_bytes))
        color_wh = color_image.size
        sizes = {tuple(m["size"]) for m in masks[fid]["masks"]}
        if not np.any(depth_raw > 0) or sizes != {(color_wh[1], color_wh[0])}:
            row["rejected"] = "empty depth or mask/RGB size mismatch"
            continue
        row["selected"] = True
        break
    else:
        raise ValueError("No valid cached frame; no projection attempted")
    RESULT["mask_cache"]["frame_selection_attempts"] = attempts
    h, w = depth_raw.shape
    hc, wc = color_wh[1], color_wh[0]
    if (w, h) != (int(meta["depthWidth"]), int(meta["depthHeight"])) or (wc, hc) != (int(meta["colorWidth"]), int(meta["colorHeight"])):
        raise ValueError("Image dimensions disagree with scene metadata")
    depth = depth_raw.astype(np.float64) / depth_scale
    RESULT["selected_frame"] = {
        "frame_id": fid, "paths": {k: str(v) for k, v in paths.items()},
        "input_sha256": {"pose": digest(read_bytes(paths["pose"])), "depth": digest(dep_bytes), "color": digest(color_bytes)},
        "depth_shape_hw": [h, w], "depth_storage_dtype": str(depth_raw.dtype),
        "depth_png_bit_depth": dep_bytes[24], "mask_shape_hw": [hc, wc],
        "positive_depth_fraction": float(np.mean(depth_raw > 0)),
        "pose_camera_to_world": pose.tolist(), "rotation_det": float(np.linalg.det(pose[:3, :3])),
        "rotation_orthogonality_max_abs": float(np.max(np.abs(pose[:3, :3].T @ pose[:3, :3] - np.eye(3)))),
    }

    sample_ids = np.linspace(0, len(xyz) - 1, min(20000, len(xyz)), dtype=np.int64)
    sample = xyz[sample_ids]
    tpose = torch.from_numpy(pose).float()
    world_to_camera = torch.linalg.inv(tpose)
    pts = torch.from_numpy(sample).float()
    homog = torch.cat([pts, torch.ones((len(pts), 1))], dim=1).T
    cam = (world_to_camera @ homog).T.numpy()
    zcam = cam[:, 2].astype(np.float64)
    uv = np.column_stack([cam[:, 0] * kd[0, 0] / cam[:, 2] + kd[0, 2],
                          cam[:, 1] * kd[1, 1] / cam[:, 2] + kd[1, 2]])
    reference_p = world_to_camera @ homog
    reference_p[0] = reference_p[0] * kd[0, 0] / reference_p[2] + kd[0, 2]
    reference_p[1] = reference_p[1] * kd[1, 1] / reference_p[2] + kd[1, 2]
    pixel = torch.round(reference_p).long().T.numpy()
    projections = {}
    for cut in (0, 10):
        mapper = mapper_type((w, h), cut_bound=cut, intrinsics=kd_loader)
        result = mapper.compute_mapping_torch(pose, pts, depth, intrinsic=kd_loader).numpy()
        inside = ((pixel[:, 0] >= cut) & (pixel[:, 0] < w-cut) &
                  (pixel[:, 1] >= cut) & (pixel[:, 1] < h-cut))
        observed = np.full(len(sample), np.nan)
        observed[inside] = depth[pixel[inside, 1], pixel[inside, 0]]
        residual = np.abs(observed - zcam)
        visible = inside & (residual <= float(mapper.vis_thres))
        strict_visible = visible & (zcam > 0) & (observed > 0)
        expected = np.zeros_like(result)
        expected[visible, 0] = pixel[visible, 1]
        expected[visible, 1] = pixel[visible, 0]
        expected[visible, 2] = 1
        exact = bool(np.array_equal(result, expected))
        projections[str(cut)] = {
            "cut_bound_pixels": cut, "absolute_depth_tolerance_m": float(mapper.vis_thres),
            "sample_count": len(sample), "inside_count": int(inside.sum()),
            "inside_fraction_of_sample": float(inside.mean()),
            "front_count": int((zcam > 0).sum()),
            "visible_count": int(visible.sum()), "visible_fraction_of_sample": float(visible.mean()),
            "visible_fraction_of_inside": float(visible.sum()/max(1, inside.sum())),
            "positive_depth_inside_count": int((inside & (observed > 0)).sum()),
            "source_visible_but_nonpositive_z_or_depth_count": int((visible & ~strict_visible).sum()),
            "source_vs_explicit_contract_exact": exact,
            "depth_residual_inside_m": stats(residual[inside]),
            "depth_residual_visible_m": stats(residual[visible]),
        }
        if not exact:
            raise ValueError("Source mapper differs from explicit contract")
        legacy = torch.from_numpy(result[:, :2].copy())
        legacy = scaling(legacy, h, w, hc, wc).numpy()
        expected_scaled = np.column_stack([(result[:, 0] * (hc/h)).astype(np.int64),
                                           (result[:, 1] * (wc/w)).astype(np.int64)])
        projections[str(cut)]["legacy_scale_exact_vs_numpy_truncation"] = bool(np.array_equal(legacy, expected_scaled))
        mapped_inside = ((legacy[:, 0] >= 0) & (legacy[:, 0] < hc) & (legacy[:, 1] >= 0) & (legacy[:, 1] < wc))
        projections[str(cut)]["visible_scaled_out_of_mask_bounds"] = int((visible & ~mapped_inside).sum())
        good = visible
        if good.any():
            # Reconstruct a measured depth pixel into the same world frame.
            measured_cam = np.column_stack([
                (pixel[good, 0] - kd[0, 2]) * observed[good] / kd[0, 0],
                (pixel[good, 1] - kd[1, 2]) * observed[good] / kd[1, 1], observed[good]])
            measured_world = measured_cam @ pose[:3, :3].T + pose[:3, 3]
            projections[str(cut)]["measured_depth_backproject_vs_ply_xyz_m"] = stats(np.linalg.norm(measured_world - sample[good], axis=1))
            camera_back = np.column_stack([measured_world, np.ones(len(measured_world))]) @ np.linalg.inv(pose).T
            roundtrip_uv = np.column_stack([camera_back[:, 0]*kd[0, 0]/camera_back[:, 2]+kd[0, 2],
                                           camera_back[:, 1]*kd[1, 1]/camera_back[:, 2]+kd[1, 2]])
            projections[str(cut)]["numeric_backprojection_roundtrip_pixel_error"] = stats(np.linalg.norm(roundtrip_uv - pixel[good, :2], axis=1))
            # This is only an algebraic countercheck, NOT an asserted RGB camera transform.
            conditional_rgb = np.column_stack([cam[good, 0]*kc[0, 0]/cam[good, 2]+kc[0, 2],
                                               cam[good, 1]*kc[1, 1]/cam[good, 2]+kc[1, 2]])
            projections[str(cut)]["legacy_vs_colocated_color_K_pixel_distance_CONDITIONAL_ONLY"] = stats(np.linalg.norm(legacy[good, ::-1] - conditional_rgb, axis=1))

    RESULT["projection"] = {"sample_rule": "20000 uniformly spaced raw row IDs, no label/mask/visibility-based sampling",
                            "sample_point_ids_sha256": digest(sample_ids.tobytes()), "by_cut_bound": projections}
    RESULT["rgb_mapping"] = {
        "historical_code_rule": "depth mapping row *= 968/480; col *= 1296/640; assignment truncates to integer",
        "row_scale": hc/h, "column_scale": wc/w,
        "shared_camera_intrinsic_ratio_xy_CONDITIONAL_ONLY": [kc[0, 0]/kd[0, 0], kc[1, 1]/kd[1, 1]],
        "shared_camera_offset_uv_CONDITIONAL_ONLY": [kc[0, 2]-kd[0, 2]*kc[0, 0]/kd[0, 0], kc[1, 2]-kd[1, 2]*kc[1, 1]/kd[1, 1]],
        "physical_rgb_depth_registration_proven": False,
        "explanation": "The loader implements image-size scaling, not a calibrated depth-to-color rigid transform. Intrinsic.txt is color K. Scene text has both K matrices but no color/depth extrinsics; known .sens is absent. Colocated-color calculation is an explicitly conditional diagnostic and is NOT used as replacement mapping.",
    }
    RESULT["checks"]["depth_projection_reproduced_on_cpu"] = all(x["source_vs_explicit_contract_exact"] for x in projections.values())
    RESULT["checks"]["positive_measured_depth_support_exists"] = all(x["visible_count"] > 0 for x in projections.values())
    RESULT["checks"]["legacy_mask_grid_mapping_reproduced"] = all(x["legacy_scale_exact_vs_numpy_truncation"] and x["visible_scaled_out_of_mask_bounds"] == 0 for x in projections.values())
    RESULT["blockers"] = [
        "The exact train cache-generation YAML is not bound; cut_bound=0/10 are disclosed diagnostics, not a recovered run configuration.",
        "Physical RGB-depth registration/extrinsics are unproven. Reproducing the legacy resize rule does not certify a calibrated point-to-RGB-mask association.",
    ]
    RESULT["status"] = "partial_pass_rgb_registration_blocked"
    RESULT["decision"] = {
        "raw_row_join_ready": True,
        "depth_view_visibility_ready_under_explicit_contract": True,
        "legacy_cached_grid_replay_ready_under_explicit_contract": True,
        "calibrated_rgb_mask_association_ready": False,
        "new_prediction_or_method_experiment_authorized_by_this_result": False,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out = Path(args.output)
    if out.exists():
        raise SystemExit("Refuse to overwrite existing result")
    exit_code = 0
    try:
        main()
    except Exception as exc:
        RESULT["status"] = "blocked_error"
        RESULT["error"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        exit_code = 2
    finally:
        signal.alarm(0)
        RESULT["data_files_and_sources_read"] = sorted(set(READS))
        RESULT["runtime"] = {
            "elapsed_seconds": time.monotonic() - START,
            "internal_wall_limit_seconds": 175, "external_wall_limit_seconds": 180,
            "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
            "thread_env": {k: os.environ[k] for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "CUDA_VISIBLE_DEVICES")},
            "torch_version": torch.__version__, "numpy_version": np.__version__,
            "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "exit_code": exit_code,
        }
        with out.open("x", encoding="utf-8") as f:
            json.dump(RESULT, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
        print(json.dumps({"status": RESULT["status"], "output": str(out), "script_sha256": RESULT["script_sha256"],
                          "elapsed_seconds": RESULT["runtime"]["elapsed_seconds"], "checks": RESULT["checks"],
                          "error": RESULT.get("error", {}).get("message")}, ensure_ascii=False))
    raise SystemExit(exit_code)
