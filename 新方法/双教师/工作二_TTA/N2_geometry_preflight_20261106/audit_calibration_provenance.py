#!/usr/bin/env python3
"""Read-only, bounded provenance supplement for scene0392_00 only.

No scene tensors, labels, predictions or new projection are loaded. New output
is an audit JSON. Paths called groundtruth/val below are stat-only producer
aliases for this TRAIN scene, never opened.
"""
import ast
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

START = time.monotonic()
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
if hasattr(os, "sched_getaffinity"):
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))

def stop(_s, _f):
    raise TimeoutError("175s provenance bound")
signal.signal(signal.SIGALRM, stop)
signal.alarm(175)

BASE = Path("/chencen005/users/duqifei")
REPO = BASE / "open3dis_repo"
ISB = REPO / "segmenter3d/ISBNet"
SCENE = "scene0392_00"
FRAMES = BASE / "open3dis_data/Scannet200_2D_2interval/train" / SCENE
UPSTREAM = BASE / "scannet_raw/frames_extract/scannet-frames" / SCENE
RAW = BASE / "scannet_raw/scannet-dataset" / SCENE
OUTDIR = Path(__file__).resolve().parent
READS = []

def sha(blob):
    return hashlib.sha256(blob).hexdigest()

def source(path, needles=()):
    blob = path.read_bytes()
    READS.append(str(path))
    lines = blob.decode("utf-8").splitlines()
    return {"path": str(path), "sha256": sha(blob),
            "selected_lines": [{"line": i, "text": t} for i, t in enumerate(lines, 1)
                               if any(s in t for s in needles)]}, lines

def file_identity(path):
    blob = path.read_bytes()
    READS.append(str(path))
    return {"path": str(path), "bytes": len(blob), "sha256": sha(blob)}

def matrix(path):
    blob = path.read_bytes()
    READS.append(str(path))
    return {"path": str(path), "sha256": sha(blob),
            "matrix": [[float(v) for v in line.split()] for line in blob.decode().splitlines() if line.strip()]}

result = {
    "scene": SCENE,
    "status": "rgb_registration_blocked",
    "script_sha256": sha(Path(__file__).read_bytes()),
    "scope": "same scene provenance; no calibration guessed; no new prediction/projection",
    "prior_result": file_identity(OUTDIR / "result_scene0392_00_attempt2.json"),
}
configs = []
for name, split_name in (("scannet200_train_shard0.yaml", "train_shard_00.txt"),
                         ("scannet200_5gpu_shard2.yaml", "train_shard_new_2.txt")):
    record, lines = source(REPO / "configs" / name,
                           ("split_path:", "datapath:", "original_ply:", "img_dim:",
                            "cut_num_pixel_boundary:", "img_interval:", "exp_name:",
                            "mask2d_output:", "save_dir:", "agnostic:"))
    split = REPO / "open3dis/dataset" / split_name
    blob = split.read_bytes()
    READS.append(str(split))
    rows = blob.decode().splitlines()
    record["scene_membership"] = {"split_path": str(split), "split_sha256": sha(blob),
                                  "matching_line": [i for i, s in enumerate(rows, 1) if s.strip() == SCENE]}
    assert record["scene_membership"]["matching_line"]
    assert any("cut_num_pixel_boundary: 10" in t for t in lines)
    configs.append(record)
result["train_configuration"] = {
    "matching_configs": configs,
    "common_projection_settings": {"depth_wh": [640, 480], "rgb_wh": [1296, 968],
                                   "cut_num_pixel_boundary": 10, "img_interval": 2},
    "configuration_contract_located": True,
    "exact_historical_invocation_and_hash_bound": False,
    "limitation": "Both scene-containing configs agree on projection; no immutable per-scene generation receipt was located.",
}

adapter, adapter_lines = source(BASE / "scannet_raw/prepare_2d_adapter.py",
                                ("Input layout", "os.link", "intrinsic.txt", "intrinsic_depth.txt",
                                 "intrinsic_color.txt", "No frame subsampling", "meta_txt ="))
result["rgbd_adapter"] = {
    "source": adapter,
    "scene_source": str(UPSTREAM), "scene_destination": str(FRAMES),
    "operation": "hardlink color/depth/pose, generate intrinsic matrices from scene text metadata",
    "performs_registration": False,
    "first_frame_identity": {},
}
for sub, ext in (("color", ".jpg"), ("depth", ".png"), ("pose", ".txt")):
    a, b = UPSTREAM / ("00000" + ext), FRAMES / sub / ("00000" + ext)
    result["rgbd_adapter"]["first_frame_identity"][sub] = {
        "source": file_identity(a), "destination": str(b),
        "same_inode_via_samefile": os.path.samefile(a, b),
        "source_link_count": a.stat().st_nlink,
    }
    assert os.path.samefile(a, b)

result["intrinsics"] = {
    "upstream_intrinsic": matrix(UPSTREAM / "intrinsic.txt"),
    "adapted_intrinsic": matrix(FRAMES / "intrinsic.txt"),
    "color": matrix(FRAMES / "intrinsic_color.txt"),
    "depth": matrix(FRAMES / "intrinsic_depth.txt"),
}
assert result["intrinsics"]["color"]["matrix"] == result["intrinsics"]["upstream_intrinsic"]["matrix"]
result["extrinsic_search"] = {
    "only_same_scene_directories_inspected": [str(UPSTREAM), str(FRAMES), str(RAW)],
    "extrinsic_files_present": [str(p) for parent in (UPSTREAM, FRAMES, RAW)
                                for p in parent.iterdir() if "extrinsic" in p.name.lower()],
    "original_sens_known_path": str(RAW / (SCENE + ".sens")),
    "original_sens_exists": (RAW / (SCENE + ".sens")).is_file(),
    "upstream_registration_documented": False,
    "identity_extrinsics_assumed": False,
}
result["external_source_review"] = [
    {"url": "https://raw.githubusercontent.com/ScanNet/ScanNet/master/SensReader/python/SensorData.py",
     "review_method": "official source read using WebFetch; not executed",
     "finding": "load reads four intrinsic/extrinsic matrices; color/depth export decodes with optional resize, no registration; export_intrinsics writes all four matrices. Does not establish calibration of this HF frame subset."},
    {"url": "https://huggingface.co/datasets/WHB139426/Scannet/raw/main/README.md",
     "review_method": "source dataset card read using WebFetch",
     "finding": "No stated RGB-D registration, relative extrinsics, or mapping of 300 exported frame IDs to original 2471 frames."},
]
result["source_download_command"], _ = source(BASE / "scannet_raw/hf_download/chain_frames.sh",
                                             ("scannet-frames.zip", "sha256sum"))
result["rgb_decision"] = {
    "depth_visibility_previous_result_valid": True,
    "cut10_now_supported_by_scene_containing_configs": True,
    "historical_size_scaling_implemented": True,
    "physical_rgb_depth_registration_proven": False,
    "new_rgb_projection_attempted": False,
    "stop_reason": "No verified same-scene relative extrinsics or upstream registered-image contract. Stop search; do not assume identity or select mapping by semantic performance.",
    "minimal_missing_assets": [
        "Exact scene0392_00 RGB-depth relative transform and its direction/reference-frame convention, with provenance binding it to the existing frame subset.",
        "Alternatively, the producer extraction/registration implementation plus calibration provenance showing exactly how these stored RGB/depth grids and poses relate.",
        "If acquiring original .sens, its calibration header is sufficient for initial geometry; the exported-to-original frame mapping or pose identity must also be established. Do not download the whole .sens for this audit.",
    ],
}

sources = {}
for name, path, needles in (
    ("ply_reader", ISB / "dataset/scannet200/utils.py", ("def read_plymesh", "plydata[\"vertex\"]")),
    ("preprocess", ISB / "dataset/scannet200/preprocess_scannet200.py", ("axisAlignment", "read_plymesh", "r_points", "pointcloud = np.append", "torch.save", "pointcloud[:, :3]")),
    ("test_transform", ISB / "isbnet/data/custom.py", ("def transform_test", "False, False, False", "valid_idxs = np.ones", "rotated_xyz =", "v2p_map", "voxelization_idx")),
    ("dataset_loader", ISB / "isbnet/data/scannet200.py", ("def load", "xyz, rgb", "spp_filename", "instance_label[")),
    ("model", ISB / "isbnet/model/isbnet.py", ("voxel_mask_features", "v2p_map.long()", "inst_conf_head", "torch.clamp(conf_logits", "scores_final = conf_logits", "saved_masks", "saved_confs", "rle_encode_gpu_batch(masks_final)", "spp_masks_final >=", "spp_object_conditions", "fg_conds =")),
    ("nms", ISB / "isbnet/model/model_utils.py", ("def matrix_nms", "label_specific", "label_matrix", "cate_scores_update", "def nms")),
    ("train_infer_config", ISB / "configs/scannet200/isbnet_scannet200_train_infer.yaml", ("x4_split:", "topk:", "data_root:", "prefix:", "training:", "sem2ins_classes:", "semantic_only:", "channels:")),
    ("superpoint_generator", BASE / "scannet_raw/gen_superpoints.py", ("native segments", "seg_file =", "seg_indices =", "torch.save")),
):
    sources[name], _ = source(path, needles)
model_text = (ISB / "isbnet/model/isbnet.py").read_text()
model_tree = ast.parse(model_text)
forward = next(n for n in ast.walk(model_tree) if isinstance(n, ast.FunctionDef) and n.name == "forward_test")
label_uses = [{"name": n.id, "line": n.lineno} for n in ast.walk(forward)
              if isinstance(n, ast.Name) and n.id in ("semantic_labels", "instance_labels")]
infer = BASE / "open3dis_data/Scannet200_3D/train_infer/groundtruth" / (SCENE + "_inst_nostuff.pth")
aliases = []
for folder in ("isbnet_clsagnostic_scannet200", "dc_feat_scannet200"):
    canonical = BASE / "open3dis_data/Scannet200_3D" / folder / (SCENE + ".pth")
    exported = REPO / "data/Scannet200/Scannet200_3D/val" / folder / (SCENE + ".pth")
    aliases.append({"canonical": str(canonical), "producer_export_alias": str(exported),
                    "samefile": os.path.samefile(canonical, exported) if canonical.exists() and exported.exists() else None,
                    "stat_only_no_content_read": True})
result["isb_schema_contract"] = {
    "sources": sources,
    "point_order_code_proof": [
        "PLY vertex records are read directly in stored order.",
        "axisAlignment and fixed test rotation change xyz but do not permute vertex rows.",
        "training=False transform preserves every input row; x4_split=False in train-infer config.",
        "Masks and mask_tower DC features index v2p_map to restore the original input row axis.",
        "Superpoint refinement uses spps along that same row axis; RLE then encodes this row axis.",
    ],
    "confidence_source": "inst_conf_head prediction -> clamp [0,1] -> predicted-category matrix NMS score decay -> conf; no query GT IoU input in this computation.",
    "dc32_source": "ISBNet backbone output -> mask_tower -> voxel_mask_features[v2p_map]; 32-channel mask features, not a second independent teacher relative to ISB proposals.",
    "strict_semantic_agnostic": False,
    "semantic_dependency": "Prediction-time background filtering and category-specific NMS use model-predicted semantic classes although saved mask files omit class labels.",
    "forward_test_label_name_uses": label_uses,
    "gt_boundary": "GT tensors can be loaded by historical dataset/evaluator. In inspected non-semantic-only model path they are copied to ret metadata, not used to compute exported masks/conf/DC. This audit did not open those tensors.",
    "historical_input_stat_only": {"path": str(infer), "exists": infer.exists(), "resolved": str(infer.resolve()), "opened": False},
    "export_alias_identity_stat_only": aliases,
    "code_level_row_order_contract": "supported",
    "full_cache_to_historical_run_checkpoint_input_hash_binding": "not established",
    "safe_conclusion": "Supports a 3D-only proposal-conflict hypothesis, conditional on remaining cache provenance binding; does not establish a calibrated multiview N2 pipeline.",
}
result["legal_alternative"] = {
    "route": "3D-only conflicting predicted proposals and source evidence under explicit original-row identity",
    "not_claimed": ["multiview N2", "strict semantic-free objectness", "DC32 independent from proposal generator"],
    "required_before_use": "Bind proposal cache to producer input/checkpoint/config; if checking input coordinates, use a geometry-only export/reader that never loads semantic/instance GT fields.",
}
result["data_files_and_sources_read"] = sorted(set(READS))
result["runtime"] = {"seconds": time.monotonic() - START, "cpu_affinity": sorted(os.sched_getaffinity(0)),
                     "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"], "gpu_used": False,
                     "gt_arrays_loaded": False, "locked_or_val_scene_content_loaded": False,
                     "new_scene_tensor_loaded": False}
signal.alarm(0)
out = OUTDIR / "calibration_provenance_and_isb_schema.json"
with out.open("x", encoding="utf-8") as f:
    json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
    f.write("\n")
print(json.dumps({"status": result["status"], "output": str(out), "script_sha256": result["script_sha256"],
                  "runtime_s": result["runtime"]["seconds"], "export_aliases": aliases}, ensure_ascii=False))
