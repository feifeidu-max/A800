#!/usr/bin/env python3
"""GPU pilot for a renderable B-star semantic classifier without raw RGB-D.

The server has ScanNet200 point clouds but no ScanNet RGB-D frames/poses.  This
pilot tests a constrained PLOVIS-style fallback before committing to it: for
fixed Open3DIS proposals, render six padded, object-only point-splat views from
the RGB point cloud and classify them with the already cached CLIP ViT-B/32.

Important protocol boundary:

* proposal selection is by Open3DIS confidence, mask area and deterministic
  scene sampling only;
* GT is consulted only after the render prediction is frozen, to describe the
  semantic change on masks that happen to match a GT instance at IoU >= 0.5;
* this is a B-star *semantic pilot*, never a train-target writer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import clip
import numpy as np
from PIL import Image
import torch

import audit_proposal_oracle_v4 as oracle


VIEW_SPECS = (
    (0, 1, 2, 1),  # xy, nearest high z
    (0, 1, 2, -1), # xy, nearest low z
    (0, 2, 1, 1),
    (0, 2, 1, -1),
    (1, 2, 0, 1),
    (1, 2, 0, -1),
)
PROMPT_TEMPLATES = (
    "a photo of a {}",
    "an indoor photo of a {}",
    "a point cloud rendering of a {}",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=tuple(oracle.PRED_ROOTS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preview-dir", type=Path, default=None)
    parser.add_argument("--mapping", type=Path, default=oracle.MAPPING_DEFAULT)
    parser.add_argument("--rpl", type=Path, default=oracle.RPL_DEFAULT)
    parser.add_argument("--data", type=Path, default=oracle.DATA_DEFAULT)
    parser.add_argument("--pred-root", type=Path, default=None)
    parser.add_argument("--sample-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20260821)
    parser.add_argument("--per-scene", type=int, default=10)
    parser.add_argument("--min-area", type=int, default=128)
    parser.add_argument("--min-conf", type=float, default=-float("inf"))
    parser.add_argument("--max-points", type=int, default=12000)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--padding", type=int, default=14)
    parser.add_argument("--splat-radius", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preview-count", type=int, default=12)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pilot_scene_ids(args: argparse.Namespace) -> List[str]:
    ids = sorted(path.stem for path in args.rpl.glob("*.npz"))
    if not ids:
        raise RuntimeError("No RPL val scenes found.")
    if args.sample_size < 1:
        raise ValueError("sample-size must be at least one.")
    rng = np.random.RandomState(args.seed)
    selected = rng.choice(len(ids), size=min(args.sample_size, len(ids)), replace=False)
    return [ids[i] for i in sorted(selected.tolist())]


def indices_from_sparse_mask(rle: Mapping[str, object]) -> np.ndarray:
    starts, lengths = oracle.rle_positive_runs(rle)
    if not lengths.sum():
        return np.empty(0, dtype=np.int64)
    return np.concatenate([
        np.arange(start, start + length, dtype=np.int64)
        for start, length in zip(starts.tolist(), lengths.tolist())
        if length
    ])


def deterministic_downsample(indices: np.ndarray, max_points: int) -> np.ndarray:
    if len(indices) <= max_points:
        return indices
    # Evenly spaced selection preserves the rendered geometry without GT or RNG.
    positions = np.linspace(0, len(indices) - 1, num=max_points, dtype=np.int64)
    return indices[positions]


def render_view(
    points: np.ndarray,
    colors: np.ndarray,
    spec: Tuple[int, int, int, int],
    image_size: int,
    padding: int,
    splat_radius: int,
) -> Image.Image:
    """Render one square padded orthographic RGB point-splat crop."""
    axis_u, axis_v, depth_axis, direction = spec
    canvas = np.full((image_size, image_size, 3), 242, dtype=np.uint8)
    if len(points) == 0:
        return Image.fromarray(canvas, mode="RGB")
    uv = points[:, [axis_u, axis_v]].astype(np.float32, copy=False)
    low = uv.min(axis=0)
    span = np.maximum(uv.max(axis=0) - low, 1e-6)
    usable = max(image_size - 2 * padding - 1, 1)
    scale = usable / float(span.max())
    xy = np.rint((uv - low) * scale + padding).astype(np.int64)
    xy = np.clip(xy, 0, image_size - 1)
    depth = points[:, depth_axis]
    # Draw far-to-near so a nearer point owns an overlapping pixel.
    order = np.argsort(depth * direction)
    radius = max(int(splat_radius), 0)
    for point_id in order.tolist():
        x, y = xy[point_id]
        x0, x1 = max(x - radius, 0), min(x + radius + 1, image_size)
        y0, y1 = max(y - radius, 0), min(y + radius + 1, image_size)
        canvas[y0:y1, x0:x1] = colors[point_id]
    return Image.fromarray(canvas, mode="RGB")


def render_multiview(
    coord: np.ndarray, color: np.ndarray, indices: np.ndarray, args: argparse.Namespace
) -> List[Image.Image]:
    indices = deterministic_downsample(indices, args.max_points)
    points = coord[indices]
    colors = color[indices]
    return [
        render_view(points, colors, spec, args.image_size, args.padding, args.splat_radius)
        for spec in VIEW_SPECS
    ]


def make_text_features(
    model: torch.nn.Module, class_ids: Sequence[int], device: torch.device
) -> torch.Tensor:
    prompts = [template.format(oracle.GFS57[class_id]) for class_id in class_ids for template in PROMPT_TEMPLATES]
    tokens = clip.tokenize(prompts).to(device)
    with torch.no_grad():
        text = model.encode_text(tokens)
    text = text / text.norm(dim=-1, keepdim=True)
    text = text.reshape(len(class_ids), len(PROMPT_TEMPLATES), -1).mean(dim=1)
    return text / text.norm(dim=-1, keepdim=True)


def encode_views(
    model: torch.nn.Module,
    preprocess,
    views: Sequence[Image.Image],
    text_features: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    scores: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(views), batch_size):
            batch = torch.stack([preprocess(image) for image in views[start:start + batch_size]]).to(device)
            features = model.encode_image(batch)
            features = features / features.norm(dim=-1, keepdim=True)
            scores.append((features @ text_features.T).float().cpu())
    return torch.cat(scores, dim=0).mean(dim=0).numpy()


def best_gt_match(
    rle: Mapping[str, object], instance: np.ndarray,
    gt_meta: Mapping[int, Mapping[str, int]],
) -> Tuple[float, int]:
    area, intersections = oracle.intersections_with_instances(rle, instance, set(gt_meta))
    best_iou, best_id = 0.0, -1
    for instance_id, intersection in intersections.items():
        union = area + int(gt_meta[instance_id]["area"]) - intersection
        iou = intersection / max(union, 1)
        if iou > best_iou:
            best_iou, best_id = iou, instance_id
    return best_iou, best_id


def select_scene_proposals(
    pred: Mapping[str, object], fc_to_gfs: Mapping[int, int], args: argparse.Namespace
) -> List[Tuple[int, int, float, int]]:
    conf = np.asarray(pred["conf"].detach().cpu(), dtype=np.float32)
    fc = np.asarray(pred["final_class"].detach().cpu(), dtype=np.int64)
    candidates = []
    for index, (score, final_class, rle) in enumerate(zip(conf.tolist(), fc.tolist(), pred["ins"])):
        gfs_id = fc_to_gfs.get(int(final_class), -1)
        area = oracle.rle_area(rle)
        if gfs_id >= 0 and score >= args.min_conf and area >= args.min_area:
            candidates.append((index, gfs_id, float(score), area))
    # Purely deployment-available sort: confidence, then mask size, then stable ID.
    candidates.sort(key=lambda row: (-row[2], -row[3], row[0]))
    return candidates[: args.per_scene]


def compose_preview(views: Sequence[Image.Image]) -> Image.Image:
    width, height = views[0].size
    canvas = Image.new("RGB", (width * 3, height * 2), (255, 255, 255))
    for index, image in enumerate(views):
        canvas.paste(image, ((index % 3) * width, (index // 3) * height))
    return canvas


def main() -> None:
    args = parse_args()
    oracle.self_test()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    device = torch.device(args.device)
    fc_to_gfs = oracle.load_fc_to_gfs(args.mapping)
    class_ids = sorted(set(fc_to_gfs.values()))
    scenes = pilot_scene_ids(args)
    pred_root = args.pred_root or oracle.PRED_ROOTS[args.variant]
    model, preprocess = clip.load("ViT-B/32", device=device, download_root="/duqifei/duqifei/.cache/clip")
    model.eval()
    text_features = make_text_features(model, class_ids, device)
    records: List[Dict[str, object]] = []
    preview_written = 0
    if args.preview_dir is not None:
        args.preview_dir.mkdir(parents=True, exist_ok=True)

    for scene_no, scene_id in enumerate(scenes, start=1):
        data_path = args.data / scene_id
        pred_path = pred_root / f"{scene_id}.pth"
        rpl_path = args.rpl / f"{scene_id}.npz"
        if not (data_path.exists() and pred_path.exists() and rpl_path.exists()):
            raise FileNotFoundError(f"{scene_id}: missing point cloud, prediction, or RPL evidence.")
        coord = np.load(data_path / "coord.npy", mmap_mode="r")
        color = np.load(data_path / "color.npy", mmap_mode="r")
        instance = np.load(data_path / "instance.npy", mmap_mode="r")
        gfs_gt, _ = oracle.gfs_gt_by_point(rpl_path, len(coord))
        gt_meta = oracle.build_gt_instances(instance, gfs_gt, set(class_ids))
        pred = torch.load(pred_path, map_location="cpu", weights_only=False)
        oracle.validate_prediction(pred, scene_id, len(coord))
        selected = select_scene_proposals(pred, fc_to_gfs, args)
        for pred_index, current_gfs, score, area in selected:
            rle = pred["ins"][pred_index]
            indices = indices_from_sparse_mask(rle)
            views = render_multiview(coord, color, indices, args)
            clip_scores = encode_views(model, preprocess, views, text_features, args.batch_size, device)
            rank = np.argsort(-clip_scores)
            render_gfs = int(class_ids[int(rank[0])])
            top1, top2 = float(clip_scores[rank[0]]), float(clip_scores[rank[1]]) if len(rank) > 1 else float("nan")
            best_iou, best_id = best_gt_match(rle, instance, gt_meta)
            gt_gfs = int(gt_meta[best_id]["gfs_id"]) if best_id >= 0 else -1
            record = {
                "scene_id": scene_id,
                "prediction_index": int(pred_index),
                "open3dis_conf": round(score, 6),
                "mask_area": int(area),
                "current_gfs_id": int(current_gfs),
                "current_name": oracle.GFS57[current_gfs],
                "render_gfs_id": render_gfs,
                "render_name": oracle.GFS57[render_gfs],
                "render_top1_similarity": round(top1, 6),
                "render_margin": round(top1 - top2, 6),
                "proposal_iou_to_gt_posthoc": round(best_iou, 6),
                "gt_gfs_id_posthoc": gt_gfs,
                "gt_name_posthoc": oracle.GFS57[gt_gfs] if gt_gfs >= 0 else None,
                "current_correct_posthoc_iou050": bool(best_iou >= 0.5 and current_gfs == gt_gfs),
                "render_correct_posthoc_iou050": bool(best_iou >= 0.5 and render_gfs == gt_gfs),
            }
            records.append(record)
            if args.preview_dir is not None and preview_written < args.preview_count:
                preview_name = f"{preview_written:03d}_{scene_id}_p{pred_index:03d}_{record['current_name']}_to_{record['render_name']}.png"
                compose_preview(views).save(args.preview_dir / preview_name)
                preview_written += 1
        print(f"processed {scene_no}/{len(scenes)} scenes; selected={len(records)}", flush=True)

    matched = [row for row in records if float(row["proposal_iou_to_gt_posthoc"]) >= 0.5]
    current_acc = sum(bool(row["current_correct_posthoc_iou050"]) for row in matched) / max(len(matched), 1)
    render_acc = sum(bool(row["render_correct_posthoc_iou050"]) for row in matched) / max(len(matched), 1)
    switched = [row for row in matched if row["current_gfs_id"] != row["render_gfs_id"]]
    result = {
        "pilot_version": "point_splat_clip_v4",
        "variant": args.variant,
        "split": "val_only_descriptive",
        "selection_rule": "top Open3DIS confidence, then area, from static-mapped labels; GT excluded",
        "renderer": "six orthographic padded object-only RGB point-splat views",
        "semantic_model": "OpenAI CLIP ViT-B/32 (already cached on server)",
        "class_ids": class_ids,
        "class_names": [oracle.GFS57[class_id] for class_id in class_ids],
        "num_scenes": len(scenes),
        "scene_manifest_sha256": hashlib.sha256("\n".join(scenes).encode("utf-8")).hexdigest(),
        "rng_seed": args.seed,
        "per_scene": args.per_scene,
        "min_area": args.min_area,
        "min_conf": args.min_conf,
        "num_selected_predictions": len(records),
        "num_posthoc_matched_iou050": len(matched),
        "current_open3dis_top1_accuracy_on_matched": round(current_acc, 6),
        "point_splat_clip_top1_accuracy_on_matched": round(render_acc, 6),
        "accuracy_delta_render_minus_current": round(render_acc - current_acc, 6),
        "prediction_switch_rate_on_matched": round(len(switched) / max(len(matched), 1), 6),
        "preview_count": preview_written,
        "script_sha256": sha256_file(Path(__file__)),
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "variant", "num_scenes", "num_selected_predictions", "num_posthoc_matched_iou050",
        "current_open3dis_top1_accuracy_on_matched", "point_splat_clip_top1_accuracy_on_matched",
        "accuracy_delta_render_minus_current", "prediction_switch_rate_on_matched",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
