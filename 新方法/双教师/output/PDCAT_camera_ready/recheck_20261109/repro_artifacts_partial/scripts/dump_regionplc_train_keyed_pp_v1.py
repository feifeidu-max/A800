#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dump r-specific RegionPLC keyed evidence for TRAIN scenes (F2 Step 2b).

This tool reproduces, exactly, the PS/AI semantics of
``GFS_VL_Trainer.target_calibrate`` in the HOP3D repository (the same code path
the F2 student uses for its dynamic completion at training time), but runs it
once per scene over the train split with a deterministic voxel selection and
writes per-scene npz records in ORIGINAL vertex order:

    scene_id, point_index, raw_pred, ps_pred, orig_ai,
    vlm_top1_prob, vlm_margin

Label space: HOP3D class head is basefirst (CLASS_LABELS_BASE = 0..11,
registered novel prototypes = 12..56), therefore ``raw_pred``/``ps_pred``/
``orig_ai`` are basefirst IDs.  Downstream consumers must declare
``--region-label-space basefirst`` when building F2 targets.

No GT is required beyond the native BASE mapping of ``segment200`` (which the
training-time target also sees); no validation scenes are touched.

Usage:
  python dump_regionplc_train_keyed_v1.py \
      --config-file <formal phase2 config> \
      --dump-regis regis1 --out-dir /chencen005/.../regionplc_train_evidence/v1/regis1 \
      [--scene-limit 5] [--voxel-cap 260000]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gfs_class_space_pp import NUM_BASE, TOP100_2BF

REPO_HINT = "/duqifei/duqifei/fewshot/HOP3D"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fnv_hash(arr: np.ndarray) -> np.ndarray:
    """FNV64-1A over uint64 rows (identical to pointcept GridSample)."""
    assert arr.ndim == 2
    arr = arr.copy().astype(np.uint64, copy=False)
    hashed = np.uint64(14695981039346656037) * np.ones(arr.shape[0], dtype=np.uint64)
    for j in range(arr.shape[1]):
        hashed *= np.uint64(1099511628211)
        hashed ^= arr[:, j]
    return hashed


def deterministic_voxel_pick(coord: np.ndarray, grid_size: float, seed: int):
    """GridSample(mode='train') with a fixed per-scene RNG; returns kept indices."""
    scaled = coord / np.float64(grid_size)
    grid = np.floor(scaled).astype(int)
    grid -= grid.min(0)
    key = fnv_hash(grid.astype(np.uint64))
    order = np.argsort(key)
    key_sorted = key[order]
    unique_keys, inverse, counts = np.unique(key_sorted, return_inverse=True, return_counts=True)
    rng = np.random.RandomState(seed & 0x7FFFFFFF)
    picks = np.cumsum(np.insert(counts, 0, 0)[:-1]) + (rng.randint(0, counts.max(), counts.size) % counts)
    idx_unique = order[picks]
    # grid_coord for the kept points, and voxel min for reconstruction parity
    grid_kept = grid[idx_unique]
    return idx_unique.astype(np.int64), grid_kept.astype(np.int32)


def sphere_subset_centers(coord: np.ndarray, cap: int, seed: int):
    """Deterministic sphere-crop centers so every selected voxel fits in RAM/GPU.

    We approximate training-time SphereCrop(point_max=cap): choose centers by
    farthest-point sampling on a coarse voxel grid until each kept point lies
    within `radius` of some center.
    """
    n = coord.shape[0]
    if n <= cap:
        return [(coord.mean(0), float("inf"))]
    rng = np.random.RandomState((seed ^ 0x5EED) & 0x7FFFFFFF)
    # radius so that a sphere holds ~cap points on average
    vol_per_pt = np.prod(coord.max(0) - coord.min(0) + 1e-6) / max(n, 1)
    radius = float((3.0 * cap * vol_per_pt / (4.0 * np.pi)) ** (1.0 / 3.0))
    centers = [coord[rng.randint(n)]]
    d2 = ((coord - centers[0][None]) ** 2).sum(1)
    while True:
        nxt = int(np.argmax(d2))
        if d2[nxt] <= (radius * 2.0) ** 2:  # coverage good enough
            break
        centers.append(coord[nxt])
        d2 = np.minimum(d2, ((coord - coord[nxt][None]) ** 2).sum(1))
        if len(centers) >= 64:
            break
    return [(c, radius) for c in centers]


def build_base_segment(segment200: np.ndarray, class_labels_200, base_names):
    """Replicate ScanNet200Dataset_BASETrain.lookup_array semantics."""
    name2base = {n: i for i, n in enumerate(base_names)}
    lookup = np.full(len(class_labels_200), -1, dtype=np.int32)
    for i, n in enumerate(class_labels_200):
        if n in name2base:
            lookup[i] = name2base[n]
    seg = segment200.reshape(-1).astype(np.int64)
    out = np.full(seg.shape, -1, dtype=np.int32)
    valid = (seg >= 0) & (seg < len(class_labels_200))
    out[valid] = lookup[seg[valid]]
    return out


def build_base_segment_pp(segment100: np.ndarray) -> np.ndarray:
    """pp: top100 id -> basefirst id for BASE classes only (0..11), else -1."""
    seg = segment100.reshape(-1).astype(np.int64)
    out = np.full(seg.shape, -1, dtype=np.int32)
    valid = (seg >= 0) & (seg < len(TOP100_2BF))
    bf = TOP100_2BF[seg[valid]]
    out[valid] = np.where(bf < NUM_BASE, bf, -1).astype(np.int32)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config-file", required=True)
    ap.add_argument("--dump-regis", required=True, choices=("regis1", "regis2", "regis3", "regis4", "regis5"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--scene-limit", type=int, default=0, help="0 = all train scenes")
    ap.add_argument("--voxel-cap", type=int, default=300000)
    ap.add_argument("--grid-size", type=float, default=0.02)
    ap.add_argument("--start", type=int, default=0, help="scene index to start from (shard)")
    ap.add_argument("--stop", type=int, default=0, help="scene index to stop before (0 = no bound)")
    args = ap.parse_args()

    repo = Path(REPO_HINT)
    sys.path.insert(0, str(repo))
    os_cwd = repo
    import os

    os.chdir(os_cwd)

    from pointcept.utils.config import Config
    from pointcept.engines.defaults import default_setup

    cfg = Config.fromfile(args.config_file)
    # constrain to one registration for prototype extraction
    cfg.regis_train_list = [args.dump_regis]
    cfg.save_path = str(Path(args.out_dir) / "_trainer_tmp")
    Path(cfg.save_path).mkdir(parents=True, exist_ok=True)
    # tools/train.py normally injects per-gpu fields via default_setup.
    cfg = default_setup(cfg)

    from pointcept.engines.train import GFS_VL_Trainer

    log("building trainer (student model + frozen VLM) ...")
    trainer = GFS_VL_Trainer(cfg)
    trainer.VLM_3D.eval()

    # ---- per-regis novel prototypes (identical to training-time extraction) ----
    regis_cfg = getattr(cfg.data, args.dump_regis)
    from pointcept.datasets.builder import build_dataset
    from pointcept.datasets.utils import collate_fn

    regis_data = build_dataset(regis_cfg)
    regis_loader = torch.utils.data.DataLoader(
        regis_data, batch_size=1, shuffle=False, num_workers=2,
        pin_memory=True, sampler=None, collate_fn=collate_fn,
    )
    log(f"extracting vlm_novel_proto for {args.dump_regis} ...")
    vlm_novel_proto = trainer.extract_3d_vlm_proto(regis_loader)

    num_bases = int(cfg.data.num_bases)
    num_total = int(cfg.data.num_base_novels)
    ps_thresh = float(cfg.ps_thresh)
    ai_thresh = float(cfg.ai_thresh)
    enable_ai = bool(getattr(cfg, "enable_ai", True))
    log(f"ps_thresh={ps_thresh} ai_thresh={ai_thresh} enable_ai={enable_ai}")

    # ---- class names for base mapping ----
    from pointcept.datasets.preprocessing.scannet.meta_data.scannet200_constants import (
        CLASS_LABELS_200,
        CLASS_LABELS_BASE,
    )

    data_root = Path(cfg.data_root)
    train_root = data_root / "train"
    scenes = sorted(p.name for p in train_root.iterdir() if p.is_dir())
    if args.stop and args.stop > args.start:
        scenes = scenes[args.start : args.stop]
    if args.scene_limit and args.scene_limit > 0:
        scenes = scenes[: args.scene_limit]
    log(f"scenes to dump: {len(scenes)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = "cuda"
    done_rows = []
    for si, sc in enumerate(scenes):
        out_path = out_dir / f"{sc}.npz"
        if out_path.exists():
            continue
        coord = np.load(train_root / sc / "coord.npy").astype(np.float32)
        color = np.load(train_root / sc / "color.npy").astype(np.float32)
        normal = np.load(train_root / sc / "normal.npy").astype(np.float32) if (train_root / sc / "normal.npy").exists() else np.zeros_like(coord)
        segment100 = np.load(train_root / sc / "segment.npy")
        segment_bf = build_base_segment_pp(segment100)

        # CenterShift(apply_z=True) then NormalizeColor — matching transform order
        shift = coord.min(0)
        coord = coord - shift
        color_in = color / 127.5 - 1.0  # NormalizeColor → [-1,1] (pointcept)

        seed = int(hashlib.sha256(sc.encode()).hexdigest()[:8], 16)
        idx_all, _grid = deterministic_voxel_pick(coord, args.grid_size, seed)
        chunks = sphere_subset_centers(coord[idx_all], args.voxel_cap, seed)

        n_full = coord.shape[0]
        raw_pred = np.full(idx_all.shape, -1, dtype=np.int32)
        ps_pred = np.full(idx_all.shape, -1, dtype=np.int32)
        orig_ai = np.full(idx_all.shape, -1, dtype=np.int32)
        top1_prob = np.zeros(idx_all.shape, dtype=np.float32)
        top1_margin = np.zeros(idx_all.shape, dtype=np.float32)

        try:
            for center, radius in chunks:
                sel_local = np.ones(idx_all.shape[0], dtype=bool)
                if np.isfinite(radius):
                    d2 = ((coord[idx_all] - center[None]) ** 2).sum(1)
                    sel_local = d2 <= max(radius, 30.0) ** 2
                    if sel_local.sum() < 1024:
                        sel_local = np.ones(idx_all.shape[0], dtype=bool)
                sub_idx = idx_all[sel_local]
                xyz = torch.from_numpy(coord[sub_idx]).float().to(dev)
                rgbt = torch.from_numpy(color_in[sub_idx]).float().to(dev)
                # Delegate to the exact training-time input builder so voxel
                # scale, spatial_shape, batch_idxs/offsets all match.
                input_dict_vlm = {
                    "coord": xyz,
                    "color": rgbt,
                    "offset": [int(xyz.shape[0])],
                    "segment": torch.from_numpy(segment_bf[sub_idx]).long(),
                }
                data_dict = trainer.construct_3D_vlm_input(input_dict_vlm)

                with torch.no_grad():
                    ret = trainer.VLM_3D(data_dict)
                if si == 0 and center is chunks[0][0]:
                    log(f"VLM output keys: {sorted(ret.keys())}")
                # Different PLA forks expose either seg_logits or seg_scores;
                # both feed a plain softmax for confidence/margin.
                if "seg_logits" in ret:
                    logits = ret["seg_logits"].float()
                elif "seg_scores" in ret:
                    logits = ret["seg_scores"].float()
                else:
                    raise KeyError(
                        f"VLM output exposes neither seg_logits nor seg_scores: {sorted(ret.keys())}"
                    )
                preds = ret["seg_preds"].long()
                feats_out = ret["all_feats"].float()

                # ---- PS (exact replica) ----
                pred_cloud = preds.clone()
                for class_id in pred_cloud.unique():
                    cid = int(class_id)
                    if cid < num_bases:
                        pred_cloud[pred_cloud == cid] = -1
                    else:
                        proto = feats_out[preds == cid].mean(0)
                        sim = torch.cosine_similarity(proto, vlm_novel_proto[cid - num_bases], dim=0)
                        if sim < ps_thresh:
                            pred_cloud[pred_cloud == cid] = -1

                # ---- AI (exact replica) ----
                label = torch.from_numpy(segment_bf[sub_idx]).long().to(dev)
                bg_mask = label == -1
                refined = pred_cloud.clone()
                if enable_ai:
                    bg_pred = pred_cloud[bg_mask]
                    bg_feat = feats_out[bg_mask]
                    current_protos = {}
                    for class_id in bg_pred.unique():
                        cid = int(class_id)
                        if cid < 0:
                            continue
                        current_protos[cid] = bg_feat[bg_pred == cid].mean(0)
                    ups, uids = [], []
                    for cid in range(num_bases, num_total):
                        if cid in current_protos:
                            ups.append(current_protos[cid])
                        else:
                            ups.append(vlm_novel_proto[cid - num_bases])
                        uids.append(cid)
                    ups = torch.stack(ups)
                    mask_neg = (pred_cloud == -1) & (label == -1)
                    feat_neg = feats_out[mask_neg]
                    sims = torch.cosine_similarity(feat_neg[:, None, :], ups[None, :, :], dim=-1)
                    max_sim, max_cls = sims.max(1)
                    tmp = refined.clone()
                    tmp[mask_neg] = torch.where(
                        max_sim >= ai_thresh,
                        torch.tensor(uids, device=dev)[max_cls],
                        torch.tensor(-1, device=dev),
                    )
                    refined = tmp

                probs = torch.softmax(logits, dim=1)
                tv, _ = torch.topk(probs, k=min(2, probs.shape[1]), dim=1)
                margin = tv[:, 0] - (tv[:, 1] if probs.shape[1] > 1 else torch.zeros_like(tv[:, 0]))

                raw_pred[sel_local] = preds.cpu().numpy().astype(np.int32)
                ps_pred[sel_local] = pred_cloud.cpu().numpy().astype(np.int32)
                orig_ai[sel_local] = refined.cpu().numpy().astype(np.int32)
                top1_prob[sel_local] = probs[:, 0].cpu().numpy().astype(np.float32)
                top1_margin[sel_local] = margin.cpu().numpy().astype(np.float32)
        except torch.cuda.OutOfMemoryError:
            log(f"OOM on {sc}; skipping (record failure)")
            done_rows.append(dict(scene=sc, status="oom"))
            torch.cuda.empty_cache()
            continue

        keep = orig_ai >= 0
        rec_keep = keep | (raw_pred >= 0)
        np.savez_compressed(
            out_path,
            scene_id=np.array(sc),
            point_index=idx_all[rec_keep].astype(np.int64),
            raw_pred=raw_pred[rec_keep],
            ps_pred=ps_pred[rec_keep],
            orig_ai=orig_ai[rec_keep],
            vlm_top1_prob=top1_prob[rec_keep],
            vlm_margin=top1_margin[rec_keep],
            n_vertices=np.array(n_full, dtype=np.int64),
            region_label_space=np.array("basefirst"),
        )
        done_rows.append(dict(scene=sc, status="ok", dumped=int(rec_keep.sum()), vertices=n_full))
        if (si + 1) % 25 == 0 or si + 1 == len(scenes):
            log(f"progress {si+1}/{len(scenes)} last={sc} dumped={int(rec_keep.sum())}")

    manifest = dict(
        schema="dualteach_regionplc_train_keyed_v1",
        regis=args.dump_regis,
        config_file=args.config_file,
        out_dir=str(out_dir),
        grid_size=args.grid_size,
        voxel_cap=args.voxel_cap,
        ps_thresh=ps_thresh,
        ai_thresh=ai_thresh,
        enable_ai=enable_ai,
        region_label_space="basefirst",
        scenes=done_rows,
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log(f"DONE {len(done_rows)} scenes -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
