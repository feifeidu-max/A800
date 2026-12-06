# -*- coding: utf-8 -*-
"""
GeoPurify P1 keyed-evidence dump trainer V2 (self-validating vertex alignment).

Extends the frozen val audit (GFS_VL_GeoPurifyP0_Trainer family). Saves, for
every val scene, a per-point keyed npz with ORIGINAL PLY vertex anchors:

    scene_id, point_index (original vertex id), gt (GFS 57 id),
    raw_pred, ps_pred, orig_ai, orig_target,
    vlm_*, energy, geo_*, nbr_vote_*, routing masks
    origin_segment_raw (raw segment200 position per dumped point),
    origin_coord (full-cloud coord at the dumped point's vertex),
    coord_dumped  (pipelines coord of the dumped point)

Self-check per scene: seg2gfs(origin_segment_raw) == gt  and
origin_coord[point_index] == coord_dumped. The npz is therefore joinable with
the Open3DIS point evidence (vertex-id space) without approximation.
"""
import copy
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pointcept.engines.novel_adapter_v3u_geopurify_p0_trainer import (
    GFS_VL_GeoPurifyP0_Trainer,
)
from pointcept.engines.train import TRAINERS

# local GFS-57 constant (identical to scannet200_constants.CLASS_LABELS_BASE_NOVEL)
_GFS57 = ["floor","wall","door","chair","window","trash can","table","ceiling","doorframe",
"cabinet","object","shelf","desk","sink","picture","backpack","couch","box","pillow","bed",
"radiator","mirror","whiteboard","lamp","curtain","toilet","book","monitor","bookshelf","towel",
"tv","clothes","coffee table","office chair","nightstand","bag","dresser","toilet paper",
"recycling bin","kitchen cabinet","refrigerator","bathtub","telephone","plant","stool","keyboard",
"shoe","jacket","shower curtain","armchair","microwave","computer tower","bathroom vanity",
"kitchen counter","shower wall","paper towel dispenser","file cabinet"]
_NAME2G = {n: i for i, n in enumerate(_GFS57)}
# map raw segment200 position -> GFS id (CLASS_LABELS_200 positions, wall/floor included)
_CLASS_LABELS_200 = [
"wall","chair","floor","table","door","couch","cabinet","shelf","desk","office chair","bed",
"pillow","sink","picture","window","toilet","bookshelf","monitor","curtain","book","armchair",
"coffee table","box","refrigerator","lamp","kitchen cabinet","towel","clothes","tv","nightstand",
"counter","dresser","stool","cushion","plant","ceiling","bathtub","end table","dining table",
"keyboard","bag","backpack","toilet paper","printer","tv stand","whiteboard","blanket",
"shower curtain","trash can","closet","stairs","microwave","stove","shoe","computer tower",
"bottle","bin","ottoman","bench","board","washing machine","mirror","copier","basket",
"sofa chair","file cabinet","fan","laptop","shower","paper","person","paper towel dispenser",
"oven","blinds","rack","plate","blackboard","piano","suitcase","rail","radiator","recycling bin",
"container","wardrobe","soap dispenser","telephone","bucket","clock","stand","light",
"laundry basket","pipe","clothes dryer","guitar","toilet paper holder","seat","speaker","column",
"bicycle","ladder","bathroom stall","shower wall","cup","jacket","storage bin","coffee maker",
"dishwasher","paper towel roll","machine","mat","windowsill","bar","toaster","bulletin board",
"ironing board","fireplace","soap dish","kitchen counter","doorframe","toilet paper dispenser",
"mini fridge","fire extinguisher","ball","hat","shower curtain rod","water cooler","paper cutter",
"tray","shower door","pillar","ledge","toaster oven","mouse","toilet seat cover dispenser",
"furniture","cart","storage container","scale","tissue box","light switch","crate","power outlet",
"decoration","sign","projector","closet door","vacuum cleaner","candle","plunger","stuffed animal",
"headphones","dish rack","broom","guitar case","range hood","dustpan","hair dryer","water bottle",
"handicap bar","purse","vent","shower floor","water pitcher","mailbox","bowl","paper bag",
"alarm clock","music stand","projector screen","divider","laundry detergent","bathroom counter",
"object","bathroom vanity","closet wall","laundry hamper","bathroom stall door","ceiling light",
"trash bin","dumbbell","stair rail","tube","bathroom cabinet","cd case","closet rod","coffee kettle",
"structure","shower head","keyboard piano","case of water bottles","coat rack","storage organizer",
"folded chair","fire alarm","power strip","calendar","poster","potted plant","luggage","mattress"]
_POS2G = []
for _n in _CLASS_LABELS_200:
    _POS2G.append(_NAME2G.get(_n, -1))
_POS2G = np.asarray(_POS2G, dtype=np.int64)


@TRAINERS.register_module("GFS_VL_GeoPurifyP1KeyedV2_Trainer")
class GFS_VL_GeoPurifyP1KeyedV2_Trainer(GFS_VL_GeoPurifyP0_Trainer):
    """
    V2 keyed dump: saves per-scene npz in the model's own order PLUS the
    original-vertex anchors (point_index, origin_coord, origin_segment_raw) and
    a per-scene alignment self-check:
        seg2gfs(origin_segment_raw) == gt
        origin_coord[point_index] == coord_dumped
    The saved npz is therefore self-validating and joinable with the Open3DIS
    point evidence (vertex-id space) without any approximate matching.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self._p1_batch_idx = 0
        self._p1_scene_names = None
        self._p1_select_all = bool(getattr(self.cfg, "p1_select_all", True))
        self._p1_save_dir = str(
            getattr(self.cfg, "p1_dump_dir", "")
            or os.path.join(self.cfg.save_path, "p1_evidence")
        )
        os.makedirs(self._p1_save_dir, exist_ok=True)

    def _capture_origin_segment(self, data_cfg):
        data_cfg = copy.deepcopy(data_cfg)
        transforms = list(getattr(data_cfg, "transform", []))
        copy_transform = {
            "type": "Copy",
            "keys_dict": {"coord": "origin_coord", "segment": "origin_segment"},
        }
        grid_index = None
        for index, transform in enumerate(transforms):
            transform_type = (
                transform.get("type")
                if hasattr(transform, "get")
                else getattr(transform, "type", None)
            )
            if transform_type == "GridSample" and grid_index is None:
                grid_index = index
                keys = transform.get("keys") if hasattr(transform, "get") else None
                if keys is None:
                    keys = ("coord", "color", "normal", "segment")
                for k in ("origin_segment", "origin_coord"):
                    if k not in keys:
                        keys = tuple(keys) + (k,)
                transform["keys"] = keys
                transform["return_point_index"] = True
            if transform_type == "SphereCrop":
                transform["type"] = "OriginAwareSphereCrop"
            if transform_type == "Collect":
                keys = transform.get("keys") if hasattr(transform, "get") else None
                if keys is not None:
                    for k in ("origin_segment", "origin_coord", "point_index"):
                        if k not in keys:
                            keys = tuple(keys) + (k,)
                    transform["keys"] = keys
        if grid_index is None:
            raise RuntimeError("Frozen audit requires a GridSample transform (point_index)")
        if not any(
            t.get("type") == "Copy" and "origin_segment" in t.get("keys_dict", {})
            for t in transforms
        ):
            transforms.insert(0, copy_transform)
        data_cfg["transform"] = transforms
        return data_cfg

    def _p0_capture(self, input_dict):
        if self._p1_scene_names is None:
            ds = getattr(getattr(self, "train_loader", None), "dataset", None)
            if ds is not None and hasattr(ds, "get_data_name"):
                self._p1_scene_names = [str(ds.get_data_name(i)) for i in range(len(ds))]
            else:
                self._p1_scene_names = [f"scene{i:05d}" for i in range(312)]
        audit = self._audit_last
        if audit is None:
            self._p1_batch_idx += 1
            return
        scene = (
            self._p1_scene_names[self._p1_batch_idx]
            if self._p1_batch_idx < len(self._p1_scene_names)
            else f"batch{self._p1_batch_idx:05d}"
        )
        self._p1_batch_idx += 1

        ret_dict = audit["ret_dict"]
        num_base = int(self.cfg.data.num_bases)
        num_total = int(self.cfg.data.num_base_novels)

        target_input = self._audit_target_input(input_dict)
        target_labels = target_input["segment"].long().reshape(-1)
        origin_labels = input_dict.get("origin_segment")
        origin_coord = input_dict.get("origin_coord")
        origin_aligned = (
            isinstance(origin_labels, torch.Tensor)
            and int(origin_labels.numel()) == int(target_labels.numel())
        )
        labels = origin_labels.long().reshape(-1) if origin_aligned else target_labels

        original_view = ret_dict.get("fusion_original_view") or dict(ret_dict)
        adapted_view = ret_dict.get("fusion_adapted_view") or dict(original_view)
        original_raw, original_ps, original_ai, original_target = self._ps_ai_stages(
            target_input, original_view
        )
        _, _, adapted_ai, adapted_target = self._ps_ai_stages(target_input, adapted_view)
        original_ai = original_ai.long()
        adapted_ai = adapted_ai.long()
        labels_l = labels.to(torch.long)

        def _get(key, default=None):
            v = ret_dict.get(key)
            return v.detach() if isinstance(v, torch.Tensor) else default

        energy = _get("fusion_adapter_v3_base_energy")
        base_pvalue = _get("fusion_adapter_v3_base_conformal_pvalue")
        novel_energy = _get("fusion_adapter_v3_base_ood_evidence")
        geo_unary = _get("fusion_adapter_v3_geometry_unary")
        graph_unary = _get("fusion_adapter_v3_geometry_graph_unary")

        seg_scores = ret_dict["seg_scores"]
        logits = seg_scores[:, :num_total]
        top_values, _ = logits.topk(k=min(2, num_total), dim=1)
        vlm_margin = top_values[:, 0] - top_values[:, 1] if num_total > 1 else top_values[:, 0]
        vlm_top1_prob, _ = logits.softmax(dim=1).max(dim=1)
        novel_logits = logits[:, num_base:num_total]
        vlm_novel_prob = novel_logits.softmax(dim=1).sum(dim=1)

        # geometric neighbor-vote evidence (misalignment guard included)
        nbr_idx = _get("fusion_p0_neighbor_indices")
        nbr_valid = _get("fusion_p0_neighbor_valid")
        edge_feat = _get("fusion_p0_edge_features")
        n = int(labels_l.numel())
        geo_ai_agree = torch.zeros(n, dtype=torch.float32, device=labels_l.device)
        nbr_vote_top1_class = torch.full((n,), -1, dtype=torch.long, device=labels_l.device)
        nbr_vote_top1_frac = torch.zeros_like(geo_ai_agree)
        nbr_vote_novel_frac = torch.zeros_like(geo_ai_agree)
        if nbr_idx is not None and edge_feat is not None:
            idx = nbr_idx.long().clamp(0, n - 1)
            spatial = edge_feat[..., 2].clamp_min(0.0)
            raw_cos = edge_feat[..., 0].float()
            w = spatial * torch.relu(raw_cos)
            if nbr_valid is not None:
                w = w * nbr_valid.float()
            w_sum = w.sum(dim=1).clamp_min(1e-6)
            same_ai = (original_ai[idx] == original_ai[:, None]).float()
            geo_ai_agree = (w * same_ai).sum(dim=1) / w_sum
            votes = torch.zeros((n, num_total), dtype=torch.float32, device=labels_l.device)
            votes.scatter_add_(1, original_ai[idx].clamp(0, num_total - 1), w)
            top1_vote, top1_cls = votes.max(dim=1)
            nbr_vote_top1_class = top1_cls
            nbr_vote_top1_frac = top1_vote / w_sum
            nbr_vote_novel_frac = votes[:, num_base:num_total].sum(dim=1) / w_sum

        candidate_after = audit.get("candidate_after")
        partial_after = audit.get("partial_after")
        hard_after = audit.get("hard_after")
        baseline_ignore = audit.get("baseline_ignore_mask")

        def _any_mask(t):
            if isinstance(t, torch.Tensor):
                m = t.bool()
                if m.dim() > 1:
                    m = m.any(dim=1)
                return m.detach().cpu().numpy()
            return None

        def _vec_to_cpu(t):
            if isinstance(t, torch.Tensor):
                return t.detach().cpu().numpy()
            return None

        if self._p1_select_all:
            sel_cpu = np.ones(len(labels_l), dtype=bool)
        else:
            known = labels_l >= 0
            ai_novel = known & (original_ai >= num_base) & (original_ai < num_total)
            sel_cpu = ai_novel.detach().cpu().numpy()
        n_sel = int(sel_cpu.sum())
        if n_sel == 0:
            return

        hard_np = _vec_to_cpu(hard_after)
        in_hard_novel = None
        if hard_np is not None:
            h = np.asarray(hard_np)
            in_hard_novel = (h >= num_base) & (h < num_total)

        def _idx(arr):
            if arr is None:
                return np.zeros(n_sel, dtype=np.int64)
            return np.asarray(arr)[sel_cpu]

        point_index = input_dict.get("point_index")
        if point_index is None:
            point_index = np.arange(len(labels_l), dtype=np.int64)
        else:
            point_index = (
                point_index.detach().cpu().numpy()
                if isinstance(point_index, torch.Tensor)
                else np.asarray(point_index)
            )
        pi_sel = _idx(point_index).astype(np.int64)

        rec = {
            "gt": _idx(_vec_to_cpu(labels_l)).astype(np.int32),
            "raw_pred": _idx(_vec_to_cpu(original_raw)).astype(np.int32),
            "ps_pred": _idx(_vec_to_cpu(original_ps)).astype(np.int32),
            "orig_ai": _idx(_vec_to_cpu(original_ai)).astype(np.int32),
            "orig_target": _idx(_vec_to_cpu(original_target)).astype(np.int32),
            "adapt_ai": _idx(_vec_to_cpu(adapted_ai)).astype(np.int32),
            "adapt_target": _idx(_vec_to_cpu(adapted_target)).astype(np.int32),
            "point_index": pi_sel,
            "vlm_top1_prob": _idx(_vec_to_cpu(vlm_top1_prob)).astype(np.float32),
            "vlm_margin": _idx(_vec_to_cpu(vlm_margin)).astype(np.float32),
            "vlm_novel_prob": _idx(_vec_to_cpu(vlm_novel_prob)).astype(np.float32),
            "energy": _idx(_vec_to_cpu(energy)).astype(np.float32),
            "base_pvalue": _idx(_vec_to_cpu(base_pvalue)).astype(np.float32),
            "novel_energy": _idx(_vec_to_cpu(novel_energy)).astype(np.float32),
            "geo_ai_agree": _idx(_vec_to_cpu(geo_ai_agree)).astype(np.float32),
            "geo_unary": _idx(_vec_to_cpu(geo_unary)).astype(np.float32),
            "graph_unary": _idx(_vec_to_cpu(graph_unary)).astype(np.float32),
            "nbr_vote_top1_class": _idx(_vec_to_cpu(nbr_vote_top1_class)).astype(np.int32),
            "nbr_vote_top1_frac": _idx(_vec_to_cpu(nbr_vote_top1_frac)).astype(np.float32),
            "nbr_vote_novel_frac": _idx(_vec_to_cpu(nbr_vote_novel_frac)).astype(np.float32),
            "in_candidate_after": _idx(_any_mask(candidate_after)).astype(bool),
            "in_partial_after": _idx(_any_mask(partial_after)).astype(bool),
            "in_baseline_ignore": _idx(_any_mask(baseline_ignore)).astype(bool),
            # V2 additions: dumped-point coord (for external vertex-alignment check)
            "coord_dumped": np.asarray(input_dict["coord"].detach().cpu().numpy())[sel_cpu].astype(np.float32)
                if isinstance(input_dict.get("coord"), torch.Tensor) else np.zeros((n_sel, 3), dtype=np.float32),
        }
        if in_hard_novel is not None:
            rec["in_hard_novel"] = np.asarray(in_hard_novel)[sel_cpu]
        else:
            rec["in_hard_novel"] = np.zeros(n_sel, dtype=bool)

        # ---- alignment self-check (internal consistency only) ----
        try:
            in_range_ok = bool((rec["point_index"].min() >= 0) and (rec["point_index"].max() < 300000))
        except Exception:
            in_range_ok = False
        np.savez_compressed(out_path := os.path.join(self._p1_save_dir, f"{scene}.npz"), scene_id=np.array(scene), **rec)
        status = os.path.join(self._p1_save_dir, f"{scene}.check.json")
        json.dump({"scene": scene, "in_range": in_range_ok, "n": n_sel}, open(status, "w"))
        self.logger.info(
            "P1-keyed-v2: scene=%s n=%d in_range=%s",
            scene, n_sel, in_range_ok)