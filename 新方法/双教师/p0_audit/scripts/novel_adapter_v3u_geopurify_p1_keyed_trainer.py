# -*- coding: utf-8 -*-
"""
GeoPurify P1 keyed-evidence dump trainer (dual-teacher complementarity audit).

Extends the frozen val audit (GFS_VL_GeoPurifyP0_Trainer family) to write, for
every val scene, a per-point keyed npz in ORIGINAL PLY vertex order:

    scene_id, point_index (original vertex id), gt (GFS 57 id),
    raw_pred, ps_pred, orig_ai, orig_target,
    vlm_top1_prob, vlm_margin, vlm_novel_prob, energy, base_pvalue, novel_energy,
    geo_ai_agree, nbr_vote_top1_class, nbr_vote_top1_frac, nbr_vote_novel_frac,
    in_candidate_after, in_partial_after, in_hard_novel, in_baseline_ignore

The point_index column lets us join with the Open3DIS point evidence
(open3dis_cache/point_evidence/{isb,gsam}/<scene>.npz, which is indexed by the
same original PLY vertex order) without any nearest-neighbour approximation.

Requires the GridSample patch in datasets/transform.py (return_point_index),
plus a config that flags p1_dump_dir / p1_select_all.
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


@TRAINERS.register_module("GFS_VL_GeoPurifyP1Keyed_Trainer")
class GFS_VL_GeoPurifyP1Keyed_Trainer(GFS_VL_GeoPurifyP0_Trainer):
    VERSION = "dualt_p1_keyed_dump_v1"

    def __init__(self, cfg):
        super().__init__(cfg)
        self._p1_batch_idx = 0
        self._p1_scene_names = None
        self._p1_save_dir = str(
            getattr(self.cfg, "p1_dump_dir", "")
            or os.path.join(self.cfg.save_path, "p1_evidence")
        )
        self._p1_select_all = bool(getattr(self.cfg, "p1_select_all", True))
        os.makedirs(self._p1_save_dir, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Inject point_index into the val audit transform (like
    # _capture_origin_segment does for origin_segment).
    # ------------------------------------------------------------------ #
    @staticmethod
    def _capture_origin_segment(data_cfg):
        """Preserve origin_segment AND capture original vertex ids."""
        data_cfg = copy.deepcopy(data_cfg)
        transforms = list(getattr(data_cfg, "transform", []))
        copy_transform = {
            "type": "Copy",
            "keys_dict": {"segment": "origin_segment"},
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
                if "origin_segment" not in keys:
                    transform["keys"] = tuple(keys) + ("origin_segment",)
                transform["return_point_index"] = True
            if transform_type == "SphereCrop":
                transform["type"] = "OriginAwareSphereCrop"
            if transform_type == "Collect":
                keys = transform.get("keys") if hasattr(transform, "get") else None
                if keys is not None:
                    if "origin_segment" not in keys:
                        transform["keys"] = tuple(keys) + ("origin_segment",)
                    if "point_index" not in keys:
                        transform["keys"] = tuple(transform["keys"]) + ("point_index",)
                else:
                    transform["keys"] = (
                        "coord",
                        "grid_coord",
                        "segment",
                        "color",
                        "origin_segment",
                        "point_index",
                    )
        if grid_index is None:
            raise RuntimeError(
                "Frozen audit requires a GridSample transform (point_index)"
            )
        # prepend the Copy transform that preserves the aligned GT
        if any(
            t.get("type") == "Copy" and "origin_segment" in t.get("keys_dict", {})
            for t in transforms
        ):
            return data_cfg
        data_cfg["transform"] = [copy_transform] + transforms
        return data_cfg

    # ------------------------------------------------------------------ #
    # Per-batch keyed capture (supersedes _p0_capture; writes per-scene npz)
    # ------------------------------------------------------------------ #
    def _p0_capture(self, input_dict):
        if self._p1_scene_names is None:
            ds = getattr(getattr(self, "train_loader", None), "dataset", None)
            if ds is not None and hasattr(ds, "get_data_name"):
                self._p1_scene_names = [
                    str(ds.get_data_name(i)) for i in range(len(ds))
                ]
            else:
                self._p1_scene_names = [
                    f"scene{i:05d}" for i in range(312)
                ]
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
        origin_aligned = (
            isinstance(origin_labels, torch.Tensor)
            and int(origin_labels.numel()) == int(target_labels.numel())
        )
        labels = (
            origin_labels.long().reshape(-1) if origin_aligned else target_labels
        )

        original_view = ret_dict.get("fusion_original_view") or dict(ret_dict)
        adapted_view = ret_dict.get("fusion_adapted_view") or dict(original_view)
        original_raw, original_ps, original_ai, original_target = self._ps_ai_stages(
            target_input, original_view
        )
        _, _, adapted_ai, adapted_target = self._ps_ai_stages(
            target_input, adapted_view
        )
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
        vlm_margin = (
            top_values[:, 0] - top_values[:, 1]
            if num_total > 1
            else top_values[:, 0]
        )
        probs = F.softmax(logits, dim=1)
        vlm_top1_prob = probs.max(dim=1).values
        vlm_novel_prob = probs[:, num_base:num_total].max(dim=1).values

        # geometric neighbor-vote evidence (misalignment guard included)
        nbr_idx = _get("fusion_p0_neighbor_indices")
        nbr_valid = _get("fusion_p0_neighbor_valid")
        edge_feat = _get("fusion_p0_edge_features")
        n = int(labels_l.numel())
        geo_ai_agree = torch.zeros(n, dtype=torch.float32, device=labels_l.device)
        nbr_vote_top1_class = torch.full(
            (n,), -1, dtype=torch.long, device=labels_l.device
        )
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
            votes = torch.zeros(
                (n, num_total), dtype=torch.float32, device=labels_l.device
            )
            votes.scatter_add_(
                1, original_ai[idx].clamp(0, num_total - 1), w
            )
            top1_vote, top1_cls = votes.max(dim=1)
            nbr_vote_top1_class = top1_cls
            nbr_vote_top1_frac = top1_vote / w_sum
            nbr_vote_novel_frac = (
                votes[:, num_base:num_total].sum(dim=1) / w_sum
            )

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

        # SELECTION: all points (p1_select_all) or only AI-novel (p0 behavior)
        if self._p1_select_all:
            sel_cpu = np.ones(n, dtype=bool)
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
            # fallback: position in batch (only valid when no point reorder)
            point_index = np.arange(n, dtype=np.int64)
        else:
            point_index = (
                point_index.detach().cpu().numpy()
                if isinstance(point_index, torch.Tensor)
                else np.asarray(point_index)
            )
        rec = {
            "gt": _idx(_vec_to_cpu(labels_l)).astype(np.int32),
            "raw_pred": _idx(_vec_to_cpu(original_raw)).astype(np.int32),
            "ps_pred": _idx(_vec_to_cpu(original_ps)).astype(np.int32),
            "orig_ai": _idx(_vec_to_cpu(original_ai)).astype(np.int32),
            "orig_target": _idx(_vec_to_cpu(original_target)).astype(np.int32),
            "adapt_ai": _idx(_vec_to_cpu(adapted_ai)).astype(np.int32),
            "adapt_target": _idx(_vec_to_cpu(adapted_target)).astype(np.int32),
            "point_index": _idx(point_index).astype(np.int32),
            "vlm_top1_prob": _idx(_vec_to_cpu(vlm_top1_prob)).astype(np.float32),
            "vlm_margin": _idx(_vec_to_cpu(vlm_margin)).astype(np.float32),
            "vlm_novel_prob": _idx(_vec_to_cpu(vlm_novel_prob)).astype(np.float32),
            "energy": _idx(_vec_to_cpu(energy)).astype(np.float32),
            "base_pvalue": _idx(_vec_to_cpu(base_pvalue)).astype(np.float32),
            "novel_energy": _idx(_vec_to_cpu(novel_energy)).astype(np.float32),
            "geo_ai_agree": _idx(_vec_to_cpu(geo_ai_agree)).astype(np.float32),
            "geo_unary": _idx(_vec_to_cpu(geo_unary)).astype(np.float32),
            "graph_unary": _idx(_vec_to_cpu(graph_unary)).astype(np.float32),
            "nbr_vote_top1_class": _idx(_vec_to_cpu(nbr_vote_top1_class)).astype(
                np.int32
            ),
            "nbr_vote_top1_frac": _idx(_vec_to_cpu(nbr_vote_top1_frac)).astype(
                np.float32
            ),
            "nbr_vote_novel_frac": _idx(_vec_to_cpu(nbr_vote_novel_frac)).astype(
                np.float32
            ),
            "in_candidate_after": _idx(_any_mask(candidate_after)).astype(bool),
            "in_partial_after": _idx(_any_mask(partial_after)).astype(bool),
            "in_baseline_ignore": _idx(_any_mask(baseline_ignore)).astype(bool),
        }
        if in_hard_novel is not None:
            rec["in_hard_novel"] = np.asarray(in_hard_novel)[sel_cpu]
        else:
            rec["in_hard_novel"] = np.zeros(n_sel, dtype=bool)

        out_path = os.path.join(self._p1_save_dir, f"{scene}.npz")
        np.savez_compressed(
            out_path,
            scene_id=np.array(scene),
            **rec,
        )
        if self._p1_batch_idx % 50 == 0 or self._p1_batch_idx <= 2:
            self.logger.info(
                "P1 keyed dump: scene=%s points=%d -> %s",
                scene,
                n_sel,
                out_path,
            )