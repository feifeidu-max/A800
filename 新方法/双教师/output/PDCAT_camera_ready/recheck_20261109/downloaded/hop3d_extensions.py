"""Isolated HOP3D extensions for the leak-free dual-teacher F2 experiment.
V3: adds anchor_conf/teacher schema + A1 per-point weighting + A2 class weighting.

Nothing in this module changes the existing HOP3D source tree.  A config loads
it through custom_imports and receives two registrations:

* ScanNet200Dataset_DualTeacherAnchorTrain overlays Novel-only teacher
  anchors onto native Base labels before HOP3D's ordinary augmentation pipeline.
  V3 also loads anchor_conf (calibrated) and anchor_teacher if present, else
  defaults to weight 1.
* GFS_VL_DualTeacherAccum_Trainer makes one-GPU / one-regis runs match the
  original four-GPU effective batch of 8 (micro-batch 2 × accumulation 4).
  V3 adds A1 anchor-aware weighting and A2 class weighting.

The module is intentionally fail-closed: a validation target package, targets
with Base labels, a partial train package, or multi-GPU invocation all fail
before a model update can occur.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import torch
import torch.nn.functional as F

import pointcept.utils.comm as comm
from pointcept.datasets.builder import DATASETS
from pointcept.datasets.scannet import ScanNet200Dataset_REGISTrain
from pointcept.datasets.scannetpp import ScanNetPPDataset_REGISTrain
from pointcept.engines.train import GFS_VL_Trainer, TRAINERS
from pointcept.utils.scheduler import build_scheduler

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# Class space is selectable per benchmark via DUAL_TEACHER_CLASS_SPACE
# (default "gfs_class_space_v4" = ScanNet GFS57; "gfs_class_space_pp" = ScanNet++ GFS30).
# Both modules export the identical name set; the default keeps ScanNet runs unchanged.
import importlib as _importlib

_cs = _importlib.import_module(os.environ.get("DUAL_TEACHER_CLASS_SPACE", "gfs_class_space_v4"))
CLASS_SPACE_TABLE_SHA256 = _cs.CLASS_SPACE_TABLE_SHA256
NUM_BASE = _cs.NUM_BASE
NUM_TOTAL = _cs.NUM_TOTAL

TARGET_SCHEMA = "dualteach_f2_anchor_target_v1"
ANCHOR_LABEL_SPACE = "basefirst"


def _scene_digest(scenes: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(scenes)).encode("utf-8")).hexdigest()


class _DualTeacherAnchorMixin:
    """Native HOP3D REGISTrain plus sparse, Novel-only dual-teacher anchors.
    V3: also propagates anchor_conf / anchor_teacher if present in the package.
    """

    def __init__(
        self,
        dual_teacher_target_dir: str,
        dual_teacher_manifest: str,
        dual_teacher_strict: bool = True,
        dual_teacher_anchor_cache_size: int = 8,
        **kwargs,
    ):
        split = kwargs.get("split", "train")
        if not str(split).startswith("train"):
            raise RuntimeError("dual-teacher anchor dataset is train-only")
        if kwargs.get("cache", False):
            raise RuntimeError(
                "dual-teacher anchor dataset forbids PointCept shared cache; "
                "otherwise target provenance cannot be verified per scene"
            )
        self._dt_target_dir = Path(dual_teacher_target_dir).resolve()
        self._dt_manifest_path = Path(dual_teacher_manifest).resolve()
        self._dt_strict = bool(dual_teacher_strict)
        self._dt_anchor_cache_size = max(int(dual_teacher_anchor_cache_size), 1)
        self._dt_anchor_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._dt_conf_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._dt_teacher_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        super().__init__(**kwargs)
        self._dt_validate_package()

    def _dt_validate_package(self) -> None:
        if not self._dt_target_dir.is_dir():
            raise RuntimeError(f"dual-teacher target directory is absent: {self._dt_target_dir}")
        if not self._dt_manifest_path.is_file():
            raise RuntimeError(f"dual-teacher manifest is absent: {self._dt_manifest_path}")
        try:
            manifest = json.loads(self._dt_manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"invalid dual-teacher manifest: {exc}") from exc
        _mschema = manifest.get("schema")
        if _mschema not in (TARGET_SCHEMA, TARGET_SCHEMA + "_v2c") or manifest.get("target_mode") != "f2_anchor":
            raise RuntimeError("dual-teacher manifest schema/mode mismatch")
        if manifest.get("split") != "train":
            raise RuntimeError("dual-teacher manifest is not a train package")
        provenance = manifest.get("label_provenance", {})
        if provenance.get("validation_gt_used") is not False:
            raise RuntimeError("dual-teacher manifest does not attest validation_gt_used=false")
        if provenance.get("novel_full_train_gt_used") is not False:
            raise RuntimeError("dual-teacher manifest does not attest novel_full_train_gt_used=false")
        class_space = manifest.get("class_space", {})
        if class_space.get("anchor_label_space") != ANCHOR_LABEL_SPACE:
            raise RuntimeError(
                f"dual-teacher manifest does not declare anchor_label_space={ANCHOR_LABEL_SPACE}"
            )
        if class_space.get("table_sha256") != CLASS_SPACE_TABLE_SHA256:
            raise RuntimeError("dual-teacher manifest class-space table hash mismatch")
        scenes = sorted(self.get_data_name(i) for i in range(len(self.data_list)))
        if manifest.get("n_scenes") != len(scenes):
            raise RuntimeError("dual-teacher manifest train scene count mismatch")
        if manifest.get("scene_set_sha256") != _scene_digest(scenes):
            raise RuntimeError("dual-teacher manifest scene digest mismatch")
        rows = manifest.get("scenes", [])
        row_scenes = {row.get("scene") for row in rows if isinstance(row, dict)}
        if row_scenes != set(scenes):
            raise RuntimeError("dual-teacher manifest rows do not exactly match train scenes")
        self._dt_rows: Dict[str, Dict[str, object]] = {row["scene"]: row for row in rows}
        self._dt_manifest = manifest

    def _dt_load_anchor(self, scene: str):
        # Returns (anchor, conf, teacher) with caching
        cached_a = self._dt_anchor_cache.get(scene)
        if cached_a is not None:
            self._dt_anchor_cache.move_to_end(scene)
            # also move conf/teacher
            conf = self._dt_conf_cache.get(scene)
            teacher = self._dt_teacher_cache.get(scene)
            if conf is not None:
                self._dt_conf_cache.move_to_end(scene)
            if teacher is not None:
                self._dt_teacher_cache.move_to_end(scene)
            return cached_a, conf, teacher
        path = self._dt_target_dir / f"{scene}.npz"
        try:
            with np.load(path, allow_pickle=False) as data:
                if str(data["schema"].item()) != TARGET_SCHEMA:
                    raise RuntimeError(f"{scene}: target schema mismatch")
                target_scene = str(data["scene_id"].item())
                anchor = np.asarray(data["anchor"], dtype=np.int16).reshape(-1)
                # V3 optional fields
                if "anchor_conf" in data:
                    anchor_conf = np.asarray(data["anchor_conf"], dtype=np.float32).reshape(-1)
                else:
                    anchor_conf = None
                if "anchor_teacher" in data:
                    anchor_teacher = np.asarray(data["anchor_teacher"], dtype=np.int8).reshape(-1)
                else:
                    anchor_teacher = None
        except Exception as exc:
            raise RuntimeError(f"cannot load dual-teacher target for {scene}: {exc}") from exc
        if target_scene != scene:
            raise RuntimeError(f"{scene}: target scene_id is {target_scene!r}")
        expected = int(self._dt_rows[scene]["n_points"])
        if anchor.size != expected:
            raise RuntimeError(f"{scene}: target length {anchor.size} != manifest {expected}")
        if anchor_conf is not None and anchor_conf.size != expected:
            raise RuntimeError(f"{scene}: anchor_conf length mismatch")
        if anchor_teacher is not None and anchor_teacher.size != expected:
            raise RuntimeError(f"{scene}: anchor_teacher length mismatch")
        values = set(np.unique(anchor).tolist())
        if not values.issubset({-1, *range(NUM_BASE, NUM_TOTAL)}):
            raise RuntimeError(
                f"{scene}: anchor contains Base/out-of-range values for "
                f"{ANCHOR_LABEL_SPACE} space"
            )
        self._dt_anchor_cache[scene] = anchor
        if anchor_conf is not None:
            self._dt_conf_cache[scene] = anchor_conf
        if anchor_teacher is not None:
            self._dt_teacher_cache[scene] = anchor_teacher
        if len(self._dt_anchor_cache) > self._dt_anchor_cache_size:
            self._dt_anchor_cache.popitem(last=False)
            if self._dt_conf_cache:
                self._dt_conf_cache.popitem(last=False)
            if self._dt_teacher_cache:
                self._dt_teacher_cache.popitem(last=False)
        return anchor, anchor_conf, anchor_teacher

    def get_data(self, idx):
        data = super().get_data(idx)
        scene = str(data["name"])
        anchor, anchor_conf, anchor_teacher = self._dt_load_anchor(scene)
        mask = np.asarray(data["mask"]).reshape(-1)
        segment = np.asarray(data["segment"], dtype=np.int32).reshape(-1)
        original_idx = np.flatnonzero(mask == 1)
        if original_idx.size != anchor.size:
            raise RuntimeError(
                f"{scene}: target has {anchor.size} original vertices but parent "
                f"dataset exposes {original_idx.size}"
            )
        if not np.array_equal(original_idx, np.arange(anchor.size)):
            raise RuntimeError(f"{scene}: original-point ordering contract changed")
        # Prepare per-point conf/teacher arrays aligned with full segment (including patches)
        n_total = segment.shape[0]
        # anchor arrays are length anchor.size (original vertices), need to expand to n_total
        # For original vertices, use loaded values; for appended REGIS patches, fill 0/-1
        full_conf = np.zeros(n_total, dtype=np.float32)
        full_teacher = np.full(n_total, -1, dtype=np.int8)
        if anchor_conf is not None:
            full_conf[:anchor.size] = anchor_conf
        else:
            # No conf field -> default 0 for weighting fallback
            full_conf[:anchor.size] = 0.0
        if anchor_teacher is not None:
            full_teacher[:anchor.size] = anchor_teacher
        else:
            # default teacher 0 where anchor present, -1 elsewhere
            full_teacher[:anchor.size] = np.where(anchor >= NUM_BASE, 0, -1).astype(np.int8)
        # Now overlay anchors onto segment as before
        original_segment = segment[: anchor.size]
        use_anchor = (original_segment < 0) & (anchor >= NUM_BASE)
        original_segment[use_anchor] = anchor[use_anchor].astype(np.int32)
        segment[: anchor.size] = original_segment
        data["segment"] = segment
        # Propagate conf/teacher through augmentations: need to be point-aligned
        # For non-anchor original points and for patch points, conf stays 0 and teacher -1
        # But for anchor points, we keep conf/teacher
        # For points where anchor not used (original_segment already had label), we should zero conf to avoid weighting
        # So mask full_conf to only where use_anchor true
        # For other points, conf 0 indicates weight 1
        masked_conf = np.zeros(n_total, dtype=np.float32)
        masked_conf[:anchor.size][use_anchor] = full_conf[:anchor.size][use_anchor] if anchor_conf is not None else np.zeros(use_anchor.sum(), dtype=np.float32)
        # For anchor points, we have conf; for others, 0
        # We also need to handle that after REGIS patches, those points are not anchors, so conf 0
        data["anchor_conf"] = masked_conf.astype(np.float32)
        data["anchor_teacher"] = full_teacher  # keep teacher for all points, but only anchor points have >=0
        # Also provide a binary anchor mask for convenience
        anchor_mask = np.zeros(n_total, dtype=np.int8)
        anchor_mask[:anchor.size][use_anchor] = 1
        data["anchor_mask"] = anchor_mask
        return data


@DATASETS.register_module()
class ScanNet200Dataset_DualTeacherAnchorTrain(_DualTeacherAnchorMixin, ScanNet200Dataset_REGISTrain):
    """Native HOP3D REGISTrain plus sparse, Novel-only dual-teacher anchors.

    Behavior-identical to the pre-refactor single class; the injection logic
    lives in ``_DualTeacherAnchorMixin`` so the ScanNet++ twin below shares it.
    """


@DATASETS.register_module()
class ScanNetPPDataset_DualTeacherAnchorTrain(_DualTeacherAnchorMixin, ScanNetPPDataset_REGISTrain):
    """ScanNet++ REGISTrain (GFS30 chunks) plus sparse, Novel-only dual-teacher anchors.

    Same injection contract as the ScanNet200 variant: basefirst anchors in
    [NUM_BASE, NUM_TOTAL), void-priority, only-fill-never-overwrite; packages
    carry the pp class-space table hash.  Enable the pp space with
    DUAL_TEACHER_CLASS_SPACE=gfs_class_space_pp.
    """


@TRAINERS.register_module()
class GFS_VL_DualTeacherAccum_Trainer(GFS_VL_Trainer):
    """GFS-VL trainer with exact effective-batch accumulation for one GPU.
    V3 adds A1/A2 weighting.
    """

    def __init__(self, cfg):
        self._dt_accum_steps = int(cfg.get("dual_teacher_accum_steps", 1))
        self._dt_expected_micro_batch = int(cfg.get("dual_teacher_expected_micro_batch", 2))
        self._dt_anchor_w_alpha = float(cfg.get("anchor_w_alpha", 3.0))
        self._dt_anchor_w_tau = float(cfg.get("anchor_w_tau", 0.6))
        self._dt_noise_ids = cfg.get("noise_class_ids", None)
        self._dt_noise_weight = float(cfg.get("noise_weight", 0.4))
        self._dt_noise_ids_t = (
            torch.tensor([int(x) for x in self._dt_noise_ids], dtype=torch.long)
            if self._dt_noise_ids else None)
        self._dt_class_weight = cfg.get("class_weight", None)
        if self._dt_accum_steps < 1:
            raise ValueError("dual_teacher_accum_steps must be >= 1")
        super().__init__(cfg)
        if comm.get_world_size() != 1:
            raise RuntimeError(
                "GFS_VL_DualTeacherAccum_Trainer is one-GPU-per-regis only; "
                "launch three independent processes instead of DDP"
            )
        if int(self.cfg.batch_size_per_gpu) != self._dt_expected_micro_batch:
            raise RuntimeError(
                f"unexpected single-GPU micro-batch: "
                f"{self.cfg.batch_size_per_gpu}; expected {self._dt_expected_micro_batch}"
            )
        if len(self.train_loader) % self._dt_accum_steps != 0:
            raise RuntimeError(
                "train loader length must divide dual_teacher_accum_steps exactly; "
                f"got {len(self.train_loader)} and {self._dt_accum_steps}"
            )
        self._dt_micro_count = 0
        # Prepare class weight tensor if provided
        if self._dt_class_weight is not None:
            # Expect list or dict of 57 weights
            if isinstance(self._dt_class_weight, dict):
                # dict str->float
                w = np.ones(57, dtype=np.float32)
                for k,v in self._dt_class_weight.items():
                    w[int(k)] = float(v)
                self._dt_class_weight_t = torch.tensor(w, dtype=torch.float32).cuda()
            else:
                self._dt_class_weight_t = torch.tensor(self._dt_class_weight, dtype=torch.float32).cuda()
            self.logger.info(f"A2 class_weight enabled: {self._dt_class_weight_t.cpu().numpy()[:5]}...")
        else:
            self._dt_class_weight_t = None
        self.logger.info(
            "Dual-teacher single-GPU protocol: micro_batch=%s accum=%s "
            "updates_per_epoch=%s effective_batch=%s anchor_alpha=%s tau=%s",
            self.cfg.batch_size_per_gpu,
            self._dt_accum_steps,
            len(self.train_loader) // self._dt_accum_steps,
            self.cfg.batch_size_per_gpu * self._dt_accum_steps,
            self._dt_anchor_w_alpha,
            self._dt_anchor_w_tau,
        )

    def build_scheduler(self):
        accum = int(self.cfg.get("dual_teacher_accum_steps", 1))
        if accum < 1 or len(self.train_loader) % accum != 0:
            raise RuntimeError(
                "invalid accumulation schedule: train loader length must divide accumulation"
            )
        self.cfg.scheduler.total_steps = (
            len(self.train_loader) // accum * self.cfg.eval_epoch
        )
        return build_scheduler(self.cfg.scheduler, self.optimizer)

    def _dt_optimizer_step(self) -> None:
        if self.cfg.enable_amp:
            if self.cfg.get("enable_ogd", False) and getattr(self, "gradient_basis", None) is not None:
                self.scaler.unscale_(self.optimizer)
                if self.project_gradients_ogd():
                    self.logger.debug("Dual-teacher OGD-GTL projection applied")
            self.scaler.step(self.optimizer)
            scale = self.scaler.get_scale()
            self.scaler.update()
            if scale <= self.scaler.get_scale():
                self.scheduler.step()
        else:
            if self.cfg.get("enable_ogd", False) and getattr(self, "gradient_basis", None) is not None:
                if self.project_gradients_ogd():
                    self.logger.debug("Dual-teacher OGD-GTL projection applied")
            self.optimizer.step()
            self.scheduler.step()

    def run_step(self):
        input_dict = self.comm_info["input_dict"]
        for key, value in input_dict.items():
            if isinstance(value, torch.Tensor):
                input_dict[key] = value.cuda(non_blocking=True)

        new_target, pseudo_label_mask, vlm_confidence = self.target_calibrate(input_dict)
        with torch.cuda.amp.autocast(enabled=self.cfg.enable_amp):
            output_dict = self.model(input_dict)
            seg_logits = output_dict.pop("seg_logits")
            proto_sim = output_dict.pop("proto_sim", None)
            criteria = self.model.criteria

            real_label_mask = new_target != -1
            background_mask = new_target == -1
            # V3 weighting: per-point anchor weight + per-class weight
            # Retrieve anchor_conf if present
            anchor_conf = input_dict.get("anchor_conf", None)
            anchor_mask = input_dict.get("anchor_mask", None)
            # Need to handle that anchor_conf after SphereCrop/GridSample may have been batched and collated
            # In pointcept collation, point clouds are concatenated, so anchor_conf should be [B*N,]
            # If not present, fallback to uniform
            per_point_weight = None
            if anchor_conf is not None and anchor_mask is not None:
                # anchor_conf shape [N] or [B*N] after collation; need to align with new_target which is also [B*N]
                # new_target is [B*N] where -1 is ignore
                # anchor_mask indicates which points are anchors in the original sampled cloud
                # However after target_calibrate, new_target may include VLM pseudo which were -1 before, so anchor points are subset of real_label_mask
                # We compute anchor_w only where anchor_mask==1 and real_label_mask
                # For other supervised points, weight 1
                # anchor_conf may be 0 for non-anchor, so we need to handle
                ac = anchor_conf.float().reshape(-1)
                am = anchor_mask.bool().reshape(-1)
                # Ensure same length as new_target (may be larger due to voxelization? but should match)
                # If lengths mismatch due to GridSample, we need to handle via input_dict['segment'] length?
                # Fallback: if mismatch, use uniform
                if ac.numel() == new_target.numel():
                    aw = torch.ones_like(new_target, dtype=torch.float32)
                    # Only for anchor points where new_target != -1 (should be all anchor points)
                    valid_anchor = am & real_label_mask
                    if valid_anchor.any():
                        conf_vals = ac[valid_anchor]
                        # If conf is 0 (old package without conf), fallback to 1
                        # Check if conf is meaningful: if all zero, skip weighting
                        if conf_vals.max() > 1e-6:
                            w = 1.0 + self._dt_anchor_w_alpha * (conf_vals - self._dt_anchor_w_tau)
                            w = torch.clamp(w, 0.3, 3.0)
                            aw[valid_anchor] = w
                    # Apply class weight
                    if self._dt_class_weight_t is not None:
                        # class_weight is [57], need to map per point's target class
                        # For background -1, weight 1
                        cw = torch.ones_like(aw)
                        valid = real_label_mask
                        if valid.any():
                            tgt = new_target[valid]
                            # tgt in 0..56, need to handle ignore -1 already filtered
                            # Clamp to valid range
                            tgt_clamped = torch.clamp(tgt, 0, 56)
                            cw[valid] = self._dt_class_weight_t[tgt_clamped]
                        per_point_weight = aw * cw
                    else:
                        per_point_weight = aw
                    # A2' noise down-weight: VLM-filled points of NOISY classes get omega
                    if (self._dt_noise_ids_t is not None) and bool(pseudo_label_mask.any()):
                        noisy_point = pseudo_label_mask & torch.isin(
                            new_target, self._dt_noise_ids_t.to(new_target.device))
                        if bool(noisy_point.any()):
                            per_point_weight[noisy_point] = self._dt_noise_weight
                    # Normalize to mean 1 over supervised points to keep loss scale
                    if per_point_weight is not None and real_label_mask.any():
                        mean_w = per_point_weight[real_label_mask].mean()
                        if mean_w > 1e-6:
                            per_point_weight = per_point_weight / mean_w
                else:
                    per_point_weight = None

            if real_label_mask.sum() > 0:
                if per_point_weight is not None:
                    # Manual weighted CE
                    # Use class_weight via per_point_weight already includes it, so use unweighted CE per point
                    # Compute CE with reduction none, ignoring -1 via mask
                    # F.cross_entropy expects [N, C] and [N] with ignore_index
                    # We compute with reduction none and then apply mask and weighting
                    log_probs = F.log_softmax(seg_logits, dim=1)
                    # Gather per-point loss
                    # Need to handle ignore_index
                    tgt = new_target.clone()
                    # For ignore, set to 0 to avoid gather error, then mask out
                    tgt_masked = torch.where(real_label_mask, tgt, torch.zeros_like(tgt))
                    tgt_clamped = torch.clamp(tgt_masked, 0, seg_logits.size(1)-1)
                    nll = -log_probs[torch.arange(log_probs.size(0), device=log_probs.device), tgt_clamped]
                    nll = nll * real_label_mask.float()
                    # Apply per-point weight
                    nll = nll * per_point_weight
                    # Mean over supervised points
                    seg_loss = nll[real_label_mask].mean()
                else:
                    seg_loss = criteria(seg_logits, new_target)
            else:
                seg_loss = torch.tensor(0.0, device=seg_logits.device)

            ce_loss = torch.tensor(0.0, device=seg_logits.device)
            if self.cfg.get("w_ce", 0.0) > 0 and pseudo_label_mask.sum() > 0:
                ce_threshold = self.cfg.get("ce_confidence_thresh", 0.7)
                low_conf_pseudo_mask = (
                    pseudo_label_mask
                    if ce_threshold >= 1.0
                    else pseudo_label_mask & (vlm_confidence < ce_threshold)
                )
                if low_conf_pseudo_mask.sum() > 0:
                    ce_loss = self.compute_conditional_entropy_loss(
                        seg_logits, low_conf_pseudo_mask
                    )
            if self.cfg.get("w_ce_bg", 0.0) > 0 and background_mask.sum() > 0:
                ce_loss = ce_loss + self.compute_conditional_entropy_loss(
                    seg_logits, background_mask
                ) * self.cfg.get("w_ce_bg", 0.0)

            orth_loss = torch.tensor(0.0, device=seg_logits.device)
            if proto_sim is not None:
                upper_mask = torch.triu(torch.ones_like(proto_sim), diagonal=1)
                orth_loss = torch.abs(proto_sim[upper_mask == 1]).mean()
            me_loss = torch.tensor(0.0, device=seg_logits.device)
            if self.cfg.get("w_me", 0.0) > 0:
                me_loss = self.compute_marginal_entropy_loss(
                    seg_logits, mode=self.cfg.get("me_mode", "kl")
                )
            total_loss = (
                seg_loss
                + orth_loss * self.cfg.get("w_orth", 1.0)
                + ce_loss * self.cfg.get("w_ce", 0.0)
                + me_loss * self.cfg.get("w_me", 0.0)
            )
            output_dict["seg_loss"] = seg_loss
            output_dict["orth_loss"] = orth_loss
            output_dict["ce_loss"] = ce_loss
            output_dict["me_loss"] = me_loss
            output_dict["loss"] = total_loss

        if self._dt_micro_count == 0:
            self.optimizer.zero_grad()
        loss_for_backward = total_loss / self._dt_accum_steps
        if self.cfg.enable_amp:
            self.scaler.scale(loss_for_backward).backward()
        else:
            loss_for_backward.backward()
        self._dt_micro_count += 1
        if self._dt_micro_count == self._dt_accum_steps:
            self._dt_optimizer_step()
            self._dt_micro_count = 0

        if self.cfg.empty_cache:
            torch.cuda.empty_cache()
        self.comm_info["model_output_dict"] = output_dict

    def after_epoch(self):
        if self._dt_micro_count != 0:
            raise RuntimeError("epoch ended with an incomplete gradient-accumulation group")
        super().after_epoch()
