"""Isolated HOP3D extensions for the leak-free dual-teacher F2 experiment.

Nothing in this module changes the existing HOP3D source tree.  A config loads
it through ``custom_imports`` and receives two registrations:

* ``ScanNet200Dataset_DualTeacherAnchorTrain`` overlays Novel-only teacher
  anchors onto native Base labels before HOP3D's ordinary augmentation pipeline.
* ``GFS_VL_DualTeacherAccum_Trainer`` makes one-GPU / one-regis runs match the
  original four-GPU effective batch of 8 (micro-batch 2 × accumulation 4).

The module is intentionally fail-closed: a validation target package, targets
with Base labels, a partial train package, or multi-GPU invocation all fail
before a model update can occur.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import torch

import pointcept.utils.comm as comm
from pointcept.datasets.builder import DATASETS
from pointcept.datasets.scannet import ScanNet200Dataset_REGISTrain
from pointcept.engines.train import GFS_VL_Trainer, TRAINERS
from pointcept.utils.scheduler import build_scheduler


NUM_BASE = 12
NUM_TOTAL = 57
TARGET_SCHEMA = "dualteach_f2_anchor_target_v1"


def _scene_digest(scenes: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(scenes)).encode("utf-8")).hexdigest()


@DATASETS.register_module()
class ScanNet200Dataset_DualTeacherAnchorTrain(ScanNet200Dataset_REGISTrain):
    """Native HOP3D REGISTrain plus sparse, Novel-only dual-teacher anchors.

    Parent ``get_data`` already maps only Base semantic IDs to labels and appends
    registered Novel patches.  This subclass applies ``anchor`` *only* to an
    original point whose native label remains ``-1``.  Consequently Open3DIS
    cannot overwrite a Base label, while normal RegionPLC PS/AI still fills the
    unresolved background at every training step.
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
        if split != "train":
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
        if manifest.get("schema") != TARGET_SCHEMA or manifest.get("target_mode") != "f2_anchor":
            raise RuntimeError("dual-teacher manifest schema/mode mismatch")
        if manifest.get("split") != "train":
            raise RuntimeError("dual-teacher manifest is not a train package")
        provenance = manifest.get("label_provenance", {})
        if provenance.get("validation_gt_used") is not False:
            raise RuntimeError("dual-teacher manifest does not attest validation_gt_used=false")
        if provenance.get("novel_full_train_gt_used") is not False:
            raise RuntimeError("dual-teacher manifest does not attest novel_full_train_gt_used=false")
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

    def _dt_load_anchor(self, scene: str) -> np.ndarray:
        cached = self._dt_anchor_cache.get(scene)
        if cached is not None:
            self._dt_anchor_cache.move_to_end(scene)
            return cached
        path = self._dt_target_dir / f"{scene}.npz"
        try:
            with np.load(path, allow_pickle=False) as data:
                if str(data["schema"].item()) != TARGET_SCHEMA:
                    raise RuntimeError(f"{scene}: target schema mismatch")
                target_scene = str(data["scene_id"].item())
                anchor = np.asarray(data["anchor"], dtype=np.int16).reshape(-1)
        except Exception as exc:
            raise RuntimeError(f"cannot load dual-teacher target for {scene}: {exc}") from exc
        if target_scene != scene:
            raise RuntimeError(f"{scene}: target scene_id is {target_scene!r}")
        expected = int(self._dt_rows[scene]["n_points"])
        if anchor.size != expected:
            raise RuntimeError(f"{scene}: target length {anchor.size} != manifest {expected}")
        values = set(np.unique(anchor).tolist())
        if not values.issubset({-1, *range(NUM_BASE, NUM_TOTAL)}):
            raise RuntimeError(f"{scene}: anchor contains Base/out-of-range values")
        self._dt_anchor_cache[scene] = anchor
        if len(self._dt_anchor_cache) > self._dt_anchor_cache_size:
            self._dt_anchor_cache.popitem(last=False)
        return anchor

    def get_data(self, idx):
        data = super().get_data(idx)
        scene = str(data["name"])
        anchor = self._dt_load_anchor(scene)
        mask = np.asarray(data["mask"]).reshape(-1)
        segment = np.asarray(data["segment"], dtype=np.int32).reshape(-1)
        original_idx = np.flatnonzero(mask == 1)
        if original_idx.size != anchor.size:
            raise RuntimeError(
                f"{scene}: target has {anchor.size} original vertices but parent "
                f"dataset exposes {original_idx.size}"
            )
        # Parent REGISTrain appends registration patches after native scene points.
        # Fail instead of guessing if this ordering contract changes upstream.
        if not np.array_equal(original_idx, np.arange(anchor.size)):
            raise RuntimeError(f"{scene}: original-point ordering contract changed")
        original_segment = segment[: anchor.size]
        use_anchor = (original_segment < 0) & (anchor >= NUM_BASE)
        original_segment[use_anchor] = anchor[use_anchor].astype(np.int32)
        segment[: anchor.size] = original_segment
        data["segment"] = segment
        return data


@TRAINERS.register_module()
class GFS_VL_DualTeacherAccum_Trainer(GFS_VL_Trainer):
    """GFS-VL trainer with exact effective-batch accumulation for one GPU.

    Original formal HOP3D used 4 GPUs × local batch 2 = global batch 8.  The
    new protocol uses one independent GPU per registration, so this class uses
    local batch 2 and four micro-batches per optimizer/scheduler update.  With
    the ScanNet200 1201-scene train split and ``drop_last=True`` that gives
    600 micro-batches / 150 updates per epoch, exactly matching the formal
    four-GPU update count.
    """

    def __init__(self, cfg):
        self._dt_accum_steps = int(cfg.get("dual_teacher_accum_steps", 1))
        self._dt_expected_micro_batch = int(cfg.get("dual_teacher_expected_micro_batch", 2))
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
                "unexpected single-GPU micro-batch: "
                f"{self.cfg.batch_size_per_gpu}; expected {self._dt_expected_micro_batch}"
            )
        if len(self.train_loader) % self._dt_accum_steps != 0:
            raise RuntimeError(
                "train loader length must divide dual_teacher_accum_steps exactly; "
                f"got {len(self.train_loader)} and {self._dt_accum_steps}"
            )
        self._dt_micro_count = 0
        self.logger.info(
            "Dual-teacher single-GPU protocol: micro_batch=%s accum=%s "
            "updates_per_epoch=%s effective_batch=%s",
            self.cfg.batch_size_per_gpu,
            self._dt_accum_steps,
            len(self.train_loader) // self._dt_accum_steps,
            self.cfg.batch_size_per_gpu * self._dt_accum_steps,
        )

    def build_scheduler(self):
        """Use optimizer updates, not micro-batches, for schedule normalization."""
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
            if real_label_mask.sum() > 0:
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
