"""
Trainer

Author: Zhaochong An (anzhaochong@outlook.com)
Please cite our work if the code is helpful to you.
"""

import os
import sys
import weakref
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data
from functools import partial
import numpy as np
from collections import OrderedDict

if sys.version_info >= (3, 10):
    from collections.abc import Iterator
else:
    from collections import Iterator
from tensorboardX import SummaryWriter

from .defaults import create_ddp_model, worker_init_fn
from .hooks import HookBase, build_hooks
import pointcept.utils.comm as comm
from pointcept.datasets import build_dataset, point_collate_fn, collate_fn
from pointcept.models import build_model
from pointcept.models.utils.structure import Point
from pointcept.utils.logger import get_root_logger
from pointcept.utils.optimizer import build_optimizer
from pointcept.utils.scheduler import build_scheduler
from pointcept.utils.events import EventStorage, ExceptionWriter
from pointcept.utils.registry import Registry

from pcseg.config import (
    cfg,
    cfg_from_list,
    cfg_from_yaml_file,
)
from pathlib import Path
from pointcept.models.PLA.pcseg.models.text_networks import (
    load_text_embedding_from_encoder,
    load_text_embedding_from_path,
)
from pointcept.models.PLA.pcseg.models import (
    build_vision_network,
    build_text_network,
)
import torch.distributed as dist

TRAINERS = Registry("trainers")


class TrainerBase:
    def __init__(self) -> None:
        self.hooks = []
        self.epoch = 0
        self.start_epoch = 0
        self.max_epoch = 0
        self.max_iter = 0
        self.comm_info = dict()
        self.data_iterator: Iterator = enumerate([])
        self.storage: EventStorage
        self.writer: SummaryWriter

    def register_hooks(self, hooks) -> None:
        hooks = build_hooks(hooks)
        for h in hooks:
            assert isinstance(h, HookBase)
            # To avoid circular reference, hooks and trainer cannot own each other.
            # This normally does not matter, but will cause memory leak if the
            # involved objects contain __del__:
            # See http://engineering.hearsaysocial.com/2013/06/16/circular-references-in-python/
            h.trainer = weakref.proxy(self)
        self.hooks.extend(hooks)

    def train(self):
        with EventStorage() as self.storage:
            # => before train
            self.before_train()
            for self.epoch in range(self.start_epoch, self.max_epoch):
                # => before epoch
                self.before_epoch()
                # => run_epoch
                for (
                    self.comm_info["iter"],
                    self.comm_info["input_dict"],
                ) in self.data_iterator:
                    # => before_step
                    self.before_step()
                    # => run_step
                    self.run_step()
                    # => after_step
                    self.after_step()
                # => after epoch
                self.after_epoch()
            # => after train
            self.after_train()

    def before_train(self):
        for h in self.hooks:
            h.before_train()

    def before_epoch(self):
        for h in self.hooks:
            h.before_epoch()

    def before_step(self):
        for h in self.hooks:
            h.before_step()

    def run_step(self):
        raise NotImplementedError

    def after_step(self):
        for h in self.hooks:
            h.after_step()

    def after_epoch(self):
        for h in self.hooks:
            h.after_epoch()
        self.storage.reset_histories()

    def after_train(self):
        # Sync GPU before running train hooks
        comm.synchronize()
        for h in self.hooks:
            h.after_train()
        if comm.is_main_process():
            self.writer.close()


@TRAINERS.register_module("DefaultTrainer")
class Trainer(TrainerBase):
    def __init__(self, cfg):
        super(Trainer, self).__init__()
        self.epoch = 0
        self.start_epoch = 0
        self.max_epoch = cfg.eval_epoch
        self.best_metric_value = -torch.inf
        self.logger = get_root_logger(
            log_file=os.path.join(cfg.save_path, "train.log"),
            file_mode="a" if cfg.resume else "w",
        )
        self.logger.info("=> Loading config ...")
        self.cfg = cfg
        self.logger.info(f"Save path: {cfg.save_path}")
        self.logger.info(f"Config:\n{cfg.pretty_text}")
        self.logger.info("=> Building model ...")
        self.model = self.build_model()
        self.logger.info("=> Building writer ...")
        self.writer = self.build_writer()
        self.logger.info("=> Building train dataset & dataloader ...")
        self.train_loader = self.build_train_loader()
        self.logger.info("=> Building val dataset & dataloader ...")
        self.val_loader = self.build_val_loader()
        self.logger.info("=> Building optimize, scheduler, scaler(amp) ...")
        self.optimizer = self.build_optimizer()
        self.scheduler = self.build_scheduler()
        self.scaler = self.build_scaler()
        self.logger.info("=> Building hooks ...")
        self.register_hooks(self.cfg.hooks)

    def train(self):
        with EventStorage() as self.storage, ExceptionWriter():
            # => before train
            self.before_train()
            self.logger.info(
                ">>>>>>>>>>>>>>>> Start Training >>>>>>>>>>>>>>>>"
            )
            for self.epoch in range(self.start_epoch, self.max_epoch):
                # => before epoch
                # TODO: optimize to iteration based
                if comm.get_world_size() > 1:
                    self.train_loader.sampler.set_epoch(self.epoch)
                self.model.train()
                self.data_iterator = enumerate(self.train_loader)
                self.before_epoch()
                # => run_epoch
                for (
                    self.comm_info["iter"],
                    self.comm_info["input_dict"],
                ) in self.data_iterator:
                    # => before_step
                    self.before_step()
                    # => run_step
                    self.run_step()
                    # => after_step
                    self.after_step()
                # => after epoch
                self.after_epoch()
            # => after train
            self.after_train()

    def run_step(self):
        input_dict = self.comm_info["input_dict"]
        for key in input_dict.keys():
            if isinstance(input_dict[key], torch.Tensor):
                input_dict[key] = input_dict[key].cuda(non_blocking=True)
        with torch.cuda.amp.autocast(enabled=self.cfg.enable_amp):
            output_dict = self.model(input_dict)
            loss = output_dict["loss"]
        self.optimizer.zero_grad()
        if self.cfg.enable_amp:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)

            # When enable amp, optimizer.step call are skipped if the loss scaling factor is too large.
            # Fix torch warning scheduler step before optimizer step.
            scaler = self.scaler.get_scale()
            self.scaler.update()
            if scaler <= self.scaler.get_scale():
                self.scheduler.step()
        else:
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()
        if self.cfg.empty_cache:
            torch.cuda.empty_cache()
        self.comm_info["model_output_dict"] = output_dict

    def after_epoch(self):
        for h in self.hooks:
            h.after_epoch()
        self.storage.reset_histories()
        if self.cfg.empty_cache_per_epoch:
            torch.cuda.empty_cache()

    def build_model(self):
        model = build_model(self.cfg.model)
        if self.cfg.sync_bn:
            model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        n_parameters = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        self.logger.info(f"Num params: {n_parameters}")
        model = create_ddp_model(
            model.cuda(),
            broadcast_buffers=False,
            find_unused_parameters=self.cfg.find_unused_parameters,
        )
        return model

    def build_writer(self):
        writer = (
            SummaryWriter(self.cfg.save_path)
            if comm.is_main_process()
            else None
        )
        self.logger.info(
            f"Tensorboard writer logging dir: {self.cfg.save_path}"
        )
        return writer

    def build_train_loader(self):
        train_data = build_dataset(self.cfg.data.train)

        if comm.get_world_size() > 1:
            train_sampler = torch.utils.data.distributed.DistributedSampler(
                train_data
            )
        else:
            train_sampler = None

        init_fn = (
            partial(
                worker_init_fn,
                num_workers=self.cfg.num_worker_per_gpu,
                rank=comm.get_rank(),
                seed=self.cfg.seed,
            )
            if self.cfg.seed is not None
            else None
        )

        train_loader = torch.utils.data.DataLoader(
            train_data,
            batch_size=self.cfg.batch_size_per_gpu,
            shuffle=(train_sampler is None),
            num_workers=self.cfg.num_worker_per_gpu,
            sampler=train_sampler,
            collate_fn=partial(point_collate_fn, mix_prob=self.cfg.mix_prob),
            pin_memory=True,
            worker_init_fn=init_fn,
            drop_last=True,
            persistent_workers=(
                False if self.cfg.num_worker_per_gpu == 0 else True
            ),
        )
        return train_loader

    def build_val_loader(self):
        val_loader = None
        if self.cfg.evaluate:
            val_data = build_dataset(self.cfg.data.val)
            if comm.get_world_size() > 1:
                val_sampler = torch.utils.data.distributed.DistributedSampler(
                    val_data
                )
            else:
                val_sampler = None
            val_loader = torch.utils.data.DataLoader(
                val_data,
                batch_size=self.cfg.batch_size_val_per_gpu,
                shuffle=False,
                num_workers=self.cfg.num_worker_per_gpu,
                pin_memory=True,
                sampler=val_sampler,
                collate_fn=collate_fn,
            )
        return val_loader

    def build_optimizer(self):
        return build_optimizer(
            self.cfg.optimizer, self.model, self.cfg.param_dicts
        )

    def build_scheduler(self):
        assert hasattr(self, "optimizer")
        assert hasattr(self, "train_loader")
        self.cfg.scheduler.total_steps = (
            len(self.train_loader) * self.cfg.eval_epoch
        )
        return build_scheduler(self.cfg.scheduler, self.optimizer)

    def build_scaler(self):
        scaler = torch.cuda.amp.GradScaler() if self.cfg.enable_amp else None
        return scaler


@TRAINERS.register_module("GFS_VL_Trainer")
class GFS_VL_Trainer(Trainer):
    """
    Trainer for generalized few-shot 3D point cloud segmentation.
    """

    def __init__(self, cfg):
        """Initialize the trainer and build the 3D VLM."""
        super().__init__(cfg)
        self.build_zero_shot_model()

    def build_zero_shot_model(self):
        """
        Build the 3D VLM model used for pseudo-label generation.
        """
        cfg_file = "./pointcept/models/PLA/tools/cfgs/scannet200_models/zs/spconv_clip_caption_openscene.yaml"
        self.VLM_3D_cfg = cfg_from_yaml_file(cfg_file, cfg)

        # Combine base and novel class names for the 3D VLM model
        cfg.CLASS_NAMES = (
            self.train_loader.dataset.base_class_names
            + self.train_loader.dataset.novel_class_names
        )
        self.num_class = self.cfg.data.num_base_novels

        # Configure experiment tag and group path
        cfg.TAG = Path(cfg_file).stem
        cfg.EXP_GROUP_PATH = "/".join(cfg_file.split("/")[1:-1])

        # Update configuration for text embedding extraction
        cfg_from_list(["TEXT_ENCODER.EXTRACT_EMBED", True], cfg)

        logger = self.logger
        # Build text embedding if specified
        if cfg.get("TEXT_ENCODER", None) or cfg.MODEL.TASK_HEAD.get(
            "TEXT_EMBED", None
        ):
            text_encoder = build_text_network(cfg.TEXT_ENCODER).cuda()
            if (
                cfg.get("TEXT_ENCODER", None)
                and cfg.TEXT_ENCODER.EXTRACT_EMBED
            ):
                text_embed = load_text_embedding_from_encoder(
                    cfg.TEXT_ENCODER, text_encoder, logger
                )
            else:
                text_embed = load_text_embedding_from_path(
                    cfg.MODEL.TASK_HEAD.TEXT_EMBED, logger
                )
            cfg.MODEL.TASK_HEAD.TEXT_EMBED.CHANNEL = text_embed.shape[1]
            cfg.MODEL.TASK_HEAD.TEXT_EMBED.NUM_CLASS = text_embed.shape[0]
            if cfg.MODEL.get("ADAPTER", False):
                cfg.MODEL.ADAPTER.TEXT_DIM = text_embed.shape[1]
        else:
            text_embed = None

        # Build the 3D VLM model
        self.VLM_3D = build_vision_network(
            model_cfg=cfg.MODEL,
            num_class=cfg.CLASS_NAMES,
            dataset=cfg.DATA_CONFIG,
        )
        self.VLM_3D.load_params_from_file(
            filename=self.cfg.vlm_3d_weight,
            logger=logger,
            epoch_id=None,
            to_cpu=False,
        )

        # Set the classification head with text embeddings if available
        if text_embed is not None:
            self.VLM_3D.task_head.set_cls_head_with_text_embed(text_embed)

        self.VLM_3D.cuda()
        self.VLM_3D.eval()
        # Freeze parameters of the 3D VLM model
        for param in self.VLM_3D.parameters():
            param.requires_grad = False

    def extract_3d_vlm_proto(self, regis_val_loader):
        """
        Compute novel classes prototypes using the 3D VLM.
        """
        num_novel = self.cfg.data.num_base_novels - self.cfg.data.num_bases
        average_features = torch.zeros(num_novel, 512, device="cuda")
        class_counts = torch.zeros(num_novel, device="cuda")

        if comm.is_main_process():
            for input_dict in regis_val_loader:
                # Transfer all tensor inputs to CUDA
                for key, value in input_dict.items():
                    if isinstance(value, torch.Tensor):
                        input_dict[key] = value.cuda(non_blocking=True)

                with torch.no_grad():
                    # Construct input for 3D VLM model and obtain features
                    data_dict = self.construct_3D_vlm_input(input_dict)
                    output_dict = self.VLM_3D(data_dict)
                    vlm_feats = output_dict["all_feats"]

                    # Process each unique class (skip background: -1)
                    for class_id in input_dict["segment"].unique():
                        class_id = class_id.item()
                        if class_id == -1:
                            continue
                        assert class_id >= self.cfg.data.num_bases
                        class_mask = input_dict["segment"] == class_id
                        class_features = vlm_feats[class_mask]
                        idx = class_id - self.cfg.data.num_bases
                        average_features[idx] += class_features.sum(dim=0)
                        class_counts[idx] += class_features.size(0)

            # Verify each novel class has at least one sample
            assert torch.all(class_counts > 0)
            # Normalize to get the average feature per class
            average_features = average_features / class_counts.unsqueeze(1)

        # Broadcast the computed prototypes to all processes in distributed training
        if comm.get_world_size() > 1:
            dist.broadcast(average_features, src=0)
        return average_features

    def build_model(self):
        """
        Construct the model, convert it for DDP if needed,
        and load pre-trained weights.
        """
        model = build_model(self.cfg.model)
        if self.cfg.sync_bn:
            model = nn.SyncBatchNorm.convert_sync_batchnorm(model)

        n_parameters = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        self.logger.info(f"Num params: {n_parameters}")

        model = create_ddp_model(
            model.cuda(),
            broadcast_buffers=False,
            find_unused_parameters=self.cfg.find_unused_parameters,
        )

        # Load pre-trained weights if available
        if os.path.isfile(self.cfg.weight):
            self.logger.info(f"Loading weight at: {self.cfg.weight}")
            checkpoint = torch.load(self.cfg.weight)
            weight = OrderedDict()
            for key, value in checkpoint["state_dict"].items():
                if key.startswith("module."):
                    if comm.get_world_size() == 1:
                        key = key[7:]  # Remove 'module.' for single GPU
                else:
                    if comm.get_world_size() > 1:
                        key = (
                            "module." + key
                        )  # Prepend 'module.' for multi-GPU
                weight[key] = value
            strict = (
                self.cfg.load_strict if "load_strict" in self.cfg else True
            )
            missing_keys, unexpected_keys = model.load_state_dict(
                weight, strict=strict
            )
            self.logger.info(
                f"=> Loaded weight '{self.cfg.weight}' (epoch {checkpoint['epoch']})"
            )
            self.logger.info(
                f"=> missing_keys {missing_keys}, unexpected_keys {unexpected_keys}"
            )

        return model

    def train(self):
        """
        Main training loop for generalized few-shot learning. Iterates over multiple
        registration datasets and trains the segmentation model accordingly.
        """
        for self.regis_str in self.cfg.regis_train_list:
            # Retrieve registration dataset configuration
            if hasattr(self.cfg.data, self.regis_str):
                val_data_cfg = getattr(self.cfg.data, self.regis_str)
            else:
                raise AttributeError(
                    f"{self.regis_str} not found in self.cfg.data"
                )
            val_data = build_dataset(val_data_cfg)
            regis_val_loader = torch.utils.data.DataLoader(
                val_data,
                batch_size=1,
                shuffle=False,
                num_workers=self.cfg.num_worker_per_gpu,
                pin_memory=True,
                sampler=None,
                collate_fn=collate_fn,
            )

            # Extract 3D VLM feature prototypes on novel classes from current registration set
            self.vlm_novel_proto = self.extract_3d_vlm_proto(regis_val_loader)

            # Update the training dataset configuration
            self.cfg.data.train.k_shot = self.cfg.k_shot
            self.cfg.data.train.seed = val_data_cfg["seed"]
            self.cfg.data.train.nb_mix_blks = self.cfg.nb_mix_blks
            self.train_loader = self.build_train_loader()

            # Execute the training loop for the current registration dataset
            with EventStorage() as self.storage, ExceptionWriter():
                self.before_train()
                self.logger.info(
                    ">>>>>>>>>>>>>>>> Start Training >>>>>>>>>>>>>>>>"
                )
                for self.epoch in range(self.start_epoch, self.max_epoch):
                    if comm.get_world_size() > 1:
                        self.train_loader.sampler.set_epoch(self.epoch)
                    self.model.train()
                    self.data_iterator = enumerate(self.train_loader)
                    self.before_epoch()
                    for (
                        self.comm_info["iter"],
                        self.comm_info["input_dict"],
                    ) in self.data_iterator:
                        self.before_step()
                        self.run_step()
                        self.after_step()
                    self.after_epoch()
                self.after_train()

        # If using multiple registration datasets, log the final evaluation metrics
        if comm.is_main_process() and len(self.cfg.regis_train_list) > 1:
            class_names = (
                self.train_loader.dataset.base_class_names
                + self.train_loader.dataset.novel_class_names
            )
            mean_mIoUs = self.hooks[-1].mean_mIoUs / len(
                self.hooks[-1].mean_iou_list
            )
            mIoU_val, base_mIoU, novel_mIoU, hm_mIoU = mean_mIoUs
            self.logger.info(
                f"Final Eval result from {self.cfg.regis_train_list}: mIoU: {mIoU_val:.4f}, "
                f"BASE: {base_mIoU:.4f}, NOVEL: {novel_mIoU:.4f}, hm_mIoU: {hm_mIoU:.4f}"
            )
            # Log class-wise IoU results
            stack_iou = np.mean(
                np.stack(self.hooks[-1].mean_iou_list, axis=0), axis=0
            )
            for i, iou in enumerate(stack_iou):
                self.logger.info(
                    f"Class_{i} - {class_names[i]} Final Result: iou {iou:.4f}"
                )

    def run_step(self):
        """
        Execute a single training step:
          - Calibrate target labels using the 3D VLM.
          - Forward pass through the segmentation model.
          - Compute loss and update model parameters.
        """
        input_dict = self.comm_info["input_dict"]
        # Move tensor inputs to GPU
        for key, value in input_dict.items():
            if isinstance(value, torch.Tensor):
                input_dict[key] = value.cuda(non_blocking=True)

        # Calibrate target labels based on 3D VLM predictions
        new_target = self.target_calibrate(input_dict)

        with torch.cuda.amp.autocast(enabled=self.cfg.enable_amp):
            output_dict = self.model(input_dict)
            seg_logits = output_dict.pop("seg_logits")
            criteria = (
                self.model.module.criteria
                if comm.get_world_size() > 1
                else self.model.criteria
            )
            loss = criteria(seg_logits, new_target)
            output_dict["loss"] = loss

        self.optimizer.zero_grad()
        if self.cfg.enable_amp:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            # Adjust the scheduler if loss scaling factor remains unchanged
            scaler = self.scaler.get_scale()
            self.scaler.update()
            if scaler <= self.scaler.get_scale():
                self.scheduler.step()
        else:
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

        if self.cfg.empty_cache:
            torch.cuda.empty_cache()
        self.comm_info["model_output_dict"] = output_dict

    def pseudo_label_selection(
        self, all_pred_cloud, all_feat_cloud, offset, ps_thresh=0.6
    ):
        """
        Filter raw 3D VLM predictions based on prototype similarity.

        Args:
            all_pred_cloud (Tensor): Raw 3D VLM predictions for all points.
            all_feat_cloud (Tensor): Feature vectors for all points.
            offset (list): Batch offsets indicating point indices.
            ps_thresh (float): Cosine similarity threshold for filtering.

        Returns:
            Tensor: Filtered 3D VLM predictions.
        """
        filtered_preds = []
        # Process each batch using provided offsets
        for start_idx, end_idx in zip([0] + offset[:-1], offset):
            class_prototypes = {}
            pred_cloud = all_pred_cloud[start_idx:end_idx].clone()
            feat_cloud = all_feat_cloud[start_idx:end_idx].clone()

            # Calculate mean feature for each predicted class in the batch
            for class_id in pred_cloud.unique():
                class_mask = pred_cloud == class_id
                class_prototypes[class_id.item()] = feat_cloud[
                    class_mask
                ].mean(dim=0)

            # Filter predictions based on similarity with 3D VLM prototypes
            for class_id, proto in class_prototypes.items():
                if class_id < self.cfg.data.num_bases:
                    # Ignore base classes
                    pred_cloud[pred_cloud == class_id] = -1
                else:
                    novel_proto = self.vlm_novel_proto[
                        class_id - self.cfg.data.num_bases
                    ]
                    similarity = torch.cosine_similarity(
                        proto, novel_proto, dim=0
                    )
                    if similarity < ps_thresh:
                        self.logger.info(
                            f"=> Filtering class {class_id}, similarity {similarity}"
                        )
                        pred_cloud[pred_cloud == class_id] = -1

            filtered_preds.append(pred_cloud)

        return torch.cat(filtered_preds, dim=0)

    @torch.no_grad()
    def target_calibrate(self, input_dict):
        """
        Calibrate the segmentation target labels using 3D VLM and few-shot data.
        """
        data_dict = self.construct_3D_vlm_input(input_dict)
        ret_dict = self.VLM_3D(data_dict)
        return self.target_calibrate_from_vlm_ret(input_dict, ret_dict)

    @torch.no_grad()
    def target_calibrate_from_vlm_ret(self, input_dict, ret_dict):
        """
        Baseline pseudo-label calibration from a precomputed 3D VLM result.
        RCPL reuses this helper so it can keep baseline hard pseudo-labels
        while adding partial-label supervision only where baseline is unsure.
        """
        label = input_dict["segment"].clone()
        bg_label_mask = label == -1  # Default background label

        prediction = ret_dict["seg_preds"].clone()
        # Filter predictions using prototype similarity
        prediction = self.pseudo_label_selection(
            prediction,
            ret_dict["all_feats"],
            input_dict["offset"].tolist(),
            ps_thresh=self.cfg.ps_thresh,
        )

        # Adaptive Infilling to further refine the pseudo-labels
        offset = input_dict["offset"].tolist()
        new_predictions = []
        # Process each batch of points
        for start_idx, end_idx in zip([0] + offset[:-1], offset):
            current_prototypes = {}
            pred_cloud = prediction[start_idx:end_idx].clone()
            feat_cloud = ret_dict["all_feats"][start_idx:end_idx].clone()
            cur_label = label[start_idx:end_idx].clone()
            cur_bg_mask = bg_label_mask[start_idx:end_idx]
            bg_pred_cloud = pred_cloud[cur_bg_mask]
            bg_feat_cloud = feat_cloud[cur_bg_mask]

            if "mask" in input_dict:
                noda_mask = input_dict["mask"][start_idx:end_idx].clone()

            # Compute prototypes for each novel class present in the background region
            for class_id in bg_pred_cloud.unique():
                if class_id < 0:
                    continue
                assert class_id >= self.cfg.data.num_bases
                class_features = bg_feat_cloud[bg_pred_cloud == class_id]
                current_prototypes[class_id.item()] = class_features.mean(
                    dim=0
                )

            updated_prototypes = []
            updated_class_ids = []
            # Prepare updated prototypes for all novel classes
            for class_id in range(
                self.cfg.data.num_bases, self.cfg.data.num_base_novels
            ):
                if class_id in current_prototypes:
                    updated_prototypes.append(current_prototypes[class_id])
                else:
                    updated_prototypes.append(
                        self.vlm_novel_proto[
                            class_id - self.cfg.data.num_bases
                        ].clone()
                    )
                updated_class_ids.append(class_id)
            updated_prototypes = torch.stack(updated_prototypes)

            # Identify points with unassigned labels (-1) for refinement
            if "mask" in input_dict:
                mask_neg_one = (
                    (pred_cloud == -1) & (cur_label == -1) & (noda_mask == 1)
                )
            else:
                mask_neg_one = (pred_cloud == -1) & (cur_label == -1)
            feat_neg_one = feat_cloud[mask_neg_one]

            # Compute cosine similarity between these features and the updated prototypes
            refined_labels = pred_cloud.clone()
            if feat_neg_one.shape[0] > 0:
                similarities = torch.cosine_similarity(
                    feat_neg_one[:, None, :],
                    updated_prototypes[None, :, :],
                    dim=-1,
                )
                max_similarity, max_class_idx = similarities.max(dim=1)
                refined_labels[mask_neg_one] = torch.where(
                    max_similarity >= self.cfg.ai_thresh,
                    torch.tensor(updated_class_ids, device=pred_cloud.device)[
                        max_class_idx
                    ],
                    -1,  # Retain -1 if below threshold
                )
            new_predictions.append(refined_labels)

        # Merge predictions from all batches and update background regions in the original label
        prediction = torch.cat(new_predictions, dim=0)
        label_one_hot = label.clone()
        label_one_hot[bg_label_mask] = prediction[bg_label_mask]

        return label_one_hot

    def construct_3D_vlm_input(self, input_dict):
        """
        Construct the input dictionary required for 3D VLM.
        """
        xyz = input_dict["coord"]
        rgb = input_dict["color"]  # Colors normalized to [-1, 1]

        # Adjust RGB if not normalized
        if not self.VLM_3D_cfg.DATA_CONFIG.DATA_PROCESSOR.rgb_norm:
            rgb = (rgb + 1) * 127.5

        data_dict = {
            "points_xyz": xyz,
            "rgb": rgb,
            "pc_count": xyz.shape[0],
        }
        # Scale coordinates for voxelization
        xyz_voxel_scale = (
            xyz * self.VLM_3D_cfg.DATA_CONFIG.DATA_PROCESSOR.voxel_scale
        )
        xyz_voxel_scale = xyz_voxel_scale - xyz_voxel_scale.min(0).values
        data_dict["points_xyz_voxel_scale"] = xyz_voxel_scale

        # Prepare features: use RGB and/or coordinates as needed
        if self.VLM_3D_cfg.DATA_CONFIG.DATA_PROCESSOR.rgb_as_feat:
            data_dict["feats"] = data_dict["rgb"]

        if self.VLM_3D_cfg.DATA_CONFIG.DATA_PROCESSOR.xyz_as_feat:
            if "feats" in data_dict:
                data_dict["feats"] = torch.cat(
                    (data_dict["feats"], data_dict["points_xyz"]), dim=1
                )
            else:
                data_dict["feats"] = data_dict["points_xyz"]

        # Process offsets to generate indexed voxel coordinates
        result = []
        start = 0
        for i, end in enumerate(input_dict["offset"]):
            slice_xyz = data_dict["points_xyz_voxel_scale"][start:end]
            # Prepend batch index to each point coordinate
            indexed_points = torch.cat(
                [
                    torch.full(
                        (slice_xyz.shape[0], 1),
                        i,
                        dtype=torch.int64,
                        device=slice_xyz.device,
                    ),
                    slice_xyz.to(torch.int64),
                ],
                dim=-1,
            )
            result.append(indexed_points)
            start = end

        data_dict["points_xyz_voxel_scale"] = torch.cat(result, dim=0)

        # Determine the spatial shape for the voxel grid
        data_dict["spatial_shape"] = torch.clamp(
            (data_dict["points_xyz_voxel_scale"].max(0).values[1:] + 1),
            min=self.VLM_3D_cfg.DATA_CONFIG.MIN_SPATIAL_SCALE,
        )
        data_dict["batch_idxs"] = data_dict["points_xyz_voxel_scale"][:, 0].to(
            torch.int32
        )

        batch_size = len(input_dict["offset"])
        if batch_size == 1:
            data_dict["offsets"] = torch.tensor(
                [0, data_dict["batch_idxs"].shape[0]], dtype=torch.int32
            )
        else:
            data_dict["offsets"] = torch.cumsum(
                torch.bincount(data_dict["batch_idxs"] + 1).to(torch.int32),
                dim=0,
            )
            assert len(data_dict["offsets"]) == batch_size + 1

        data_dict["batch_size"] = batch_size
        return data_dict


@TRAINERS.register_module("GFS_VL_LPHR_Trainer")
class GFS_VL_LPHR_Trainer(GFS_VL_Trainer):
    """
    Language-Prototype Head Registration lite trainer.

    This variant keeps the original GFS-VL pseudo-label calibration unchanged.
    Before each regis split starts training, it registers the novel classifier
    head with support prototypes extracted in the segmentor feature space.
    """

    def extract_segmentor_support_proto(self, regis_val_loader):
        model = self.model.module if comm.get_world_size() > 1 else self.model
        num_novel = self.cfg.data.num_base_novels - self.cfg.data.num_bases
        feat_dim = model.novel_seg_head.in_features
        proto_sum = torch.zeros(num_novel, feat_dim, device="cuda")
        counts = torch.zeros(num_novel, device="cuda")
        base_max_sum = torch.zeros(num_novel, device="cuda")
        novel_true_sum = torch.zeros(num_novel, device="cuda")
        sample_counts = torch.zeros(num_novel, device="cuda")

        model_was_training = model.training
        model.eval()
        with torch.no_grad():
            for input_dict in regis_val_loader:
                for key, value in input_dict.items():
                    if isinstance(value, torch.Tensor):
                        input_dict[key] = value.cuda(non_blocking=True)

                point = Point(input_dict)
                point = model.backbone(point)
                feat = point.feat if isinstance(point, Point) else point
                segment = input_dict["segment"]
                logits = torch.cat(
                    [model.seg_head(feat), model.novel_seg_head(feat)], dim=1
                )

                for class_id in segment.unique():
                    class_id = class_id.item()
                    if class_id < self.cfg.data.num_bases:
                        continue
                    novel_idx = class_id - self.cfg.data.num_bases
                    if novel_idx < 0 or novel_idx >= num_novel:
                        continue
                    class_mask = segment == class_id
                    class_feat = feat[class_mask]
                    if class_feat.numel() == 0:
                        continue
                    proto_sum[novel_idx] += class_feat.sum(dim=0)
                    counts[novel_idx] += class_feat.shape[0]
                    class_logits = logits[class_mask]
                    base_max = class_logits[:, : self.cfg.data.num_bases].max(
                        dim=1
                    ).values
                    novel_true = class_logits[:, class_id]
                    base_max_sum[novel_idx] += base_max.sum()
                    novel_true_sum[novel_idx] += novel_true.sum()
                    sample_counts[novel_idx] += class_logits.shape[0]

        if comm.get_world_size() > 1:
            dist.all_reduce(proto_sum)
            dist.all_reduce(counts)
            dist.all_reduce(base_max_sum)
            dist.all_reduce(novel_true_sum)
            dist.all_reduce(sample_counts)

        if model_was_training:
            model.train()

        return proto_sum, counts, base_max_sum, novel_true_sum, sample_counts

    def register_lphr_novel_head(self, regis_val_loader):
        model = self.model.module if comm.get_world_size() > 1 else self.model
        if not hasattr(model, "novel_seg_head") or not hasattr(model, "seg_head"):
            self.logger.warning("LPHR skipped: model has no GFS-VL heads")
            return

        (
            proto_sum,
            counts,
            base_max_sum,
            novel_true_sum,
            sample_counts,
        ) = self.extract_segmentor_support_proto(regis_val_loader)
        valid = counts > 0
        if not torch.any(valid):
            self.logger.warning("LPHR skipped: no valid novel support features")
            return

        support_proto = torch.zeros_like(proto_sum)
        support_proto[valid] = proto_sum[valid] / counts[valid].unsqueeze(1)
        support_proto = F.normalize(support_proto, dim=1)
        self.lphr_support_proto = support_proto.detach()
        self.lphr_support_valid = valid.detach()
        support_margin = torch.zeros_like(counts)
        support_margin[valid] = (
            novel_true_sum[valid] - base_max_sum[valid]
        ) / sample_counts[valid].clamp_min(1.0)
        self.lphr_support_counts = counts.detach()
        self.lphr_support_margin = support_margin.detach()

        base_weight = model.seg_head.weight.detach()
        base_norm = base_weight.norm(dim=1).mean().clamp_min(1e-6)
        current_weight = model.novel_seg_head.weight.detach().clone()
        current_weight[valid] = support_proto[valid] * base_norm
        model.novel_seg_head.weight.data.copy_(current_weight)
        support_margin = self.compute_lphr_support_margin(regis_val_loader)
        self.lphr_support_margin = support_margin.detach()

        with torch.no_grad():
            novel_norm = model.novel_seg_head.weight.norm(dim=1)
            valid_ratio = valid.float().mean().item()
            reliable_weight = self.get_lphr_anchor_class_weight(
                model.novel_seg_head.weight.device
            )
            reliable_mean = (
                reliable_weight[valid].mean().item()
                if reliable_weight is not None
                else 1.0
            )
            self.logger.info(
                "LPHR head registration: regis=%s valid_ratio=%.4f "
                "base_norm=%.6f novel_norm_mean=%.6f novel_norm_min=%.6f "
                "novel_norm_max=%.6f reliable_weight_mean=%.6f"
                % (
                    self.regis_str,
                    valid_ratio,
                    base_norm.item(),
                    novel_norm.mean().item(),
                    novel_norm.min().item(),
                    novel_norm.max().item(),
                    reliable_mean,
                )
            )

    def compute_lphr_support_margin(self, regis_val_loader):
        model = self.model.module if comm.get_world_size() > 1 else self.model
        num_novel = self.cfg.data.num_base_novels - self.cfg.data.num_bases
        margin_sum = torch.zeros(num_novel, device="cuda")
        sample_counts = torch.zeros(num_novel, device="cuda")

        model_was_training = model.training
        model.eval()
        with torch.no_grad():
            for input_dict in regis_val_loader:
                for key, value in input_dict.items():
                    if isinstance(value, torch.Tensor):
                        input_dict[key] = value.cuda(non_blocking=True)

                point = Point(input_dict)
                point = model.backbone(point)
                feat = point.feat if isinstance(point, Point) else point
                logits = torch.cat(
                    [model.seg_head(feat), model.novel_seg_head(feat)], dim=1
                )
                segment = input_dict["segment"]
                for class_id in segment.unique():
                    class_id = class_id.item()
                    if class_id < self.cfg.data.num_bases:
                        continue
                    novel_idx = class_id - self.cfg.data.num_bases
                    if novel_idx < 0 or novel_idx >= num_novel:
                        continue
                    class_mask = segment == class_id
                    class_logits = logits[class_mask]
                    if class_logits.numel() == 0:
                        continue
                    base_max = class_logits[:, : self.cfg.data.num_bases].max(
                        dim=1
                    ).values
                    novel_true = class_logits[:, class_id]
                    margin_sum[novel_idx] += (novel_true - base_max).sum()
                    sample_counts[novel_idx] += class_logits.shape[0]

        if comm.get_world_size() > 1:
            dist.all_reduce(margin_sum)
            dist.all_reduce(sample_counts)

        if model_was_training:
            model.train()

        margin = torch.zeros_like(margin_sum)
        valid = sample_counts > 0
        margin[valid] = margin_sum[valid] / sample_counts[valid].clamp_min(1.0)
        return margin

    def get_lphr_anchor_class_weight(self, device):
        if not hasattr(self, "lphr_support_valid"):
            return None
        valid = self.lphr_support_valid.to(device)
        class_weight = valid.float()
        if not bool(getattr(self.cfg, "lphr_reliability_anchor", False)):
            return class_weight
        if not hasattr(self, "lphr_support_counts") or not hasattr(
            self, "lphr_support_margin"
        ):
            return class_weight

        counts = self.lphr_support_counts.to(device).float()
        margin = self.lphr_support_margin.to(device).float()
        count_thr = float(getattr(self.cfg, "lphr_reliability_count_thr", 2000.0))
        margin_scale = float(
            getattr(self.cfg, "lphr_reliability_margin_scale", 2.0)
        )
        min_weight = float(getattr(self.cfg, "lphr_reliability_min_weight", 0.1))

        count_score = torch.clamp(counts / max(count_thr, 1.0), 0.0, 1.0)
        margin_score = torch.sigmoid(margin / max(margin_scale, 1e-6))
        class_weight = class_weight * torch.clamp(
            count_score * margin_score, min=min_weight, max=1.0
        )
        return class_weight

    def train(self):
        """
        Same schedule as GFS_VL_Trainer, with a single insertion point:
        after BackboneLoader loads the base checkpoint and before epoch 0.
        """
        for self.regis_str in self.cfg.regis_train_list:
            if hasattr(self.cfg.data, self.regis_str):
                val_data_cfg = getattr(self.cfg.data, self.regis_str)
            else:
                raise AttributeError(
                    f"{self.regis_str} not found in self.cfg.data"
                )
            val_data = build_dataset(val_data_cfg)
            regis_val_loader = torch.utils.data.DataLoader(
                val_data,
                batch_size=1,
                shuffle=False,
                num_workers=self.cfg.num_worker_per_gpu,
                pin_memory=True,
                sampler=None,
                collate_fn=collate_fn,
            )

            self.vlm_novel_proto = self.extract_3d_vlm_proto(regis_val_loader)

            self.cfg.data.train.k_shot = self.cfg.k_shot
            self.cfg.data.train.seed = val_data_cfg["seed"]
            self.cfg.data.train.nb_mix_blks = self.cfg.nb_mix_blks
            self.train_loader = self.build_train_loader()

            with EventStorage() as self.storage, ExceptionWriter():
                self.before_train()
                self.register_lphr_novel_head(regis_val_loader)
                self.logger.info(
                    ">>>>>>>>>>>>>>>> Start Training >>>>>>>>>>>>>>>>"
                )
                for self.epoch in range(self.start_epoch, self.max_epoch):
                    if comm.get_world_size() > 1:
                        self.train_loader.sampler.set_epoch(self.epoch)
                    self.model.train()
                    self.data_iterator = enumerate(self.train_loader)
                    self.before_epoch()
                    for (
                        self.comm_info["iter"],
                        self.comm_info["input_dict"],
                    ) in self.data_iterator:
                        self.before_step()
                        self.run_step()
                        self.after_step()
                    self.after_epoch()
                self.after_train()

        if comm.is_main_process() and len(self.cfg.regis_train_list) > 1:
            class_names = (
                self.train_loader.dataset.base_class_names
                + self.train_loader.dataset.novel_class_names
            )
            mean_mIoUs = self.hooks[-1].mean_mIoUs / len(
                self.hooks[-1].mean_iou_list
            )
            mIoU_val, base_mIoU, novel_mIoU, hm_mIoU = mean_mIoUs
            self.logger.info(
                f"Final Eval result from {self.cfg.regis_train_list}: mIoU: {mIoU_val:.4f}, "
                f"BASE: {base_mIoU:.4f}, NOVEL: {novel_mIoU:.4f}, hm_mIoU: {hm_mIoU:.4f}"
            )
            stack_iou = np.mean(
                np.stack(self.hooks[-1].mean_iou_list, axis=0), axis=0
            )
            for i, iou in enumerate(stack_iou):
                self.logger.info(
                    f"Class_{i} - {class_names[i]} Final Result: iou {iou:.4f}"
                )


@TRAINERS.register_module("GFS_VL_LPHR_Reg_Trainer")
class GFS_VL_LPHR_Reg_Trainer(GFS_VL_LPHR_Trainer):
    """
    LPHR trainer with training-time prototype anchoring.

    It keeps GFS-VL's target calibration unchanged, but adds a small cosine
    regularizer that discourages the novel classifier head from drifting away
    from the support prototype registered before training.
    """

    def lphr_anchor_loss(self):
        weight = float(getattr(self.cfg, "lphr_anchor_weight", 0.0))
        model = self.model.module if comm.get_world_size() > 1 else self.model
        zero = model.novel_seg_head.weight.sum() * 0.0
        if weight <= 0:
            return zero
        if not hasattr(self, "lphr_support_proto") or not hasattr(
            self, "lphr_support_valid"
        ):
            return zero

        valid = self.lphr_support_valid.to(model.novel_seg_head.weight.device)
        if not torch.any(valid):
            return zero

        support_proto = self.lphr_support_proto.to(
            model.novel_seg_head.weight.device
        )
        novel_weight = model.novel_seg_head.weight
        class_weight = self.get_lphr_anchor_class_weight(
            model.novel_seg_head.weight.device
        )
        class_weight = class_weight[valid]
        if class_weight.sum() <= 0:
            return zero
        head_dir = F.normalize(novel_weight[valid], dim=1)
        proto_dir = F.normalize(support_proto[valid], dim=1)
        anchor = 1.0 - (head_dir * proto_dir).sum(dim=1)
        return weight * (anchor * class_weight).sum() / class_weight.sum()

    def run_step(self):
        input_dict = self.comm_info["input_dict"]
        for key, value in input_dict.items():
            if isinstance(value, torch.Tensor):
                input_dict[key] = value.cuda(non_blocking=True)

        new_target = self.target_calibrate(input_dict)

        with torch.cuda.amp.autocast(enabled=self.cfg.enable_amp):
            output_dict = self.model(input_dict)
            seg_logits = output_dict.pop("seg_logits")
            criteria = (
                self.model.module.criteria
                if comm.get_world_size() > 1
                else self.model.criteria
            )
            loss_ce = criteria(seg_logits, new_target)
            loss_anchor = self.lphr_anchor_loss()
            loss = loss_ce + loss_anchor
            output_dict["loss"] = loss
            output_dict["loss_ce"] = loss_ce.detach()
            output_dict["loss_lphr_anchor"] = loss_anchor.detach()

        self.optimizer.zero_grad()
        if self.cfg.enable_amp:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            scaler = self.scaler.get_scale()
            self.scaler.update()
            if scaler <= self.scaler.get_scale():
                self.scheduler.step()
        else:
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

        if self.cfg.empty_cache:
            torch.cuda.empty_cache()
        self.comm_info["model_output_dict"] = output_dict


@TRAINERS.register_module("GFS_VL_LPFA_Lite_Trainer")
class GFS_VL_LPFA_Lite_Trainer(GFS_VL_LPHR_Trainer):
    """
    Lightweight feature-space prototype alignment for GFS-VL.

    LPHR head-anchor experiments showed that moving only the classifier head is
    not enough. LPFA keeps the original GFS-VL supervision and LPHR head
    registration, but adds a weak cosine loss that pulls novel point features
    toward their support prototypes.
    """

    def lpfa_feature_align_loss(self, point_feat, target):
        weight = float(getattr(self.cfg, "lpfa_align_weight", 0.0))
        zero = point_feat.sum() * 0.0
        if weight <= 0:
            return zero
        if not hasattr(self, "lphr_support_proto") or not hasattr(
            self, "lphr_support_valid"
        ):
            return zero

        num_base = int(self.cfg.data.num_bases)
        num_total = int(self.cfg.data.num_base_novels)
        novel_mask = (target >= num_base) & (target < num_total)
        if not torch.any(novel_mask):
            return zero

        max_points = int(getattr(self.cfg, "lpfa_max_points", 8192))
        idx = torch.nonzero(novel_mask, as_tuple=False).flatten()
        if max_points > 0 and idx.numel() > max_points:
            # Deterministic subsampling avoids adding another stochastic source.
            sample = torch.linspace(
                0, idx.numel() - 1, steps=max_points, device=idx.device
            ).long()
            idx = idx[sample]

        local_target = (target[idx] - num_base).long()
        valid = self.lphr_support_valid.to(point_feat.device)
        valid_point = valid[local_target]
        if not torch.any(valid_point):
            return zero

        feat = F.normalize(point_feat[idx][valid_point], dim=1)
        proto = self.lphr_support_proto.to(point_feat.device)
        proto = F.normalize(proto[local_target[valid_point]], dim=1)
        align = 1.0 - (feat * proto).sum(dim=1)
        return weight * align.mean()

    def run_step(self):
        input_dict = self.comm_info["input_dict"]
        for key, value in input_dict.items():
            if isinstance(value, torch.Tensor):
                input_dict[key] = value.cuda(non_blocking=True)

        support_target = input_dict["segment"].clone()
        new_target = self.target_calibrate(input_dict)
        input_dict["return_point_feat"] = True

        with torch.cuda.amp.autocast(enabled=self.cfg.enable_amp):
            output_dict = self.model(input_dict)
            seg_logits = output_dict.pop("seg_logits")
            point_feat = output_dict.pop("point_feat")
            criteria = (
                self.model.module.criteria
                if comm.get_world_size() > 1
                else self.model.criteria
            )
            loss_ce = criteria(seg_logits, new_target)
            loss_align = self.lpfa_feature_align_loss(point_feat, new_target)
            loss = loss_ce + loss_align
            output_dict["loss"] = loss
            output_dict["loss_ce"] = loss_ce.detach()
            output_dict["loss_lpfa_align"] = loss_align.detach()

        self.optimizer.zero_grad()
        if self.cfg.enable_amp:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            scaler = self.scaler.get_scale()
            self.scaler.update()
            if scaler <= self.scaler.get_scale():
                self.scheduler.step()
        else:
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

        if self.cfg.empty_cache:
            torch.cuda.empty_cache()
        self.comm_info["model_output_dict"] = output_dict


@TRAINERS.register_module("GFS_VL_LPFA_NCM_Trainer")
class GFS_VL_LPFA_NCM_Trainer(GFS_VL_LPFA_Lite_Trainer):
    """
    LPFA with a novel-class contrastive margin.

    LPFA-lite only pulls a point feature toward its target support prototype.
    This variant also keeps it separated from the nearest non-target novel
    prototype, testing whether novel-class internal confusion is the bottleneck.
    """

    def lpfa_novel_margin_loss(self, point_feat, target):
        weight = float(getattr(self.cfg, "lpfa_ncm_weight", 0.0))
        zero = point_feat.sum() * 0.0
        if weight <= 0:
            return zero
        if not hasattr(self, "lphr_support_proto") or not hasattr(
            self, "lphr_support_valid"
        ):
            return zero

        num_base = int(self.cfg.data.num_bases)
        num_total = int(self.cfg.data.num_base_novels)
        novel_mask = (target >= num_base) & (target < num_total)
        if not torch.any(novel_mask):
            return zero

        idx = torch.nonzero(novel_mask, as_tuple=False).flatten()
        max_points = int(
            getattr(
                self.cfg,
                "lpfa_ncm_max_points",
                getattr(self.cfg, "lpfa_max_points", 8192),
            )
        )
        if max_points > 0 and idx.numel() > max_points:
            sample = torch.linspace(
                0, idx.numel() - 1, steps=max_points, device=idx.device
            ).long()
            idx = idx[sample]

        local_target = (target[idx] - num_base).long()
        valid = self.lphr_support_valid.to(point_feat.device)
        keep = valid[local_target]
        if not torch.any(keep) or valid.float().sum() <= 1:
            return zero

        feat = F.normalize(point_feat[idx][keep], dim=1)
        local_target = local_target[keep]
        proto = F.normalize(self.lphr_support_proto.to(point_feat.device), dim=1)
        sim = feat @ proto.t()

        valid_mask = valid.view(1, -1).expand_as(sim)
        sim_neg = sim.masked_fill(~valid_mask, -1e4)
        sim_neg.scatter_(1, local_target.view(-1, 1), -1e4)
        neg = sim_neg.max(dim=1).values
        pos = sim.gather(1, local_target.view(-1, 1)).squeeze(1)
        margin = float(getattr(self.cfg, "lpfa_ncm_margin", 0.1))
        loss = F.relu(margin + neg - pos)
        return weight * loss.mean()

    def run_step(self):
        input_dict = self.comm_info["input_dict"]
        for key, value in input_dict.items():
            if isinstance(value, torch.Tensor):
                input_dict[key] = value.cuda(non_blocking=True)

        new_target = self.target_calibrate(input_dict)
        input_dict["return_point_feat"] = True

        with torch.cuda.amp.autocast(enabled=self.cfg.enable_amp):
            output_dict = self.model(input_dict)
            seg_logits = output_dict.pop("seg_logits")
            point_feat = output_dict.pop("point_feat")
            criteria = (
                self.model.module.criteria
                if comm.get_world_size() > 1
                else self.model.criteria
            )
            loss_ce = criteria(seg_logits, new_target)
            loss_align = self.lpfa_feature_align_loss(point_feat, new_target)
            loss_margin = self.lpfa_novel_margin_loss(point_feat, new_target)
            loss = loss_ce + loss_align + loss_margin
            output_dict["loss"] = loss
            output_dict["loss_ce"] = loss_ce.detach()
            output_dict["loss_lpfa_align"] = loss_align.detach()
            output_dict["loss_lpfa_ncm"] = loss_margin.detach()

        self.optimizer.zero_grad()
        if self.cfg.enable_amp:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            scaler = self.scaler.get_scale()
            self.scaler.update()
            if scaler <= self.scaler.get_scale():
                self.scheduler.step()
        else:
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

        if self.cfg.empty_cache:
            torch.cuda.empty_cache()
        self.comm_info["model_output_dict"] = output_dict


@TRAINERS.register_module("GFS_VL_LPFA_Support_Trainer")
class GFS_VL_LPFA_Support_Trainer(GFS_VL_LPFA_Lite_Trainer):
    """
    LPFA whose feature alignment is applied only to labeled support points.

    The CE target still follows the original GFS-VL pseudo-label calibration.
    This isolates whether LPFA-lite is being hurt by aligning noisy pseudo-label
    points to support prototypes.
    """

    def run_step(self):
        input_dict = self.comm_info["input_dict"]
        for key, value in input_dict.items():
            if isinstance(value, torch.Tensor):
                input_dict[key] = value.cuda(non_blocking=True)

        support_target = input_dict["segment"].clone()
        new_target = self.target_calibrate(input_dict)
        input_dict["return_point_feat"] = True

        with torch.cuda.amp.autocast(enabled=self.cfg.enable_amp):
            output_dict = self.model(input_dict)
            seg_logits = output_dict.pop("seg_logits")
            point_feat = output_dict.pop("point_feat")
            criteria = (
                self.model.module.criteria
                if comm.get_world_size() > 1
                else self.model.criteria
            )
            loss_ce = criteria(seg_logits, new_target)
            loss_align = self.lpfa_feature_align_loss(point_feat, support_target)
            loss = loss_ce + loss_align
            output_dict["loss"] = loss
            output_dict["loss_ce"] = loss_ce.detach()
            output_dict["loss_lpfa_align"] = loss_align.detach()

        self.optimizer.zero_grad()
        if self.cfg.enable_amp:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            scaler = self.scaler.get_scale()
            self.scaler.update()
            if scaler <= self.scaler.get_scale():
                self.scheduler.step()
        else:
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

        if self.cfg.empty_cache:
            torch.cuda.empty_cache()
        self.comm_info["model_output_dict"] = output_dict


@TRAINERS.register_module("GFS_VL_LPFA_Gated_Trainer")
class GFS_VL_LPFA_Gated_Trainer(GFS_VL_LPFA_Lite_Trainer):
    """
    Logit-gated feature-space prototype alignment.

    LPFA-lite pulls every calibrated novel point toward its support prototype.
    This variant only applies that alignment when the current segmentor already
    gives the target novel class stronger evidence than the strongest base
    class, reducing prototype drift from noisy novel pseudo labels.
    """

    def lpfa_feature_align_loss(self, point_feat, target, seg_logits=None):
        weight = float(getattr(self.cfg, "lpfa_align_weight", 0.0))
        zero = point_feat.sum() * 0.0
        if weight <= 0:
            self.lpfa_last_gate_ratio = 0.0
            self.lpfa_last_gate_count = 0.0
            return zero
        if not hasattr(self, "lphr_support_proto") or not hasattr(
            self, "lphr_support_valid"
        ):
            self.lpfa_last_gate_ratio = 0.0
            self.lpfa_last_gate_count = 0.0
            return zero

        num_base = int(self.cfg.data.num_bases)
        num_total = int(self.cfg.data.num_base_novels)
        novel_mask = (target >= num_base) & (target < num_total)
        if not torch.any(novel_mask):
            self.lpfa_last_gate_ratio = 0.0
            self.lpfa_last_gate_count = 0.0
            return zero

        max_points = int(getattr(self.cfg, "lpfa_max_points", 8192))
        idx = torch.nonzero(novel_mask, as_tuple=False).flatten()
        if max_points > 0 and idx.numel() > max_points:
            sample = torch.linspace(
                0, idx.numel() - 1, steps=max_points, device=idx.device
            ).long()
            idx = idx[sample]

        local_target = (target[idx] - num_base).long()
        valid = self.lphr_support_valid.to(point_feat.device)
        keep = valid[local_target]

        if seg_logits is not None:
            with torch.no_grad():
                logits = seg_logits.detach()
                target_abs = target[idx].long()
                target_logit = logits[idx, target_abs]
                base_max = logits[idx, :num_base].max(dim=1).values
                margin = target_logit - base_max
                gate_margin = float(getattr(self.cfg, "lpfa_gate_margin", 0.0))
                keep = keep & (margin >= gate_margin)

                if bool(getattr(self.cfg, "lpfa_gate_require_target_top", False)):
                    top_class = logits[idx].argmax(dim=1)
                    keep = keep & (top_class == target_abs)

        total_candidates = float(idx.numel())
        kept = float(keep.float().sum().item())
        self.lpfa_last_gate_ratio = kept / max(total_candidates, 1.0)
        self.lpfa_last_gate_count = kept
        if not torch.any(keep):
            return zero

        feat = F.normalize(point_feat[idx][keep], dim=1)
        proto = self.lphr_support_proto.to(point_feat.device)
        proto = F.normalize(proto[local_target[keep]], dim=1)
        align = 1.0 - (feat * proto).sum(dim=1)
        return weight * align.mean()

    def run_step(self):
        input_dict = self.comm_info["input_dict"]
        for key, value in input_dict.items():
            if isinstance(value, torch.Tensor):
                input_dict[key] = value.cuda(non_blocking=True)

        support_target = input_dict["segment"].clone()
        new_target = self.target_calibrate(input_dict)
        input_dict["return_point_feat"] = True

        with torch.cuda.amp.autocast(enabled=self.cfg.enable_amp):
            output_dict = self.model(input_dict)
            seg_logits = output_dict.pop("seg_logits")
            point_feat = output_dict.pop("point_feat")
            criteria = (
                self.model.module.criteria
                if comm.get_world_size() > 1
                else self.model.criteria
            )
            loss_ce = criteria(seg_logits, new_target)
            loss_align = self.lpfa_feature_align_loss(
                point_feat, new_target, seg_logits
            )
            loss = loss_ce + loss_align
            output_dict["loss"] = loss
            output_dict["loss_ce"] = loss_ce.detach()
            output_dict["loss_lpfa_align"] = loss_align.detach()
            output_dict["lpfa_gate_ratio"] = torch.as_tensor(
                getattr(self, "lpfa_last_gate_ratio", 0.0),
                device=loss.device,
                dtype=loss.dtype,
            )
            output_dict["lpfa_gate_count"] = torch.as_tensor(
                getattr(self, "lpfa_last_gate_count", 0.0),
                device=loss.device,
                dtype=loss.dtype,
            )

        self.optimizer.zero_grad()
        if self.cfg.enable_amp:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            scaler = self.scaler.get_scale()
            self.scaler.update()
            if scaler <= self.scaler.get_scale():
                self.scheduler.step()
        else:
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

        if self.cfg.empty_cache:
            torch.cuda.empty_cache()
        self.comm_info["model_output_dict"] = output_dict


@TRAINERS.register_module("GFS_VL_LPFA_NoHead_Trainer")
class GFS_VL_LPFA_NoHead_Trainer(GFS_VL_LPFA_Lite_Trainer):
    """
    Feature alignment without classifier-head prototype registration.

    This isolates whether LPFA's benefit comes from shaping point features or
    from overwriting the novel classifier head. It still extracts support
    prototypes in segmentor feature space, but leaves both heads initialized by
    the original GFS-VL/BackboneLoader path.
    """

    def train(self):
        for self.regis_str in self.cfg.regis_train_list:
            if hasattr(self.cfg.data, self.regis_str):
                val_data_cfg = getattr(self.cfg.data, self.regis_str)
            else:
                raise AttributeError(
                    f"{self.regis_str} not found in self.cfg.data"
                )
            val_data = build_dataset(val_data_cfg)
            regis_val_loader = torch.utils.data.DataLoader(
                val_data,
                batch_size=1,
                shuffle=False,
                num_workers=self.cfg.num_worker_per_gpu,
                pin_memory=True,
                sampler=None,
                collate_fn=collate_fn,
            )

            self.vlm_novel_proto = self.extract_3d_vlm_proto(regis_val_loader)

            self.cfg.data.train.k_shot = self.cfg.k_shot
            self.cfg.data.train.seed = val_data_cfg["seed"]
            self.cfg.data.train.nb_mix_blks = self.cfg.nb_mix_blks
            self.train_loader = self.build_train_loader()

            with EventStorage() as self.storage, ExceptionWriter():
                self.before_train()
                (
                    proto_sum,
                    counts,
                    _base_max_sum,
                    _novel_true_sum,
                    _sample_counts,
                ) = self.extract_segmentor_support_proto(regis_val_loader)
                valid = counts > 0
                support_proto = torch.zeros_like(proto_sum)
                support_proto[valid] = proto_sum[valid] / counts[
                    valid
                ].unsqueeze(1)
                self.lphr_support_proto = F.normalize(
                    support_proto, dim=1
                ).detach()
                self.lphr_support_valid = valid.detach()
                self.lphr_support_counts = counts.detach()
                self.logger.info(
                    "LPFA-NoHead support prototype extraction: regis=%s "
                    "valid_ratio=%.4f"
                    % (self.regis_str, valid.float().mean().item())
                )
                self.logger.info(
                    ">>>>>>>>>>>>>>>> Start Training >>>>>>>>>>>>>>>>"
                )
                for self.epoch in range(self.start_epoch, self.max_epoch):
                    if comm.get_world_size() > 1:
                        self.train_loader.sampler.set_epoch(self.epoch)
                    self.model.train()
                    self.data_iterator = enumerate(self.train_loader)
                    self.before_epoch()
                    for (
                        self.comm_info["iter"],
                        self.comm_info["input_dict"],
                    ) in self.data_iterator:
                        self.before_step()
                        self.run_step()
                        self.after_step()
                    self.after_epoch()
                self.after_train()

        if comm.is_main_process() and len(self.cfg.regis_train_list) > 1:
            class_names = (
                self.train_loader.dataset.base_class_names
                + self.train_loader.dataset.novel_class_names
            )
            mean_mIoUs = self.hooks[-1].mean_mIoUs / len(
                self.hooks[-1].mean_iou_list
            )
            mIoU_val, base_mIoU, novel_mIoU, hm_mIoU = mean_mIoUs
            self.logger.info(
                f"Final Eval result from {self.cfg.regis_train_list}: mIoU: {mIoU_val:.4f}, "
                f"BASE: {base_mIoU:.4f}, NOVEL: {novel_mIoU:.4f}, hm_mIoU: {hm_mIoU:.4f}"
            )
            stack_iou = np.mean(
                np.stack(self.hooks[-1].mean_iou_list, axis=0), axis=0
            )
            for i, iou in enumerate(stack_iou):
                self.logger.info(
                    f"Class_{i} - {class_names[i]} Final Result: iou {iou:.4f}"
                )


@TRAINERS.register_module("GFS_VL_LPFA_BlendHead_Trainer")
class GFS_VL_LPFA_BlendHead_Trainer(GFS_VL_LPFA_Lite_Trainer):
    """
    LPFA with conservative residual novel-head registration.

    Full LPHR overwrites each valid novel head with the support prototype,
    while LPFA-NoHead leaves the original head untouched. This variant uses a
    fixed blend between the original novel head and the support prototype, then
    keeps the same LPFA feature-alignment loss during training.
    """

    def register_lphr_novel_head(self, regis_val_loader):
        model = self.model.module if comm.get_world_size() > 1 else self.model
        if not hasattr(model, "novel_seg_head") or not hasattr(model, "seg_head"):
            self.logger.warning("LPFA-BlendHead skipped: model has no GFS-VL heads")
            return

        (
            proto_sum,
            counts,
            base_max_sum,
            novel_true_sum,
            sample_counts,
        ) = self.extract_segmentor_support_proto(regis_val_loader)
        valid = counts > 0
        if not torch.any(valid):
            self.logger.warning("LPFA-BlendHead skipped: no valid novel support features")
            return

        support_proto = torch.zeros_like(proto_sum)
        support_proto[valid] = proto_sum[valid] / counts[valid].unsqueeze(1)
        support_proto = F.normalize(support_proto, dim=1)
        self.lphr_support_proto = support_proto.detach()
        self.lphr_support_valid = valid.detach()

        support_margin = torch.zeros_like(counts)
        support_margin[valid] = (
            novel_true_sum[valid] - base_max_sum[valid]
        ) / sample_counts[valid].clamp_min(1.0)
        self.lphr_support_counts = counts.detach()
        self.lphr_support_margin = support_margin.detach()

        alpha = float(getattr(self.cfg, "lpfa_head_blend", 0.5))
        alpha = max(0.0, min(1.0, alpha))
        base_weight = model.seg_head.weight.detach()
        base_norm = base_weight.norm(dim=1).mean().clamp_min(1e-6)
        current_weight = model.novel_seg_head.weight.detach().clone()

        blended_weight = current_weight.clone()
        proto_weight = support_proto[valid] * base_norm
        blended_dir = F.normalize(
            (1.0 - alpha) * current_weight[valid] + alpha * proto_weight,
            dim=1,
        )
        blended_weight[valid] = blended_dir * base_norm
        model.novel_seg_head.weight.data.copy_(blended_weight)

        support_margin = self.compute_lphr_support_margin(regis_val_loader)
        self.lphr_support_margin = support_margin.detach()

        with torch.no_grad():
            novel_norm = model.novel_seg_head.weight.norm(dim=1)
            valid_ratio = valid.float().mean().item()
            reliable_weight = self.get_lphr_anchor_class_weight(
                model.novel_seg_head.weight.device
            )
            reliable_mean = (
                reliable_weight[valid].mean().item()
                if reliable_weight is not None
                else 1.0
            )
            self.logger.info(
                "LPFA-BlendHead registration: regis=%s alpha=%.4f "
                "valid_ratio=%.4f base_norm=%.6f novel_norm_mean=%.6f "
                "novel_norm_min=%.6f novel_norm_max=%.6f "
                "reliable_weight_mean=%.6f"
                % (
                    self.regis_str,
                    alpha,
                    valid_ratio,
                    base_norm.item(),
                    novel_norm.mean().item(),
                    novel_norm.min().item(),
                    novel_norm.max().item(),
                    reliable_mean,
                )
            )


@TRAINERS.register_module("GFS_VL_LPFA_SCBB_Trainer")
class GFS_VL_LPFA_SCBB_Trainer(GFS_VL_LPFA_Lite_Trainer):
    """
    LPFA with support-calibrated base/novel branch bias.

    The calibration estimates how much the strongest base logit suppresses the
    true novel logit on support points after head registration. A capped,
    class-wise novel bias is stored as a model buffer so standalone evaluation
    uses the same decision rule as training.
    """

    def calibrate_support_branch_bias(self, regis_val_loader):
        model = self.model.module if comm.get_world_size() > 1 else self.model
        if not hasattr(model, "novel_logit_bias"):
            self.logger.warning("LPFA-SCBB skipped: model has no novel_logit_bias")
            return

        support_margin = self.compute_lphr_support_margin(regis_val_loader)
        valid = getattr(
            self,
            "lphr_support_valid",
            support_margin.new_zeros(support_margin.shape, dtype=torch.bool),
        ).to(support_margin.device)
        raw_bias = (-support_margin).clamp_min(0.0)
        cap = float(getattr(self.cfg, "lphr_branch_bias_cap", 1.0))
        shrink = float(getattr(self.cfg, "lphr_branch_bias_shrink", 0.5))
        bias = torch.zeros_like(raw_bias)
        bias[valid] = (raw_bias[valid] * shrink).clamp(max=cap)
        model.novel_logit_bias.data.copy_(bias.to(model.novel_logit_bias.device))

        with torch.no_grad():
            valid_ratio = valid.float().mean().item()
            active = bias[valid]
            active_mean = active.mean().item() if active.numel() else 0.0
            active_max = active.max().item() if active.numel() else 0.0
            margin_mean = (
                support_margin[valid].mean().item() if torch.any(valid) else 0.0
            )
            self.logger.info(
                "LPFA-SCBB calibration: regis=%s valid_ratio=%.4f "
                "margin_mean=%.6f shrink=%.4f cap=%.4f "
                "bias_mean=%.6f bias_max=%.6f"
                % (
                    self.regis_str,
                    valid_ratio,
                    margin_mean,
                    shrink,
                    cap,
                    active_mean,
                    active_max,
                )
            )

    def register_lphr_novel_head(self, regis_val_loader):
        super().register_lphr_novel_head(regis_val_loader)
        self.calibrate_support_branch_bias(regis_val_loader)


@TRAINERS.register_module("GFS_VL_VLMDistill_Trainer")
class GFS_VL_VLMDistill_Trainer(GFS_VL_Trainer):
    """
    Lightweight VLM feature distillation for the final 3D segmentor.

    GFS-VL normally uses the 3D VLM to produce pseudo labels. This trainer also
    uses the frozen VLM point features as a representation-level teacher for
    PTv3 features via a small projection head.
    """

    def vlm_feature_distill_loss(self, point_feat, vlm_feat, target):
        weight = float(getattr(self.cfg, "vlm_distill_weight", 0.0))
        model = self.model.module if comm.get_world_size() > 1 else self.model
        zero = point_feat.sum() * 0.0
        if weight <= 0 or not hasattr(model, "vlm_feat_proj"):
            return zero

        num_base = int(self.cfg.data.num_bases)
        num_total = int(self.cfg.data.num_base_novels)
        mode = getattr(self.cfg, "vlm_distill_target", "novel")
        if mode == "novel":
            mask = (target >= num_base) & (target < num_total)
        elif mode == "labeled":
            mask = target >= 0
        else:
            mask = torch.ones_like(target, dtype=torch.bool)
        if not torch.any(mask):
            return zero

        idx = torch.nonzero(mask, as_tuple=False).flatten()
        max_points = int(getattr(self.cfg, "vlm_distill_max_points", 8192))
        if max_points > 0 and idx.numel() > max_points:
            sample = torch.linspace(
                0, idx.numel() - 1, steps=max_points, device=idx.device
            ).long()
            idx = idx[sample]

        proj_feat = model.vlm_feat_proj(point_feat[idx].float())
        proj_feat = F.normalize(proj_feat, dim=1)
        teacher_feat = F.normalize(vlm_feat[idx].float().detach(), dim=1)
        loss = 1.0 - (proj_feat * teacher_feat).sum(dim=1)
        return weight * loss.mean()

    def run_step(self):
        input_dict = self.comm_info["input_dict"]
        for key, value in input_dict.items():
            if isinstance(value, torch.Tensor):
                input_dict[key] = value.cuda(non_blocking=True)

        data_dict = self.construct_3D_vlm_input(input_dict)
        with torch.no_grad():
            ret_dict = self.VLM_3D(data_dict)
        new_target = self.target_calibrate_from_vlm_ret(input_dict, ret_dict)
        input_dict["return_point_feat"] = True

        with torch.cuda.amp.autocast(enabled=self.cfg.enable_amp):
            output_dict = self.model(input_dict)
            seg_logits = output_dict.pop("seg_logits")
            point_feat = output_dict.pop("point_feat")
            criteria = (
                self.model.module.criteria
                if comm.get_world_size() > 1
                else self.model.criteria
            )
            loss_ce = criteria(seg_logits, new_target)
            loss_distill = self.vlm_feature_distill_loss(
                point_feat, ret_dict["all_feats"], new_target
            )
            loss = loss_ce + loss_distill
            output_dict["loss"] = loss
            output_dict["loss_ce"] = loss_ce.detach()
            output_dict["loss_vlm_distill"] = loss_distill.detach()

        self.optimizer.zero_grad()
        if self.cfg.enable_amp:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            scaler = self.scaler.get_scale()
            self.scaler.update()
            if scaler <= self.scaler.get_scale():
                self.scheduler.step()
        else:
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

        if self.cfg.empty_cache:
            torch.cuda.empty_cache()
        self.comm_info["model_output_dict"] = output_dict


@TRAINERS.register_module("GFS_VL_VLMDistill_BaseAnchor_Trainer")
class GFS_VL_VLMDistill_BaseAnchor_Trainer(GFS_VL_VLMDistill_Trainer):
    """
    VLM distillation with a conservative base-head anchor.

    Repeated VLM-distill runs show stable ScanNet++ gains but ScanNet200 loses
    base-class stability. This variant keeps the VLMdistill objective unchanged
    and only discourages drift of the pretrained base classifier head.
    """

    def before_train(self):
        super().before_train()
        model = self.model.module if comm.get_world_size() > 1 else self.model
        if hasattr(model, "seg_head"):
            self.vlmd_base_head_anchor = model.seg_head.weight.detach().clone()

    def base_head_anchor_loss(self):
        weight = float(getattr(self.cfg, "vlmd_base_anchor_weight", 0.0))
        model = self.model.module if comm.get_world_size() > 1 else self.model
        zero = next(model.parameters()).sum() * 0.0
        if weight <= 0 or not hasattr(self, "vlmd_base_head_anchor"):
            return zero
        if not hasattr(model, "seg_head"):
            return zero
        current = F.normalize(model.seg_head.weight, dim=1)
        anchor = F.normalize(self.vlmd_base_head_anchor.to(current.device), dim=1)
        return weight * (1.0 - (current * anchor).sum(dim=1)).mean()

    def run_step(self):
        input_dict = self.comm_info["input_dict"]
        for key, value in input_dict.items():
            if isinstance(value, torch.Tensor):
                input_dict[key] = value.cuda(non_blocking=True)

        data_dict = self.construct_3D_vlm_input(input_dict)
        with torch.no_grad():
            ret_dict = self.VLM_3D(data_dict)
        new_target = self.target_calibrate_from_vlm_ret(input_dict, ret_dict)
        input_dict["return_point_feat"] = True

        with torch.cuda.amp.autocast(enabled=self.cfg.enable_amp):
            output_dict = self.model(input_dict)
            seg_logits = output_dict.pop("seg_logits")
            point_feat = output_dict.pop("point_feat")
            criteria = (
                self.model.module.criteria
                if comm.get_world_size() > 1
                else self.model.criteria
            )
            loss_ce = criteria(seg_logits, new_target)
            loss_distill = self.vlm_feature_distill_loss(
                point_feat, ret_dict["all_feats"], new_target
            )
            loss_anchor = self.base_head_anchor_loss()
            loss = loss_ce + loss_distill + loss_anchor
            output_dict["loss"] = loss
            output_dict["loss_ce"] = loss_ce.detach()
            output_dict["loss_vlm_distill"] = loss_distill.detach()
            output_dict["loss_vlmd_base_anchor"] = loss_anchor.detach()

        self.optimizer.zero_grad()
        if self.cfg.enable_amp:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            scaler = self.scaler.get_scale()
            self.scaler.update()
            if scaler <= self.scaler.get_scale():
                self.scheduler.step()
        else:
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

        if self.cfg.empty_cache:
            torch.cuda.empty_cache()
        self.comm_info["model_output_dict"] = output_dict


@TRAINERS.register_module("GFS_VL_LPFA_VLMDistill_Trainer")
class GFS_VL_LPFA_VLMDistill_Trainer(GFS_VL_LPFA_Lite_Trainer):
    """
    Combine two feature-space signals that were individually useful but
    incomplete: LPFA aligns novel features to support prototypes, while VLM
    distillation keeps those features close to the upstream VLM representation.
    """

    def vlm_feature_distill_loss(self, point_feat, vlm_feat, target):
        weight = float(getattr(self.cfg, "vlm_distill_weight", 0.0))
        model = self.model.module if comm.get_world_size() > 1 else self.model
        zero = point_feat.sum() * 0.0
        if weight <= 0 or not hasattr(model, "vlm_feat_proj"):
            return zero

        num_base = int(self.cfg.data.num_bases)
        num_total = int(self.cfg.data.num_base_novels)
        mode = getattr(self.cfg, "vlm_distill_target", "novel")
        if mode == "novel":
            mask = (target >= num_base) & (target < num_total)
        elif mode == "labeled":
            mask = target >= 0
        else:
            mask = torch.ones_like(target, dtype=torch.bool)
        if not torch.any(mask):
            return zero

        idx = torch.nonzero(mask, as_tuple=False).flatten()
        max_points = int(getattr(self.cfg, "vlm_distill_max_points", 8192))
        if max_points > 0 and idx.numel() > max_points:
            sample = torch.linspace(
                0, idx.numel() - 1, steps=max_points, device=idx.device
            ).long()
            idx = idx[sample]

        proj_feat = model.vlm_feat_proj(point_feat[idx].float())
        proj_feat = F.normalize(proj_feat, dim=1)
        teacher_feat = F.normalize(vlm_feat[idx].float().detach(), dim=1)
        loss = 1.0 - (proj_feat * teacher_feat).sum(dim=1)
        return weight * loss.mean()

    def run_step(self):
        input_dict = self.comm_info["input_dict"]
        for key, value in input_dict.items():
            if isinstance(value, torch.Tensor):
                input_dict[key] = value.cuda(non_blocking=True)

        data_dict = self.construct_3D_vlm_input(input_dict)
        with torch.no_grad():
            ret_dict = self.VLM_3D(data_dict)
        new_target = self.target_calibrate_from_vlm_ret(input_dict, ret_dict)
        input_dict["return_point_feat"] = True

        with torch.cuda.amp.autocast(enabled=self.cfg.enable_amp):
            output_dict = self.model(input_dict)
            seg_logits = output_dict.pop("seg_logits")
            point_feat = output_dict.pop("point_feat")
            criteria = (
                self.model.module.criteria
                if comm.get_world_size() > 1
                else self.model.criteria
            )
            loss_ce = criteria(seg_logits, new_target)
            loss_align = self.lpfa_feature_align_loss(point_feat, new_target)
            loss_distill = self.vlm_feature_distill_loss(
                point_feat, ret_dict["all_feats"], new_target
            )
            loss = loss_ce + loss_align + loss_distill
            output_dict["loss"] = loss
            output_dict["loss_ce"] = loss_ce.detach()
            output_dict["loss_lpfa_align"] = loss_align.detach()
            output_dict["loss_vlm_distill"] = loss_distill.detach()

        self.optimizer.zero_grad()
        if self.cfg.enable_amp:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            scaler = self.scaler.get_scale()
            self.scaler.update()
            if scaler <= self.scaler.get_scale():
                self.scheduler.step()
        else:
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

        if self.cfg.empty_cache:
            torch.cuda.empty_cache()
        self.comm_info["model_output_dict"] = output_dict


@TRAINERS.register_module("GFS_VL_LPFA_Adaptive_VLMDistill_Trainer")
class GFS_VL_LPFA_Adaptive_VLMDistill_Trainer(GFS_VL_LPFA_VLMDistill_Trainer):
    """
    Confidence-adaptive LPFA plus VLM distillation.

    LPFA-VLMDistill improved ScanNet++ but damaged ScanNet200 because all
    calibrated novel points were pulled equally toward local support prototypes.
    This variant keeps the same upstream semantic distillation, but makes LPFA a
    continuous auxiliary signal weighted by the current novel-vs-base margin.
    """

    def lpfa_feature_align_loss(self, point_feat, target, seg_logits=None):
        weight = float(getattr(self.cfg, "lpfa_align_weight", 0.0))
        zero = point_feat.sum() * 0.0
        if weight <= 0:
            return zero
        if not hasattr(self, "lphr_support_proto") or not hasattr(
            self, "lphr_support_valid"
        ):
            return zero

        num_base = int(self.cfg.data.num_bases)
        num_total = int(self.cfg.data.num_base_novels)
        novel_mask = (target >= num_base) & (target < num_total)
        if not torch.any(novel_mask):
            self.lpfa_adaptive_weight_mean = 0.0
            return zero

        max_points = int(getattr(self.cfg, "lpfa_max_points", 8192))
        idx = torch.nonzero(novel_mask, as_tuple=False).flatten()
        if max_points > 0 and idx.numel() > max_points:
            sample = torch.linspace(
                0, idx.numel() - 1, steps=max_points, device=idx.device
            ).long()
            idx = idx[sample]

        local_target = (target[idx] - num_base).long()
        valid = self.lphr_support_valid.to(point_feat.device)
        valid_point = valid[local_target]
        if not torch.any(valid_point):
            self.lpfa_adaptive_weight_mean = 0.0
            return zero

        idx = idx[valid_point]
        local_target = local_target[valid_point]

        feat = F.normalize(point_feat[idx], dim=1)
        proto = self.lphr_support_proto.to(point_feat.device)
        proto = F.normalize(proto[local_target], dim=1)
        align = 1.0 - (feat * proto).sum(dim=1)

        point_weight = torch.ones_like(align)
        if seg_logits is not None:
            logits = seg_logits.detach()[idx]
            base_max = logits[:, :num_base].max(dim=1).values
            target_logit = logits.gather(
                1, (local_target + num_base).unsqueeze(1)
            ).squeeze(1)
            margin = target_logit - base_max
            temp = max(float(getattr(self.cfg, "lpfa_adaptive_temp", 2.0)), 1e-6)
            shift = float(getattr(self.cfg, "lpfa_adaptive_margin_shift", 0.0))
            min_weight = float(getattr(self.cfg, "lpfa_adaptive_min_weight", 0.05))
            min_weight = max(0.0, min(1.0, min_weight))
            soft = torch.sigmoid((margin + shift) / temp)
            point_weight = min_weight + (1.0 - min_weight) * soft

        self.lpfa_adaptive_weight_mean = float(point_weight.mean().detach().item())
        return weight * (point_weight * align).mean()

    def run_step(self):
        input_dict = self.comm_info["input_dict"]
        for key, value in input_dict.items():
            if isinstance(value, torch.Tensor):
                input_dict[key] = value.cuda(non_blocking=True)

        data_dict = self.construct_3D_vlm_input(input_dict)
        with torch.no_grad():
            ret_dict = self.VLM_3D(data_dict)
        new_target = self.target_calibrate_from_vlm_ret(input_dict, ret_dict)
        input_dict["return_point_feat"] = True

        with torch.cuda.amp.autocast(enabled=self.cfg.enable_amp):
            output_dict = self.model(input_dict)
            seg_logits = output_dict.pop("seg_logits")
            point_feat = output_dict.pop("point_feat")
            criteria = (
                self.model.module.criteria
                if comm.get_world_size() > 1
                else self.model.criteria
            )
            loss_ce = criteria(seg_logits, new_target)
            loss_align = self.lpfa_feature_align_loss(
                point_feat, new_target, seg_logits
            )
            loss_distill = self.vlm_feature_distill_loss(
                point_feat, ret_dict["all_feats"], new_target
            )
            loss = loss_ce + loss_align + loss_distill
            output_dict["loss"] = loss
            output_dict["loss_ce"] = loss_ce.detach()
            output_dict["loss_lpfa_align"] = loss_align.detach()
            output_dict["loss_vlm_distill"] = loss_distill.detach()
            output_dict["lpfa_adaptive_weight_mean"] = torch.as_tensor(
                getattr(self, "lpfa_adaptive_weight_mean", 0.0),
                device=loss.device,
                dtype=loss.dtype,
            )

        self.optimizer.zero_grad()
        if self.cfg.enable_amp:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            scaler = self.scaler.get_scale()
            self.scaler.update()
            if scaler <= self.scaler.get_scale():
                self.scheduler.step()
        else:
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

        if self.cfg.empty_cache:
            torch.cuda.empty_cache()
        self.comm_info["model_output_dict"] = output_dict


@TRAINERS.register_module("GFS_VL_LPFA_NoHead_VLMDistill_Trainer")
class GFS_VL_LPFA_NoHead_VLMDistill_Trainer(
    GFS_VL_LPFA_NoHead_Trainer, GFS_VL_LPFA_VLMDistill_Trainer
):
    """
    LPFA feature alignment plus VLM distillation without support-prototype head
    overwrite. This isolates whether the head registration, rather than the
    feature-space losses, is responsible for ScanNet200 degradation.
    """

    def run_step(self):
        input_dict = self.comm_info["input_dict"]
        for key, value in input_dict.items():
            if isinstance(value, torch.Tensor):
                input_dict[key] = value.cuda(non_blocking=True)

        data_dict = self.construct_3D_vlm_input(input_dict)
        with torch.no_grad():
            ret_dict = self.VLM_3D(data_dict)
        new_target = self.target_calibrate_from_vlm_ret(input_dict, ret_dict)
        input_dict["return_point_feat"] = True

        with torch.cuda.amp.autocast(enabled=self.cfg.enable_amp):
            output_dict = self.model(input_dict)
            seg_logits = output_dict.pop("seg_logits")
            point_feat = output_dict.pop("point_feat")
            criteria = (
                self.model.module.criteria
                if comm.get_world_size() > 1
                else self.model.criteria
            )
            loss_ce = criteria(seg_logits, new_target)
            loss_align = self.lpfa_feature_align_loss(point_feat, new_target)
            loss_distill = self.vlm_feature_distill_loss(
                point_feat, ret_dict["all_feats"], new_target
            )
            loss = loss_ce + loss_align + loss_distill
            output_dict["loss"] = loss
            output_dict["loss_ce"] = loss_ce.detach()
            output_dict["loss_lpfa_align"] = loss_align.detach()
            output_dict["loss_vlm_distill"] = loss_distill.detach()

        self.optimizer.zero_grad()
        if self.cfg.enable_amp:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            scaler = self.scaler.get_scale()
            self.scaler.update()
            if scaler <= self.scaler.get_scale():
                self.scheduler.step()
        else:
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

        if self.cfg.empty_cache:
            torch.cuda.empty_cache()
        self.comm_info["model_output_dict"] = output_dict


@TRAINERS.register_module("GFS_VL_LPFA_VLMWeighted_VLMDistill_Trainer")
class GFS_VL_LPFA_VLMWeighted_VLMDistill_Trainer(
    GFS_VL_LPFA_VLMDistill_Trainer
):
    """
    VLM-reliability weighted LPFA plus VLM distillation.

    Strong LPFA is useful on ScanNet++ but can over-pull noisy pseudo-label
    points toward local support prototypes on ScanNet200. This variant keeps
    ground-truth support novel points fully weighted and continuously downweights
    pseudo-label points whose VLM feature is weakly aligned with the target VLM
    class prototype.
    """

    def lpfa_feature_align_loss(self, point_feat, target, vlm_feat, source_target):
        weight = float(getattr(self.cfg, "lpfa_align_weight", 0.0))
        zero = point_feat.sum() * 0.0
        if weight <= 0:
            return zero
        if not hasattr(self, "lphr_support_proto") or not hasattr(
            self, "lphr_support_valid"
        ):
            return zero
        if not hasattr(self, "vlm_novel_proto"):
            return zero

        num_base = int(self.cfg.data.num_bases)
        num_total = int(self.cfg.data.num_base_novels)
        novel_mask = (target >= num_base) & (target < num_total)
        if not torch.any(novel_mask):
            self.lpfa_vlm_weight_mean = 0.0
            return zero

        max_points = int(getattr(self.cfg, "lpfa_max_points", 8192))
        idx = torch.nonzero(novel_mask, as_tuple=False).flatten()
        if max_points > 0 and idx.numel() > max_points:
            sample = torch.linspace(
                0, idx.numel() - 1, steps=max_points, device=idx.device
            ).long()
            idx = idx[sample]

        local_target = (target[idx] - num_base).long()
        valid = self.lphr_support_valid.to(point_feat.device)
        valid_point = valid[local_target]
        if not torch.any(valid_point):
            self.lpfa_vlm_weight_mean = 0.0
            return zero

        idx = idx[valid_point]
        local_target = local_target[valid_point]

        feat = F.normalize(point_feat[idx], dim=1)
        support_proto = self.lphr_support_proto.to(point_feat.device)
        support_proto = F.normalize(support_proto[local_target], dim=1)
        align = 1.0 - (feat * support_proto).sum(dim=1)

        vlm_proto = F.normalize(self.vlm_novel_proto.to(point_feat.device), dim=1)
        vlm_point = F.normalize(vlm_feat[idx].float().detach(), dim=1)
        target_sim = (vlm_point * vlm_proto[local_target]).sum(dim=1)
        floor = float(getattr(self.cfg, "lpfa_vlm_sim_floor", self.cfg.ps_thresh))
        ceiling = float(getattr(self.cfg, "lpfa_vlm_sim_ceiling", 0.9))
        if ceiling <= floor:
            ceiling = floor + 1e-6
        min_weight = float(getattr(self.cfg, "lpfa_vlm_min_weight", 0.05))
        min_weight = max(0.0, min(1.0, min_weight))
        soft = ((target_sim - floor) / (ceiling - floor)).clamp(0.0, 1.0)
        point_weight = min_weight + (1.0 - min_weight) * soft

        if source_target is not None:
            source = source_target[idx]
            support_gt = (source >= num_base) & (source < num_total) & (
                source == target[idx]
            )
            point_weight = torch.where(
                support_gt,
                torch.ones_like(point_weight),
                point_weight,
            )

        self.lpfa_vlm_weight_mean = float(point_weight.mean().detach().item())
        return weight * (point_weight * align).mean()

    def run_step(self):
        input_dict = self.comm_info["input_dict"]
        for key, value in input_dict.items():
            if isinstance(value, torch.Tensor):
                input_dict[key] = value.cuda(non_blocking=True)

        source_target = input_dict["segment"].clone()
        data_dict = self.construct_3D_vlm_input(input_dict)
        with torch.no_grad():
            ret_dict = self.VLM_3D(data_dict)
        new_target = self.target_calibrate_from_vlm_ret(input_dict, ret_dict)
        input_dict["return_point_feat"] = True

        with torch.cuda.amp.autocast(enabled=self.cfg.enable_amp):
            output_dict = self.model(input_dict)
            seg_logits = output_dict.pop("seg_logits")
            point_feat = output_dict.pop("point_feat")
            criteria = (
                self.model.module.criteria
                if comm.get_world_size() > 1
                else self.model.criteria
            )
            loss_ce = criteria(seg_logits, new_target)
            loss_align = self.lpfa_feature_align_loss(
                point_feat, new_target, ret_dict["all_feats"], source_target
            )
            loss_distill = self.vlm_feature_distill_loss(
                point_feat, ret_dict["all_feats"], new_target
            )
            loss = loss_ce + loss_align + loss_distill
            output_dict["loss"] = loss
            output_dict["loss_ce"] = loss_ce.detach()
            output_dict["loss_lpfa_align"] = loss_align.detach()
            output_dict["loss_vlm_distill"] = loss_distill.detach()
            output_dict["lpfa_vlm_weight_mean"] = torch.as_tensor(
                getattr(self, "lpfa_vlm_weight_mean", 0.0),
                device=loss.device,
                dtype=loss.dtype,
            )

        self.optimizer.zero_grad()
        if self.cfg.enable_amp:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            scaler = self.scaler.get_scale()
            self.scaler.update()
            if scaler <= self.scaler.get_scale():
                self.scheduler.step()
        else:
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

        if self.cfg.empty_cache:
            torch.cuda.empty_cache()
        self.comm_info["model_output_dict"] = output_dict


@TRAINERS.register_module("GFS_VL_SVSB_Trainer")
class GFS_VL_SVSB_Trainer(GFS_VL_LPHR_Trainer):
    """
    Support-VLM semantic bridge trainer.

    This variant keeps the original GFS-VL pseudo-label chain intact and adds a
    light prototype bridge only on labeled support novel points. The goal is to
    test whether upstream VLM semantic geometry can help the 3D segmentor
    without pushing dense pseudo-label noise into the backbone.
    """

    def extract_support_vlm_proto(self, regis_val_loader):
        model = self.model.module if comm.get_world_size() > 1 else self.model
        num_novel = self.cfg.data.num_base_novels - self.cfg.data.num_bases
        vlm_dim = 512
        proto_sum = torch.zeros(num_novel, vlm_dim, device="cuda")
        counts = torch.zeros(num_novel, device="cuda")

        model_was_training = model.training
        model.eval()
        with torch.no_grad():
            for input_dict in regis_val_loader:
                for key, value in input_dict.items():
                    if isinstance(value, torch.Tensor):
                        input_dict[key] = value.cuda(non_blocking=True)
                data_dict = self.construct_3D_vlm_input(input_dict)
                ret_dict = self.VLM_3D(data_dict)
                vlm_feat = ret_dict["all_feats"]
                segment = input_dict["segment"]
                for class_id in segment.unique():
                    class_id = class_id.item()
                    if class_id < self.cfg.data.num_bases:
                        continue
                    novel_idx = class_id - self.cfg.data.num_bases
                    if novel_idx < 0 or novel_idx >= num_novel:
                        continue
                    class_mask = segment == class_id
                    class_feat = vlm_feat[class_mask]
                    if class_feat.numel() == 0:
                        continue
                    proto_sum[novel_idx] += class_feat.sum(dim=0)
                    counts[novel_idx] += class_feat.shape[0]

        if comm.get_world_size() > 1:
            dist.all_reduce(proto_sum)
            dist.all_reduce(counts)

        if model_was_training:
            model.train()

        return proto_sum, counts

    def support_bridge_loss(self, point_feat, target):
        weight = float(getattr(self.cfg, "svsb_weight", 0.0))
        model = self.model.module if comm.get_world_size() > 1 else self.model
        zero = point_feat.sum() * 0.0
        if weight <= 0 or not hasattr(model, "vlm_feat_proj"):
            return zero
        if not hasattr(self, "svsb_vlm_proto") or not hasattr(self, "lphr_support_valid"):
            return zero

        num_base = int(self.cfg.data.num_bases)
        num_total = int(self.cfg.data.num_base_novels)
        support_mask = (target >= num_base) & (target < num_total)
        if not torch.any(support_mask):
            return zero

        idx = torch.nonzero(support_mask, as_tuple=False).flatten()
        max_points = int(getattr(self.cfg, "svsb_max_points", 4096))
        if max_points > 0 and idx.numel() > max_points:
            sample = torch.linspace(
                0, idx.numel() - 1, steps=max_points, device=idx.device
            ).long()
            idx = idx[sample]

        local_target = (target[idx] - num_base).long()
        valid = self.lphr_support_valid.to(point_feat.device)
        valid_point = valid[local_target]
        if not torch.any(valid_point):
            return zero

        feat = model.vlm_feat_proj(point_feat[idx][valid_point].float())
        feat = F.normalize(feat, dim=1)
        vlm_proto = F.normalize(
            self.svsb_vlm_proto.to(point_feat.device)[local_target[valid_point]],
            dim=1,
        )
        loss = 1.0 - (feat * vlm_proto).sum(dim=1)
        return weight * loss.mean()

    def train(self):
        for self.regis_str in self.cfg.regis_train_list:
            if hasattr(self.cfg.data, self.regis_str):
                val_data_cfg = getattr(self.cfg.data, self.regis_str)
            else:
                raise AttributeError(
                    f"{self.regis_str} not found in self.cfg.data"
                )
            val_data = build_dataset(val_data_cfg)
            regis_val_loader = torch.utils.data.DataLoader(
                val_data,
                batch_size=1,
                shuffle=False,
                num_workers=self.cfg.num_worker_per_gpu,
                pin_memory=True,
                sampler=None,
                collate_fn=collate_fn,
            )

            self.vlm_novel_proto = self.extract_3d_vlm_proto(regis_val_loader)

            self.cfg.data.train.k_shot = self.cfg.k_shot
            self.cfg.data.train.seed = val_data_cfg["seed"]
            self.cfg.data.train.nb_mix_blks = self.cfg.nb_mix_blks
            self.train_loader = self.build_train_loader()

            with EventStorage() as self.storage, ExceptionWriter():
                self.before_train()
                (
                    proto_sum,
                    counts,
                    _base_max_sum,
                    _novel_true_sum,
                    _sample_counts,
                ) = self.extract_segmentor_support_proto(regis_val_loader)
                valid = counts > 0
                support_proto = torch.zeros_like(proto_sum)
                support_proto[valid] = proto_sum[valid] / counts[valid].unsqueeze(1)
                self.lphr_support_proto = F.normalize(support_proto, dim=1).detach()
                self.lphr_support_valid = valid.detach()
                self.svsb_vlm_proto = F.normalize(
                    self.vlm_novel_proto, dim=1
                ).detach()
                self.logger.info(
                    "SVSB support bridge init: regis=%s valid_ratio=%.4f"
                    % (self.regis_str, valid.float().mean().item())
                )
                self.logger.info(
                    ">>>>>>>>>>>>>>>> Start Training >>>>>>>>>>>>>>>>"
                )
                for self.epoch in range(self.start_epoch, self.max_epoch):
                    if comm.get_world_size() > 1:
                        self.train_loader.sampler.set_epoch(self.epoch)
                    self.model.train()
                    self.data_iterator = enumerate(self.train_loader)
                    self.before_epoch()
                    for (
                        self.comm_info["iter"],
                        self.comm_info["input_dict"],
                    ) in self.data_iterator:
                        self.before_step()
                        self.run_step()
                        self.after_step()
                    self.after_epoch()
                self.after_train()

        if comm.is_main_process() and len(self.cfg.regis_train_list) > 1:
            class_names = (
                self.train_loader.dataset.base_class_names
                + self.train_loader.dataset.novel_class_names
            )
            mean_mIoUs = self.hooks[-1].mean_mIoUs / len(
                self.hooks[-1].mean_iou_list
            )
            mIoU_val, base_mIoU, novel_mIoU, hm_mIoU = mean_mIoUs
            self.logger.info(
                f"Final Eval result from {self.cfg.regis_train_list}: mIoU: {mIoU_val:.4f}, "
                f"BASE: {base_mIoU:.4f}, NOVEL: {novel_mIoU:.4f}, hm_mIoU: {hm_mIoU:.4f}"
            )
            stack_iou = np.mean(
                np.stack(self.hooks[-1].mean_iou_list, axis=0), axis=0
            )
            for i, iou in enumerate(stack_iou):
                self.logger.info(
                    f"Class_{i} - {class_names[i]} Final Result: iou {iou:.4f}"
                )

    def run_step(self):
        input_dict = self.comm_info["input_dict"]
        for key, value in input_dict.items():
            if isinstance(value, torch.Tensor):
                input_dict[key] = value.cuda(non_blocking=True)

        support_target = input_dict["segment"].clone()
        new_target = self.target_calibrate(input_dict)
        input_dict["return_point_feat"] = True

        with torch.cuda.amp.autocast(enabled=self.cfg.enable_amp):
            output_dict = self.model(input_dict)
            seg_logits = output_dict.pop("seg_logits")
            point_feat = output_dict.pop("point_feat")
            criteria = (
                self.model.module.criteria
                if comm.get_world_size() > 1
                else self.model.criteria
            )
            loss_ce = criteria(seg_logits, new_target)
            loss_bridge = self.support_bridge_loss(point_feat, support_target)
            loss = loss_ce + loss_bridge
            output_dict["loss"] = loss
            output_dict["loss_ce"] = loss_ce.detach()
            output_dict["loss_svsb_bridge"] = loss_bridge.detach()

        self.optimizer.zero_grad()
        if self.cfg.enable_amp:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            scaler = self.scaler.get_scale()
            self.scaler.update()
            if scaler <= self.scaler.get_scale():
                self.scheduler.step()
        else:
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

        if self.cfg.empty_cache:
            torch.cuda.empty_cache()
        self.comm_info["model_output_dict"] = output_dict


@TRAINERS.register_module("GFS_VL_ClassAdaptivePS_Trainer")
class GFS_VL_ClassAdaptivePS_Trainer(GFS_VL_Trainer):
    """
    Original GFS-VL training with class-adaptive pseudo-label selection.

    The original PS step uses one global prototype-similarity threshold for all
    novel classes. This variant keeps the same hard pseudo-label pipeline, but
    relaxes the PS threshold only for novel classes whose support VLM evidence is
    reliable. The goal is to recover the regis1 benefit of ps_thresh=0.55 while
    avoiding the regis3 noise introduced by relaxing every novel class.
    """

    def extract_3d_vlm_proto(self, regis_val_loader):
        num_novel = self.cfg.data.num_base_novels - self.cfg.data.num_bases
        average_features = torch.zeros(num_novel, 512, device="cuda")
        class_counts = torch.zeros(num_novel, device="cuda")
        support_features = [[] for _ in range(num_novel)]

        if comm.is_main_process():
            for input_dict in regis_val_loader:
                for key, value in input_dict.items():
                    if isinstance(value, torch.Tensor):
                        input_dict[key] = value.cuda(non_blocking=True)

                with torch.no_grad():
                    data_dict = self.construct_3D_vlm_input(input_dict)
                    output_dict = self.VLM_3D(data_dict)
                    vlm_feats = output_dict["all_feats"]

                    for class_id in input_dict["segment"].unique():
                        class_id = class_id.item()
                        if class_id == -1:
                            continue
                        assert class_id >= self.cfg.data.num_bases
                        class_mask = input_dict["segment"] == class_id
                        class_features = vlm_feats[class_mask]
                        idx = class_id - self.cfg.data.num_bases
                        average_features[idx] += class_features.sum(dim=0)
                        class_counts[idx] += class_features.size(0)
                        support_features[idx].append(
                            class_features.detach().clone()
                        )

            assert torch.all(class_counts > 0)
            average_features = average_features / class_counts.unsqueeze(1)
            self.ps_class_thresholds = self.compute_class_adaptive_ps_thresholds(
                support_features, average_features, class_counts
            )

        if comm.get_world_size() > 1:
            dist.broadcast(average_features, src=0)
            if not hasattr(self, "ps_class_thresholds"):
                self.ps_class_thresholds = torch.full(
                    (num_novel,),
                    float(self.cfg.ps_thresh),
                    device="cuda",
                )
            dist.broadcast(self.ps_class_thresholds, src=0)
        return average_features

    @torch.no_grad()
    def compute_class_adaptive_ps_thresholds(
        self, support_features, prototypes, class_counts
    ):
        base_thresh = float(
            getattr(self.cfg, "ps_class_base_thresh", self.cfg.ps_thresh)
        )
        relaxed_thresh = float(
            getattr(self.cfg, "ps_class_relaxed_thresh", base_thresh - 0.05)
        )
        relax_ratio = float(getattr(self.cfg, "ps_class_relax_ratio", 0.5))
        min_support_points = int(
            getattr(self.cfg, "ps_class_min_support_points", 64)
        )
        score_mode = str(getattr(self.cfg, "ps_class_score_mode", "margin"))
        max_support_points = int(
            getattr(self.cfg, "ps_class_max_support_points", 4096)
        )

        relax_ratio = min(max(relax_ratio, 0.0), 1.0)
        thresholds = torch.full(
            (prototypes.shape[0],),
            base_thresh,
            dtype=prototypes.dtype,
            device=prototypes.device,
        )
        compactness = torch.full_like(thresholds, -1.0)
        margin = torch.full_like(thresholds, -1.0)

        norm_proto = F.normalize(prototypes.float(), dim=1)
        for idx, feature_parts in enumerate(support_features):
            feats = torch.cat(feature_parts, dim=0).float()
            if max_support_points > 0 and feats.shape[0] > max_support_points:
                sample_idx = torch.linspace(
                    0,
                    feats.shape[0] - 1,
                    steps=max_support_points,
                    device=feats.device,
                ).long()
                feats = feats[sample_idx]

            feats = F.normalize(feats, dim=1)
            sim = feats @ norm_proto.t()
            true_sim = sim[:, idx]
            compactness[idx] = true_sim.mean().to(compactness.dtype)
            if sim.shape[1] > 1:
                other = sim.clone()
                other[:, idx] = -1.0
                margin[idx] = (true_sim - other.max(dim=1).values).mean().to(
                    margin.dtype
                )
            else:
                margin[idx] = compactness[idx]

        if score_mode == "compactness":
            scores = compactness
        elif score_mode == "combined":
            scores = compactness + margin
        else:
            scores = margin

        valid = class_counts >= min_support_points
        if relax_ratio > 0 and torch.any(valid):
            valid_scores = scores[valid]
            cutoff = torch.quantile(
                valid_scores.float(),
                max(0.0, min(1.0, 1.0 - relax_ratio)),
            ).to(scores.dtype)
            reliable = valid & (scores >= cutoff)
            thresholds[reliable] = relaxed_thresh
        else:
            cutoff = torch.tensor(float("nan"), device=prototypes.device)
            reliable = torch.zeros_like(valid, dtype=torch.bool)

        self.logger.info(
            "ClassAdaptivePS: regis=%s base=%.3f relaxed=%.3f "
            "relax_ratio=%.2f min_support=%d score_mode=%s "
            "reliable=%d/%d cutoff=%.6f compact_mean=%.6f margin_mean=%.6f"
            % (
                getattr(self, "regis_str", "unknown"),
                base_thresh,
                relaxed_thresh,
                relax_ratio,
                min_support_points,
                score_mode,
                int(reliable.sum().item()),
                int(reliable.numel()),
                float(cutoff.item()),
                float(compactness.mean().item()),
                float(margin.mean().item()),
            )
        )
        return thresholds

    def pseudo_label_selection(
        self, all_pred_cloud, all_feat_cloud, offset, ps_thresh=0.6
    ):
        filtered_preds = []
        class_thresholds = getattr(self, "ps_class_thresholds", None)
        num_base = self.cfg.data.num_bases

        for start_idx, end_idx in zip([0] + offset[:-1], offset):
            class_prototypes = {}
            pred_cloud = all_pred_cloud[start_idx:end_idx].clone()
            feat_cloud = all_feat_cloud[start_idx:end_idx].clone()

            for class_id in pred_cloud.unique():
                class_mask = pred_cloud == class_id
                class_prototypes[class_id.item()] = feat_cloud[
                    class_mask
                ].mean(dim=0)

            for class_id, proto in class_prototypes.items():
                if class_id < num_base:
                    pred_cloud[pred_cloud == class_id] = -1
                    continue

                local_id = class_id - num_base
                novel_proto = self.vlm_novel_proto[local_id]
                similarity = torch.cosine_similarity(proto, novel_proto, dim=0)
                threshold = (
                    class_thresholds[local_id]
                    if class_thresholds is not None
                    else torch.as_tensor(ps_thresh, device=similarity.device)
                )
                if similarity < threshold:
                    self.logger.info(
                        "=> ClassAdaptivePS filtering class %s, "
                        "similarity %.6f < threshold %.6f"
                        % (
                            class_id,
                            float(similarity.item()),
                            float(threshold.item()),
                        )
                    )
                    pred_cloud[pred_cloud == class_id] = -1

            filtered_preds.append(pred_cloud)

        return torch.cat(filtered_preds, dim=0)


@TRAINERS.register_module("GFS_VL_ConsensusAI_Trainer")
class GFS_VL_ConsensusAI_Trainer(GFS_VL_Trainer):
    """
    Original GFS-VL with local-consensus gated Adaptive Infilling.

    PS can increase novel coverage, but noisy PS seeds may be amplified by
    point-wise AI. This trainer keeps GFS-VL hard pseudo-labeling and gates only
    the AI-filled points: a point is filled when the original AI similarity test
    passes and the predicted class has enough local support in the same coarse
    grid cell. PS-kept labels remain unchanged.
    """

    def ai_local_consensus_mask(self, grid_coord, pred_classes, candidate_mask):
        if not bool(getattr(self.cfg, "ai_consensus_enable", True)):
            return candidate_mask

        if grid_coord is None or candidate_mask.numel() == 0:
            return candidate_mask

        candidate_idx = torch.nonzero(candidate_mask, as_tuple=False).view(-1)
        if candidate_idx.numel() == 0:
            return candidate_mask

        min_count = int(getattr(self.cfg, "ai_consensus_min_count", 4))
        min_ratio = float(getattr(self.cfg, "ai_consensus_min_ratio", 0.55))
        voxel_size = int(getattr(self.cfg, "ai_consensus_voxel_size", 8))
        if min_count <= 1 and min_ratio <= 0:
            return candidate_mask

        coords = grid_coord[candidate_idx].long()
        if voxel_size > 1:
            coords = torch.div(coords, voxel_size, rounding_mode="floor")
        classes = pred_classes[candidate_idx].long()

        _, inverse = torch.unique(coords, dim=0, return_inverse=True)
        num_cells = int(inverse.max().item()) + 1
        cell_count = torch.bincount(inverse, minlength=num_cells).float()
        pair_key = inverse * int(self.cfg.data.num_base_novels) + classes
        pair_count_all = torch.bincount(
            pair_key,
            minlength=num_cells * int(self.cfg.data.num_base_novels),
        ).float()
        pair_count = pair_count_all[pair_key]
        ratio = pair_count / cell_count[inverse].clamp_min(1.0)
        local_keep = (pair_count >= min_count) & (ratio >= min_ratio)

        keep = torch.zeros_like(candidate_mask, dtype=torch.bool)
        keep[candidate_idx] = local_keep
        return keep

    @torch.no_grad()
    def target_calibrate_from_vlm_ret(self, input_dict, ret_dict):
        label = input_dict["segment"].clone()
        bg_label_mask = label == -1

        prediction = ret_dict["seg_preds"].clone()
        prediction = self.pseudo_label_selection(
            prediction,
            ret_dict["all_feats"],
            input_dict["offset"].tolist(),
            ps_thresh=self.cfg.ps_thresh,
        )

        offset = input_dict["offset"].tolist()
        new_predictions = []
        updated_class_ids_tensor = torch.arange(
            self.cfg.data.num_bases,
            self.cfg.data.num_base_novels,
            device=label.device,
        )
        for start_idx, end_idx in zip([0] + offset[:-1], offset):
            current_prototypes = {}
            pred_cloud = prediction[start_idx:end_idx].clone()
            feat_cloud = ret_dict["all_feats"][start_idx:end_idx].clone()
            cur_label = label[start_idx:end_idx].clone()
            cur_bg_mask = bg_label_mask[start_idx:end_idx]
            bg_pred_cloud = pred_cloud[cur_bg_mask]
            bg_feat_cloud = feat_cloud[cur_bg_mask]
            cur_grid_coord = (
                input_dict["grid_coord"][start_idx:end_idx]
                if "grid_coord" in input_dict
                else None
            )

            if "mask" in input_dict:
                noda_mask = input_dict["mask"][start_idx:end_idx].clone()

            for class_id in bg_pred_cloud.unique():
                if class_id < 0:
                    continue
                assert class_id >= self.cfg.data.num_bases
                class_features = bg_feat_cloud[bg_pred_cloud == class_id]
                current_prototypes[class_id.item()] = class_features.mean(
                    dim=0
                )

            updated_prototypes = []
            for class_id in range(
                self.cfg.data.num_bases, self.cfg.data.num_base_novels
            ):
                if class_id in current_prototypes:
                    updated_prototypes.append(current_prototypes[class_id])
                else:
                    updated_prototypes.append(
                        self.vlm_novel_proto[
                            class_id - self.cfg.data.num_bases
                        ].clone()
                    )
            updated_prototypes = torch.stack(updated_prototypes)

            if "mask" in input_dict:
                mask_neg_one = (
                    (pred_cloud == -1) & (cur_label == -1) & (noda_mask == 1)
                )
            else:
                mask_neg_one = (pred_cloud == -1) & (cur_label == -1)
            feat_neg_one = feat_cloud[mask_neg_one]

            refined_labels = pred_cloud.clone()
            if feat_neg_one.shape[0] > 0:
                similarities = torch.cosine_similarity(
                    feat_neg_one[:, None, :],
                    updated_prototypes[None, :, :],
                    dim=-1,
                )
                max_similarity, max_class_idx = similarities.max(dim=1)
                ai_labels = updated_class_ids_tensor[max_class_idx]
                ai_keep = max_similarity >= self.cfg.ai_thresh
                ai_keep = self.ai_local_consensus_mask(
                    cur_grid_coord[mask_neg_one] if cur_grid_coord is not None else None,
                    ai_labels,
                    ai_keep,
                )
                refined_labels[mask_neg_one] = torch.where(
                    ai_keep,
                    ai_labels,
                    -1,
                )
            new_predictions.append(refined_labels)

        prediction = torch.cat(new_predictions, dim=0)
        label_one_hot = label.clone()
        label_one_hot[bg_label_mask] = prediction[bg_label_mask]
        return label_one_hot


@TRAINERS.register_module("GFS_VL_StaticAI_Trainer")
class GFS_VL_StaticAI_Trainer(GFS_VL_Trainer):
    """
    Original GFS-VL with static-prototype Adaptive Infilling.

    This isolates whether relaxed PS corrupts AI through scene-level current
    prototypes. PS still uses the original prototype-similarity filtering, but
    AI compares ignored points only against registration-set VLM prototypes.
    """

    @torch.no_grad()
    def target_calibrate_from_vlm_ret(self, input_dict, ret_dict):
        label = input_dict["segment"].clone()
        bg_label_mask = label == -1

        prediction = ret_dict["seg_preds"].clone()
        prediction = self.pseudo_label_selection(
            prediction,
            ret_dict["all_feats"],
            input_dict["offset"].tolist(),
            ps_thresh=self.cfg.ps_thresh,
        )

        offset = input_dict["offset"].tolist()
        new_predictions = []
        updated_prototypes = self.vlm_novel_proto.clone()
        updated_class_ids = torch.arange(
            self.cfg.data.num_bases,
            self.cfg.data.num_base_novels,
            device=label.device,
        )

        for start_idx, end_idx in zip([0] + offset[:-1], offset):
            pred_cloud = prediction[start_idx:end_idx].clone()
            feat_cloud = ret_dict["all_feats"][start_idx:end_idx].clone()
            cur_label = label[start_idx:end_idx].clone()

            if "mask" in input_dict:
                noda_mask = input_dict["mask"][start_idx:end_idx].clone()
                mask_neg_one = (
                    (pred_cloud == -1) & (cur_label == -1) & (noda_mask == 1)
                )
            else:
                mask_neg_one = (pred_cloud == -1) & (cur_label == -1)

            feat_neg_one = feat_cloud[mask_neg_one]
            refined_labels = pred_cloud.clone()
            if feat_neg_one.shape[0] > 0:
                similarities = torch.cosine_similarity(
                    feat_neg_one[:, None, :],
                    updated_prototypes[None, :, :],
                    dim=-1,
                )
                max_similarity, max_class_idx = similarities.max(dim=1)
                refined_labels[mask_neg_one] = torch.where(
                    max_similarity >= self.cfg.ai_thresh,
                    updated_class_ids[max_class_idx],
                    -1,
                )
            new_predictions.append(refined_labels)

        prediction = torch.cat(new_predictions, dim=0)
        label_one_hot = label.clone()
        label_one_hot[bg_label_mask] = prediction[bg_label_mask]
        return label_one_hot


@TRAINERS.register_module("GFS_VL_MarginSeed_Trainer")
class GFS_VL_MarginSeed_Trainer(GFS_VL_Trainer):
    """
    GFS-VL with point-level support-margin filtering for PS-kept seeds.

    The original PS step accepts or rejects an entire predicted class in a
    scene using its mean VLM prototype similarity. With ps_thresh=0.55 this can
    release coverage, but it also lets low-support boundary points become hard
    pseudo labels. This variant keeps the class-level PS gate, then filters each
    PS-kept novel point by its similarity margin to registration prototypes.
    """

    def pseudo_label_selection(
        self, all_pred_cloud, all_feat_cloud, offset, ps_thresh=0.6
    ):
        filtered_preds = []
        num_base = int(self.cfg.data.num_bases)
        num_total = int(self.cfg.data.num_base_novels)
        point_sim_floor = float(
            getattr(self.cfg, "ps_seed_point_sim_floor", 0.50)
        )
        point_margin = float(getattr(self.cfg, "ps_seed_point_margin", 0.03))
        max_margin_points = int(
            getattr(self.cfg, "ps_seed_max_margin_points", 0)
        )
        proto_norm = F.normalize(self.vlm_novel_proto.float(), dim=1)

        for start_idx, end_idx in zip([0] + offset[:-1], offset):
            class_prototypes = {}
            pred_cloud = all_pred_cloud[start_idx:end_idx].clone()
            feat_cloud = all_feat_cloud[start_idx:end_idx].clone()

            for class_id in pred_cloud.unique():
                class_mask = pred_cloud == class_id
                class_prototypes[class_id.item()] = feat_cloud[
                    class_mask
                ].mean(dim=0)

            for class_id, proto in class_prototypes.items():
                if class_id < num_base:
                    pred_cloud[pred_cloud == class_id] = -1
                    continue
                if class_id >= num_total:
                    pred_cloud[pred_cloud == class_id] = -1
                    continue

                local_id = class_id - num_base
                novel_proto = self.vlm_novel_proto[local_id]
                similarity = torch.cosine_similarity(proto, novel_proto, dim=0)
                class_mask = pred_cloud == class_id
                if similarity < ps_thresh:
                    self.logger.info(
                        f"=> MarginSeed filtering class {class_id}, similarity {similarity}"
                    )
                    pred_cloud[class_mask] = -1
                    continue

                class_indices = torch.nonzero(
                    class_mask, as_tuple=False
                ).view(-1)
                if class_indices.numel() == 0:
                    continue
                if (
                    max_margin_points > 0
                    and class_indices.numel() > max_margin_points
                ):
                    sample_pos = torch.linspace(
                        0,
                        class_indices.numel() - 1,
                        steps=max_margin_points,
                        device=class_indices.device,
                    ).long()
                    sampled = class_indices[sample_pos]
                    sampled_feats = F.normalize(
                        feat_cloud[sampled].float(), dim=1
                    )
                    sampled_sim = sampled_feats @ proto_norm.t()
                    target_sim = sampled_sim[:, local_id]
                    if sampled_sim.shape[1] > 1:
                        other_sim = sampled_sim.clone()
                        other_sim[:, local_id] = -1.0
                        margin = target_sim - other_sim.max(dim=1).values
                    else:
                        margin = target_sim
                    keep_ratio = float(
                        (
                            (target_sim >= point_sim_floor)
                            & (margin >= point_margin)
                        )
                        .float()
                        .mean()
                        .item()
                    )
                    if keep_ratio <= 0:
                        pred_cloud[class_mask] = -1
                    continue

                point_feats = F.normalize(feat_cloud[class_mask].float(), dim=1)
                point_sim = point_feats @ proto_norm.t()
                target_sim = point_sim[:, local_id]
                if point_sim.shape[1] > 1:
                    other_sim = point_sim.clone()
                    other_sim[:, local_id] = -1.0
                    margin = target_sim - other_sim.max(dim=1).values
                else:
                    margin = target_sim
                keep = (target_sim >= point_sim_floor) & (
                    margin >= point_margin
                )
                drop_indices = class_indices[~keep]
                if drop_indices.numel() > 0:
                    pred_cloud[drop_indices] = -1

            filtered_preds.append(pred_cloud)

        return torch.cat(filtered_preds, dim=0)


@TRAINERS.register_module("GFS_VL_RiskPolicy_Trainer")
class GFS_VL_RiskPolicy_Trainer(GFS_VL_ConsensusAI_Trainer):
    """
    Risk-aware PS/AI policy for GFS-VL.

    PS=0.55 improves novel coverage, but diagnostics show that a few low
    consensus classes can become noisy hard seeds. This trainer keeps relaxed
    PS for safe classes, applies point-level support/local filters only to
    risky classes, and suppresses AI expansion for those risky classes.
    """

    def ps_seed_local_consensus_mask(
        self, grid_coord, pred_classes, candidate_mask
    ):
        if grid_coord is None or candidate_mask.numel() == 0:
            return candidate_mask

        candidate_idx = torch.nonzero(candidate_mask, as_tuple=False).view(-1)
        if candidate_idx.numel() == 0:
            return candidate_mask

        min_count = int(getattr(self.cfg, "risk_policy_local_min_count", 4))
        min_ratio = float(
            getattr(self.cfg, "risk_policy_local_min_ratio", 0.55)
        )
        voxel_size = int(getattr(self.cfg, "risk_policy_local_voxel_size", 8))
        if min_count <= 1 and min_ratio <= 0:
            return candidate_mask

        num_base = int(self.cfg.data.num_bases)
        num_total = int(self.cfg.data.num_base_novels)
        ref_mask = (pred_classes >= num_base) & (pred_classes < num_total)
        ref_idx = torch.nonzero(ref_mask, as_tuple=False).view(-1)
        if ref_idx.numel() == 0:
            return torch.zeros_like(candidate_mask, dtype=torch.bool)

        ref_coords = grid_coord[ref_idx].long()
        cand_coords = grid_coord[candidate_idx].long()
        if voxel_size > 1:
            ref_coords = torch.div(
                ref_coords, voxel_size, rounding_mode="floor"
            )
            cand_coords = torch.div(
                cand_coords, voxel_size, rounding_mode="floor"
            )

        all_coords = torch.cat([ref_coords, cand_coords], dim=0)
        _, inverse = torch.unique(all_coords, dim=0, return_inverse=True)
        ref_inverse = inverse[: ref_idx.numel()]
        cand_inverse = inverse[ref_idx.numel() :]
        num_cells = int(inverse.max().item()) + 1

        cell_count = torch.bincount(ref_inverse, minlength=num_cells).float()
        ref_classes = pred_classes[ref_idx].long()
        pair_key_ref = ref_inverse * num_total + ref_classes
        pair_count_all = torch.bincount(
            pair_key_ref,
            minlength=num_cells * num_total,
        ).float()

        cand_classes = pred_classes[candidate_idx].long()
        pair_key_cand = cand_inverse * num_total + cand_classes
        pair_count = pair_count_all[pair_key_cand]
        ratio = pair_count / cell_count[cand_inverse].clamp_min(1.0)
        local_keep = (pair_count >= min_count) & (ratio >= min_ratio)

        keep = torch.zeros_like(candidate_mask, dtype=torch.bool)
        keep[candidate_idx] = local_keep
        return keep

    def risk_policy_pseudo_label_selection(
        self,
        all_pred_cloud,
        all_feat_cloud,
        offset,
        grid_coord=None,
        ps_thresh=0.6,
    ):
        filtered_preds = []
        risk_by_scene = []
        num_base = int(self.cfg.data.num_bases)
        num_total = int(self.cfg.data.num_base_novels)
        num_novel = num_total - num_base

        proto_norm = F.normalize(self.vlm_novel_proto.float(), dim=1)
        safe_class_sim = float(
            getattr(self.cfg, "risk_policy_safe_class_sim", ps_thresh + 0.05)
        )
        point_sim_floor = float(
            getattr(self.cfg, "risk_policy_point_sim_floor", 0.50)
        )
        point_margin = float(
            getattr(self.cfg, "risk_policy_point_margin", 0.03)
        )
        min_margin_keep_ratio = float(
            getattr(self.cfg, "risk_policy_min_margin_keep_ratio", 0.65)
        )
        min_local_keep_ratio = float(
            getattr(self.cfg, "risk_policy_min_local_keep_ratio", 0.70)
        )
        use_margin = bool(getattr(self.cfg, "risk_policy_use_margin", True))
        use_local = bool(getattr(self.cfg, "risk_policy_use_local", True))
        max_logs = int(getattr(self.cfg, "risk_policy_max_logs", 40))
        log_count = int(getattr(self, "_risk_policy_log_count", 0))

        for scene_i, (start_idx, end_idx) in enumerate(
            zip([0] + offset[:-1], offset)
        ):
            class_prototypes = {}
            pred_cloud = all_pred_cloud[start_idx:end_idx].clone()
            raw_pred_cloud = pred_cloud.clone()
            feat_cloud = all_feat_cloud[start_idx:end_idx].clone()
            cur_grid_coord = (
                grid_coord[start_idx:end_idx]
                if grid_coord is not None
                else None
            )
            scene_risk = torch.zeros(
                num_novel, dtype=torch.bool, device=pred_cloud.device
            )

            for class_id in pred_cloud.unique():
                class_mask = pred_cloud == class_id
                class_prototypes[class_id.item()] = feat_cloud[
                    class_mask
                ].mean(dim=0)

            for class_id, proto in class_prototypes.items():
                class_mask = pred_cloud == class_id
                if class_id < num_base or class_id >= num_total:
                    pred_cloud[class_mask] = -1
                    continue

                local_id = class_id - num_base
                novel_proto = self.vlm_novel_proto[local_id]
                similarity = torch.cosine_similarity(proto, novel_proto, dim=0)
                if similarity < ps_thresh:
                    pred_cloud[class_mask] = -1
                    continue

                class_indices = torch.nonzero(
                    class_mask, as_tuple=False
                ).view(-1)
                if class_indices.numel() == 0:
                    continue

                point_feats = F.normalize(feat_cloud[class_mask].float(), dim=1)
                point_sim = point_feats @ proto_norm.t()
                target_sim = point_sim[:, local_id]
                if point_sim.shape[1] > 1:
                    other_sim = point_sim.clone()
                    other_sim[:, local_id] = -1.0
                    margin = target_sim - other_sim.max(dim=1).values
                else:
                    margin = target_sim
                margin_keep = (target_sim >= point_sim_floor) & (
                    margin >= point_margin
                )
                margin_keep_ratio = margin_keep.float().mean()

                local_keep = self.ps_seed_local_consensus_mask(
                    cur_grid_coord,
                    raw_pred_cloud,
                    class_mask,
                )
                local_keep_ratio = (
                    local_keep[class_indices].float().mean()
                    if class_indices.numel() > 0
                    else torch.tensor(0.0, device=pred_cloud.device)
                )

                is_risky = (
                    (similarity < safe_class_sim)
                    or (margin_keep_ratio < min_margin_keep_ratio)
                    or (local_keep_ratio < min_local_keep_ratio)
                )
                if not bool(is_risky):
                    continue

                scene_risk[local_id] = True
                keep = torch.ones(
                    class_indices.numel(),
                    dtype=torch.bool,
                    device=pred_cloud.device,
                )
                if use_margin:
                    keep = keep & margin_keep
                if use_local:
                    keep = keep & local_keep[class_indices]

                drop_indices = class_indices[~keep]
                if drop_indices.numel() > 0:
                    pred_cloud[drop_indices] = -1

                if log_count < max_logs:
                    self.logger.info(
                        "RiskPolicy: regis=%s scene=%d class=%d "
                        "sim=%.6f margin_keep=%.4f local_keep=%.4f "
                        "kept=%d/%d"
                        % (
                            getattr(self, "regis_str", "unknown"),
                            scene_i,
                            class_id,
                            float(similarity.item()),
                            float(margin_keep_ratio.item()),
                            float(local_keep_ratio.item()),
                            int(keep.sum().item()),
                            int(keep.numel()),
                        )
                    )
                    log_count += 1

            filtered_preds.append(pred_cloud)
            risk_by_scene.append(scene_risk)

        self._risk_policy_log_count = log_count
        return torch.cat(filtered_preds, dim=0), risk_by_scene

    @torch.no_grad()
    def target_calibrate_from_vlm_ret(self, input_dict, ret_dict):
        label = input_dict["segment"].clone()
        bg_label_mask = label == -1

        prediction = ret_dict["seg_preds"].clone()
        prediction, risk_by_scene = self.risk_policy_pseudo_label_selection(
            prediction,
            ret_dict["all_feats"],
            input_dict["offset"].tolist(),
            grid_coord=input_dict["grid_coord"]
            if "grid_coord" in input_dict
            else None,
            ps_thresh=self.cfg.ps_thresh,
        )

        offset = input_dict["offset"].tolist()
        new_predictions = []
        updated_class_ids_tensor = torch.arange(
            self.cfg.data.num_bases,
            self.cfg.data.num_base_novels,
            device=label.device,
        )
        ai_mode = str(getattr(self.cfg, "risk_policy_risky_ai_mode", "off"))
        ai_delta = float(getattr(self.cfg, "risk_policy_risky_ai_delta", 0.03))

        for scene_i, (start_idx, end_idx) in enumerate(
            zip([0] + offset[:-1], offset)
        ):
            current_prototypes = {}
            pred_cloud = prediction[start_idx:end_idx].clone()
            feat_cloud = ret_dict["all_feats"][start_idx:end_idx].clone()
            cur_label = label[start_idx:end_idx].clone()
            cur_bg_mask = bg_label_mask[start_idx:end_idx]
            bg_pred_cloud = pred_cloud[cur_bg_mask]
            bg_feat_cloud = feat_cloud[cur_bg_mask]
            cur_grid_coord = (
                input_dict["grid_coord"][start_idx:end_idx]
                if "grid_coord" in input_dict
                else None
            )

            if "mask" in input_dict:
                noda_mask = input_dict["mask"][start_idx:end_idx].clone()

            for class_id in bg_pred_cloud.unique():
                if class_id < 0:
                    continue
                assert class_id >= self.cfg.data.num_bases
                class_features = bg_feat_cloud[bg_pred_cloud == class_id]
                current_prototypes[class_id.item()] = class_features.mean(
                    dim=0
                )

            updated_prototypes = []
            for class_id in range(
                self.cfg.data.num_bases, self.cfg.data.num_base_novels
            ):
                if class_id in current_prototypes:
                    updated_prototypes.append(current_prototypes[class_id])
                else:
                    updated_prototypes.append(
                        self.vlm_novel_proto[
                            class_id - self.cfg.data.num_bases
                        ].clone()
                    )
            updated_prototypes = torch.stack(updated_prototypes)

            if "mask" in input_dict:
                mask_neg_one = (
                    (pred_cloud == -1) & (cur_label == -1) & (noda_mask == 1)
                )
            else:
                mask_neg_one = (pred_cloud == -1) & (cur_label == -1)
            feat_neg_one = feat_cloud[mask_neg_one]

            refined_labels = pred_cloud.clone()
            if feat_neg_one.shape[0] > 0:
                similarities = torch.cosine_similarity(
                    feat_neg_one[:, None, :],
                    updated_prototypes[None, :, :],
                    dim=-1,
                )
                max_similarity, max_class_idx = similarities.max(dim=1)
                ai_labels = updated_class_ids_tensor[max_class_idx]
                if ai_mode == "raise":
                    risky = risk_by_scene[scene_i][max_class_idx]
                    thresh = torch.full_like(max_similarity, self.cfg.ai_thresh)
                    thresh = torch.where(risky, thresh + ai_delta, thresh)
                    ai_keep = max_similarity >= thresh
                else:
                    ai_keep = max_similarity >= self.cfg.ai_thresh

                ai_keep = self.ai_local_consensus_mask(
                    cur_grid_coord[mask_neg_one]
                    if cur_grid_coord is not None
                    else None,
                    ai_labels,
                    ai_keep,
                )

                if ai_mode == "off":
                    risky = risk_by_scene[scene_i][max_class_idx]
                    ai_keep = ai_keep & (~risky)

                refined_labels[mask_neg_one] = torch.where(
                    ai_keep,
                    ai_labels,
                    -1,
                )
            new_predictions.append(refined_labels)

        prediction = torch.cat(new_predictions, dim=0)
        label_one_hot = label.clone()
        label_one_hot[bg_label_mask] = prediction[bg_label_mask]
        return label_one_hot


@TRAINERS.register_module("GFS_VL_SoftWeight_Trainer")
class GFS_VL_SoftWeight_Trainer(GFS_VL_ConsensusAI_Trainer):
    """
    Soft-weighted GFS-VL pseudo supervision.

    RiskPolicy experiments showed that deleting PS seeds hurts coverage. This
    trainer keeps the same PS=0.55 + consensus-AI labels, but down-weights
    low-consensus pseudo labels in the cross-entropy loss instead of dropping
    them from supervision.
    """

    def ps_local_consensus_score(self, grid_coord, pred_classes):
        score = torch.ones(
            pred_classes.shape[0],
            dtype=torch.float32,
            device=pred_classes.device,
        )
        if grid_coord is None or pred_classes.numel() == 0:
            return score

        num_base = int(self.cfg.data.num_bases)
        num_total = int(self.cfg.data.num_base_novels)
        novel_mask = (pred_classes >= num_base) & (pred_classes < num_total)
        novel_idx = torch.nonzero(novel_mask, as_tuple=False).view(-1)
        if novel_idx.numel() == 0:
            return score

        voxel_size = int(getattr(self.cfg, "soft_weight_voxel_size", 8))
        coords = grid_coord[novel_idx].long()
        if voxel_size > 1:
            coords = torch.div(coords, voxel_size, rounding_mode="floor")
        classes = pred_classes[novel_idx].long()

        _, inverse = torch.unique(coords, dim=0, return_inverse=True)
        num_cells = int(inverse.max().item()) + 1
        cell_count = torch.bincount(inverse, minlength=num_cells).float()
        pair_key = inverse * num_total + classes
        pair_count_all = torch.bincount(
            pair_key,
            minlength=num_cells * num_total,
        ).float()
        ratio = pair_count_all[pair_key] / cell_count[inverse].clamp_min(1.0)
        score[novel_idx] = ratio
        return score

    @torch.no_grad()
    def target_calibrate_with_weight(self, input_dict):
        label = input_dict["segment"].clone()
        bg_label_mask = label == -1

        data_dict = self.construct_3D_vlm_input(input_dict)
        ret_dict = self.VLM_3D(data_dict)
        prediction = ret_dict["seg_preds"].clone()
        prediction = self.pseudo_label_selection(
            prediction,
            ret_dict["all_feats"],
            input_dict["offset"].tolist(),
            ps_thresh=self.cfg.ps_thresh,
        )

        offset = input_dict["offset"].tolist()
        new_predictions = []
        new_weights = []
        updated_class_ids_tensor = torch.arange(
            self.cfg.data.num_bases,
            self.cfg.data.num_base_novels,
            device=label.device,
        )

        ps_low = float(getattr(self.cfg, "soft_weight_ps_low", 0.50))
        ai_weight = float(getattr(self.cfg, "soft_weight_ai", 0.70))
        min_weight = float(getattr(self.cfg, "soft_weight_min", 0.35))
        local_floor = float(getattr(self.cfg, "soft_weight_local_floor", 0.55))
        local_scale = float(getattr(self.cfg, "soft_weight_local_scale", 0.45))

        for start_idx, end_idx in zip([0] + offset[:-1], offset):
            current_prototypes = {}
            pred_cloud = prediction[start_idx:end_idx].clone()
            feat_cloud = ret_dict["all_feats"][start_idx:end_idx].clone()
            cur_label = label[start_idx:end_idx].clone()
            cur_bg_mask = bg_label_mask[start_idx:end_idx]
            bg_pred_cloud = pred_cloud[cur_bg_mask]
            bg_feat_cloud = feat_cloud[cur_bg_mask]
            cur_grid_coord = (
                input_dict["grid_coord"][start_idx:end_idx]
                if "grid_coord" in input_dict
                else None
            )

            if "mask" in input_dict:
                noda_mask = input_dict["mask"][start_idx:end_idx].clone()

            for class_id in bg_pred_cloud.unique():
                if class_id < 0:
                    continue
                assert class_id >= self.cfg.data.num_bases
                class_features = bg_feat_cloud[bg_pred_cloud == class_id]
                current_prototypes[class_id.item()] = class_features.mean(
                    dim=0
                )

            updated_prototypes = []
            for class_id in range(
                self.cfg.data.num_bases, self.cfg.data.num_base_novels
            ):
                if class_id in current_prototypes:
                    updated_prototypes.append(current_prototypes[class_id])
                else:
                    updated_prototypes.append(
                        self.vlm_novel_proto[
                            class_id - self.cfg.data.num_bases
                        ].clone()
                    )
            updated_prototypes = torch.stack(updated_prototypes)

            refined_labels = pred_cloud.clone()
            weight = torch.ones(
                pred_cloud.shape[0],
                dtype=torch.float32,
                device=pred_cloud.device,
            )

            ps_valid = pred_cloud >= self.cfg.data.num_bases
            if torch.any(ps_valid):
                local_score = self.ps_local_consensus_score(
                    cur_grid_coord, pred_cloud
                )
                soft = ps_low + (
                    (local_score - local_floor).clamp(min=0.0)
                    / max(local_scale, 1e-6)
                ) * (1.0 - ps_low)
                weight[ps_valid] = torch.clamp(soft[ps_valid], min_weight, 1.0)

            if "mask" in input_dict:
                mask_neg_one = (
                    (pred_cloud == -1) & (cur_label == -1) & (noda_mask == 1)
                )
            else:
                mask_neg_one = (pred_cloud == -1) & (cur_label == -1)
            feat_neg_one = feat_cloud[mask_neg_one]

            if feat_neg_one.shape[0] > 0:
                similarities = torch.cosine_similarity(
                    feat_neg_one[:, None, :],
                    updated_prototypes[None, :, :],
                    dim=-1,
                )
                max_similarity, max_class_idx = similarities.max(dim=1)
                ai_labels = updated_class_ids_tensor[max_class_idx]
                ai_keep = max_similarity >= self.cfg.ai_thresh
                ai_keep = self.ai_local_consensus_mask(
                    cur_grid_coord[mask_neg_one]
                    if cur_grid_coord is not None
                    else None,
                    ai_labels,
                    ai_keep,
                )
                refined_labels[mask_neg_one] = torch.where(
                    ai_keep,
                    ai_labels,
                    -1,
                )
                neg_indices = torch.nonzero(
                    mask_neg_one, as_tuple=False
                ).view(-1)
                if neg_indices.numel() > 0:
                    weight[neg_indices[ai_keep]] = ai_weight

            new_predictions.append(refined_labels)
            new_weights.append(weight)

        prediction = torch.cat(new_predictions, dim=0)
        point_weight = torch.cat(new_weights, dim=0)
        label_one_hot = label.clone()
        label_one_hot[bg_label_mask] = prediction[bg_label_mask]
        point_weight[label_one_hot == -1] = 0.0
        support_mask = ~bg_label_mask
        point_weight[support_mask & (label_one_hot != -1)] = 1.0
        return label_one_hot, point_weight

    def weighted_ce_loss(self, seg_logits, target, point_weight):
        per_point = F.cross_entropy(
            seg_logits,
            target.long(),
            ignore_index=int(getattr(self.cfg.data, "ignore_index", -1)),
            reduction="none",
        )
        valid = target != int(getattr(self.cfg.data, "ignore_index", -1))
        weight = point_weight.to(per_point.dtype)
        denom = weight[valid].sum().clamp_min(1.0)
        return (per_point * weight).sum() / denom

    def run_step(self):
        input_dict = self.comm_info["input_dict"]
        for key, value in input_dict.items():
            if isinstance(value, torch.Tensor):
                input_dict[key] = value.cuda(non_blocking=True)

        new_target, point_weight = self.target_calibrate_with_weight(input_dict)

        with torch.cuda.amp.autocast(enabled=self.cfg.enable_amp):
            output_dict = self.model(input_dict)
            seg_logits = output_dict.pop("seg_logits")
            loss = self.weighted_ce_loss(seg_logits, new_target, point_weight)
            output_dict["loss"] = loss
            output_dict["loss_soft_weight_ce"] = loss.detach()

        self.optimizer.zero_grad()
        if self.cfg.enable_amp:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            scaler = self.scaler.get_scale()
            self.scaler.update()
            if scaler <= self.scaler.get_scale():
                self.scheduler.step()
        else:
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

        if self.cfg.empty_cache:
            torch.cuda.empty_cache()
        self.comm_info["model_output_dict"] = output_dict


@TRAINERS.register_module("GFS_VL_RCPL_Trainer")
class GFS_VL_RCPL_Trainer(GFS_VL_Trainer):
    """
    Risk-controlled partial-label trainer for GFS-VL.

    This trainer keeps GFS-VL's 3D VLM, support prototypes, PS step, and
    adaptive prototypes, but turns uncertain novel supervision into candidate
    label sets instead of a single hard pseudo-label.
    """

    def train(self):
        self._base_head_anchor = None
        super().train()

    def extract_3d_vlm_proto(self, regis_val_loader):
        num_novel = self.cfg.data.num_base_novels - self.cfg.data.num_bases
        average_features = torch.zeros(num_novel, 512, device="cuda")
        class_counts = torch.zeros(num_novel, device="cuda")
        support_features = [[] for _ in range(num_novel)]

        if comm.is_main_process():
            for input_dict in regis_val_loader:
                for key, value in input_dict.items():
                    if isinstance(value, torch.Tensor):
                        input_dict[key] = value.cuda(non_blocking=True)

                with torch.no_grad():
                    data_dict = self.construct_3D_vlm_input(input_dict)
                    output_dict = self.VLM_3D(data_dict)
                    vlm_feats = output_dict["all_feats"]

                    for class_id in input_dict["segment"].unique():
                        class_id = class_id.item()
                        if class_id == -1:
                            continue
                        assert class_id >= self.cfg.data.num_bases
                        idx = class_id - self.cfg.data.num_bases
                        class_features = vlm_feats[
                            input_dict["segment"] == class_id
                        ]
                        average_features[idx] += class_features.sum(dim=0)
                        class_counts[idx] += class_features.size(0)
                        support_features[idx].append(
                            class_features.detach().clone()
                        )

            assert torch.all(class_counts > 0)
            average_features = average_features / class_counts.unsqueeze(1)
            self.rcpl_support_q = self.compute_support_thresholds(
                support_features, average_features
            )

        if comm.get_world_size() > 1:
            dist.broadcast(average_features, src=0)
            if not hasattr(self, "rcpl_support_q"):
                self.rcpl_support_q = torch.zeros(num_novel, device="cuda")
            dist.broadcast(self.rcpl_support_q, src=0)
        return average_features

    @torch.no_grad()
    def compute_support_thresholds(self, support_features, prototypes):
        q_values = torch.zeros(prototypes.shape[0], device=prototypes.device)
        for idx, feature_parts in enumerate(support_features):
            feats = torch.cat(feature_parts, dim=0)
            max_points = self.cfg.rcpl_max_support_points
            if max_points > 0 and feats.shape[0] > max_points:
                sample_idx = torch.linspace(
                    0,
                    feats.shape[0] - 1,
                    steps=max_points,
                    device=feats.device,
                ).long()
                feats = feats[sample_idx]
            sim = F.cosine_similarity(
                feats[:, None, :], prototypes[None, :, :], dim=-1
            )
            score = 1 - sim[:, idx]
            if self.cfg.rcpl_lambda_neg > 0 and sim.shape[1] > 1:
                other = sim.clone()
                other[:, idx] = -1
                score = score + self.cfg.rcpl_lambda_neg * other.max(dim=1).values
            q_values[idx] = torch.quantile(
                score.float(), 1 - self.cfg.rcpl_alpha
            ).to(q_values.dtype)
        return q_values

    def before_train(self):
        super().before_train()
        if self._base_head_anchor is None and self.rcpl_bar_enabled():
            model = (
                self.model.module
                if comm.get_world_size() > 1
                else self.model
            )
            self._base_head_anchor = model.seg_head.weight.detach().clone()

    def run_step(self):
        input_dict = self.comm_info["input_dict"]
        for key, value in input_dict.items():
            if isinstance(value, torch.Tensor):
                input_dict[key] = value.cuda(non_blocking=True)

        target_dict = self.target_calibrate_rcpl(input_dict)

        with torch.cuda.amp.autocast(enabled=self.cfg.enable_amp):
            output_dict = self.model(input_dict)
            seg_logits = output_dict.pop("seg_logits")
            criteria = (
                self.model.module.criteria
                if comm.get_world_size() > 1
                else self.model.criteria
            )
            loss_hard = criteria(seg_logits, target_dict["hard_target"])
            loss_partial = self.partial_label_loss(
                seg_logits,
                target_dict["candidate_mask"],
                target_dict["partial_point_mask"],
                target_dict.get("candidate_weight", None),
                target_dict.get("partial_loss_weight", None),
            )
            partial_loss_scale = self.partial_label_loss_scale(target_dict)
            effective_beta_pl = self.effective_beta_pl()
            loss_partial_scaled = loss_partial * partial_loss_scale
            loss_bar = self.base_anchored_regularization()
            loss_entropy, entropy_stats = self.rcpl_entropy_regularization(
                seg_logits, target_dict
            )
            loss = (
                loss_hard
                + effective_beta_pl * loss_partial_scaled
                + loss_bar
                + loss_entropy
            )
            output_dict["loss"] = loss
            output_dict["loss_hard"] = loss_hard.detach()
            output_dict["loss_partial"] = loss_partial.detach()
            output_dict["loss_partial_scaled"] = loss_partial_scaled.detach()
            output_dict["rcpl_partial_loss_scale"] = partial_loss_scale.detach()
            output_dict["rcpl_effective_beta_pl"] = effective_beta_pl.detach()
            output_dict["loss_bar"] = loss_bar.detach()
            output_dict["loss_entropy"] = loss_entropy.detach()
            for key, value in entropy_stats.items():
                output_dict[key] = value.detach()
            for key, value in target_dict["stats"].items():
                output_dict[key] = value.detach()

        self.optimizer.zero_grad()
        if self.cfg.enable_amp:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            scaler = self.scaler.get_scale()
            self.scaler.update()
            if scaler <= self.scaler.get_scale():
                self.scheduler.step()
        else:
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

        if self.cfg.empty_cache:
            torch.cuda.empty_cache()
        self.comm_info["model_output_dict"] = output_dict

    @torch.no_grad()
    def target_calibrate_rcpl(self, input_dict):
        data_dict = self.construct_3D_vlm_input(input_dict)
        ret_dict = self.VLM_3D(data_dict)

        label = input_dict["segment"].clone()
        bg_label_mask = label == -1
        baseline_target = self.target_calibrate_from_vlm_ret(input_dict, ret_dict)
        baseline_pseudo_mask = bg_label_mask & (baseline_target != -1)
        baseline_ignore_mask = bg_label_mask & (baseline_target == -1)

        prediction = self.pseudo_label_selection(
            ret_dict["seg_preds"].clone(),
            ret_dict["all_feats"],
            input_dict["offset"].tolist(),
            ps_thresh=self.cfg.ps_thresh,
        )

        num_points = label.shape[0]
        num_classes = self.cfg.data.num_base_novels
        candidate_mask = torch.zeros(
            (num_points, num_classes),
            dtype=torch.bool,
            device=label.device,
        )
        candidate_weight = (
            torch.zeros(
                (num_points, num_classes),
                dtype=ret_dict["all_feats"].dtype,
                device=label.device,
            )
            if self.cfg.rcpl_weighted_pl
            else None
        )
        hard_target = baseline_target.clone()
        precision_proxy_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        precision_proxy_count = torch.zeros((), dtype=torch.float32, device=label.device)
        cqg_point_risk_mask = torch.zeros(
            num_points, dtype=torch.bool, device=label.device
        )
        cqg_base_conflict_mask = torch.zeros(
            num_points, dtype=torch.bool, device=label.device
        )
        region_partial_loss_weight = torch.ones(
            num_points, dtype=torch.float32, device=label.device
        )
        region_partial_loss_weight_for_stats = torch.ones(
            num_points, dtype=torch.float32, device=label.device
        )
        region_blocked_singleton_mask = torch.zeros(
            num_points, dtype=torch.bool, device=label.device
        )
        region_blocked_singleton_mask_for_stats = torch.zeros(
            num_points, dtype=torch.bool, device=label.device
        )
        v3u_soft_retain_partial_loss_weight = torch.ones(
            num_points, dtype=torch.float32, device=label.device
        )

        cqg_enable = bool(getattr(self.cfg, "rcpl_cqg_enable", False))
        cqg_logging_only = bool(
            getattr(self.cfg, "rcpl_cqg_logging_only", False)
        )
        cqg_min_conf = float(getattr(self.cfg, "rcpl_cqg_min_confidence", 0.0))
        cqg_risk_min_conf = float(
            getattr(self.cfg, "rcpl_cqg_risk_min_confidence", cqg_min_conf)
        )
        cqg_min_margin = float(getattr(self.cfg, "rcpl_cqg_min_margin", 0.0))
        cqg_risk_min_margin = float(
            getattr(self.cfg, "rcpl_cqg_risk_min_margin", cqg_min_margin)
        )
        cqg_max_candidate_count = int(
            getattr(self.cfg, "rcpl_cqg_max_candidate_count", 0)
        )
        cqg_risk_max_candidate_count = int(
            getattr(self.cfg, "rcpl_cqg_risk_max_candidate_count", cqg_max_candidate_count)
        )
        cqg_disable_risk_singleton_hard = bool(
            getattr(self.cfg, "rcpl_cqg_disable_risk_singleton_hard", False)
        )
        cqg_base_reject_enable = bool(
            getattr(self.cfg, "rcpl_cqg_base_reject_enable", False)
        )
        cqg_base_reject_prob = float(
            getattr(self.cfg, "rcpl_cqg_base_reject_prob", 0.0)
        )
        cqg_base_reject_margin = float(
            getattr(self.cfg, "rcpl_cqg_base_reject_margin", 0.0)
        )
        cqg_base_reject_require_top1 = bool(
            getattr(self.cfg, "rcpl_cqg_base_reject_require_top1", True)
        )
        cqg_base_reject_mode = str(
            getattr(self.cfg, "rcpl_cqg_base_reject_mode", "hard_reject")
        )
        cqg_base_conflict_partial_weight = float(
            getattr(self.cfg, "rcpl_cqg_base_conflict_partial_weight", 1.0)
        )
        cqg_class_quota_factor = float(
            getattr(self.cfg, "rcpl_cqg_class_quota_factor", 0.0)
        )
        cqg_risk_class_quota_factor = float(
            getattr(
                self.cfg,
                "rcpl_cqg_risk_class_quota_factor",
                cqg_class_quota_factor,
            )
        )
        cqg_class_quota_max_ratio = float(
            getattr(self.cfg, "rcpl_cqg_class_quota_max_ratio", 0.0)
        )
        cqg_risk_class_quota_max_ratio = float(
            getattr(
                self.cfg,
                "rcpl_cqg_risk_class_quota_max_ratio",
                cqg_class_quota_max_ratio,
            )
        )
        cqg_class_quota_min_count = int(
            getattr(self.cfg, "rcpl_cqg_class_quota_min_count", 1)
        )
        cqg_teacher_agreement_enable = bool(
            getattr(self.cfg, "rcpl_cqg_teacher_agreement_enable", False)
        )
        cqg_teacher_agreement_topk = int(
            getattr(self.cfg, "rcpl_cqg_teacher_agreement_topk", 0)
        )
        cqg_teacher_agreement_min_prob = float(
            getattr(self.cfg, "rcpl_cqg_teacher_agreement_min_prob", 0.0)
        )
        cqg_teacher_agreement_min_ratio = float(
            getattr(self.cfg, "rcpl_cqg_teacher_agreement_min_ratio", 0.0)
        )
        cqg_teacher_agreement_restore_empty = bool(
            getattr(self.cfg, "rcpl_cqg_teacher_agreement_restore_empty", False)
        )
        region_consistency_enable = bool(
            getattr(self.cfg, "rcpl_region_consistency_enable", False)
        )
        region_apply_mode = str(
            getattr(self.cfg, "rcpl_region_consistency_apply_mode", "stats_only")
        )
        region_apply_soft_weight = (
            region_consistency_enable and region_apply_mode == "soft_weight"
        )
        region_accept_weight = float(
            getattr(self.cfg, "rcpl_region_accept_partial_weight", 1.0)
        )
        region_downweight_weight = float(
            getattr(self.cfg, "rcpl_region_downweight_partial_weight", 0.35)
        )
        region_block_downweight_singleton = bool(
            getattr(self.cfg, "rcpl_region_block_downweight_singleton", True)
        )
        v3r_logging_enable = bool(
            getattr(self.cfg, "rcpl_v3r_logging_enable", False)
        )
        v3s_static_singleton_agreement_enable = bool(
            getattr(self.cfg, "rcpl_v3s_static_singleton_agreement_enable", False)
        )
        v3t_singleton_bucket_logging_enable = bool(
            getattr(self.cfg, "rcpl_v3t_singleton_bucket_logging_enable", False)
        )
        v3u_static_partial_soft_retain_enable = bool(
            getattr(self.cfg, "rcpl_v3u_static_partial_soft_retain_enable", False)
        )
        v3u_soft_retain_weight = float(
            getattr(self.cfg, "rcpl_v3u_soft_retain_partial_weight", 0.35)
        )
        v3u_require_teacher_top2 = bool(
            getattr(self.cfg, "rcpl_v3u_require_teacher_top2_agree", True)
        )
        v3next_candidate_fusion_enable = bool(
            getattr(self.cfg, "rcpl_v3next_candidate_fusion_enable", False)
        )
        v3next_candidate_fusion_mode = str(
            getattr(self.cfg, "rcpl_v3next_candidate_fusion_mode", "weighted")
        )
        v3next_candidate_fusion_alpha = float(
            getattr(self.cfg, "rcpl_v3next_candidate_fusion_alpha", 0.35)
        )
        v3next_soft_consistency_enable = bool(
            getattr(self.cfg, "rcpl_v3next_soft_consistency_enable", False)
        )
        v3next_soft_consistency_weight = float(
            getattr(self.cfg, "rcpl_v3next_soft_consistency_partial_weight", 0.35)
        )
        v3next_static_partial_adaptive_retain = bool(
            getattr(self.cfg, "rcpl_v3next_static_partial_adaptive_retain", False)
        )
        v3next_static_empty_rescue_enable = bool(
            getattr(self.cfg, "rcpl_v3next_static_empty_rescue_enable", False)
        )
        v3next_static_empty_rescue_weight = float(
            getattr(self.cfg, "rcpl_v3next_static_empty_rescue_partial_weight", 0.20)
        )
        v3next_static_empty_rescue_min_prob = float(
            getattr(self.cfg, "rcpl_v3next_static_empty_rescue_min_teacher_prob", 0.06)
        )
        v3next_static_empty_rescue_gap = float(
            getattr(self.cfg, "rcpl_v3next_static_empty_rescue_max_gap", 0.05)
        )
        v3next_top2_soft_label_enable = bool(
            getattr(self.cfg, "rcpl_v3next_top2_soft_label_enable", False)
        )
        v3next_top2_soft_label_weight = float(
            getattr(self.cfg, "rcpl_v3next_top2_soft_label_partial_weight", 0.45)
        )
        v3next_bucket_partial_weight_enable = bool(
            getattr(self.cfg, "rcpl_v3next_bucket_partial_weight_enable", False)
        )
        v3next_bucket_gt3_weight = float(
            getattr(self.cfg, "rcpl_v3next_bucket_gt3_partial_weight", 0.55)
        )
        v3next_bucket_static_partial_weight = float(
            getattr(self.cfg, "rcpl_v3next_bucket_static_partial_weight", 0.75)
        )

        cqg_low_conf_reject_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        cqg_low_margin_reject_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        cqg_base_reject_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        cqg_any_reject_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        cqg_risk_reject_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        cqg_before_has_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        cqg_over_count_reject_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        cqg_conf_mean_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        cqg_margin_mean_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        cqg_stat_count_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        cqg_class_quota_removed_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        cqg_class_quota_before_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        cqg_teacher_agreement_removed_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        cqg_teacher_agreement_before_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        cqg_teacher_agreement_empty_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3q_base_conflict_singleton_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3q_bcs_teacher_top1_agree_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3q_bcs_teacher_top2_agree_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3q_bcs_teacher_candidate_prob_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3q_bcs_teacher_second_prob_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3q_bcs_teacher_top2_margin_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3q_bcs_candidate_second_sim_gap_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3q_bcs_candidate_second_sim_gap_le005_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3r_point_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3r_dynamic_has_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3r_static_has_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3r_candidate_intersection_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3r_candidate_union_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3r_dynamic_candidate_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3r_static_candidate_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3r_dynamic_only_candidate_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3r_static_only_candidate_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3r_singleton_compare_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3r_singleton_agree_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3r_dynamic_singleton_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3r_dynamic_singleton_static_empty_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3r_dynamic_singleton_static_partial_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3s_static_singleton_block_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3s_static_singleton_agree_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3s_static_singleton_compare_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3t_dynamic_singleton_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3t_static_contains_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3t_static_empty_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3t_static_partial_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3t_teacher_top1_agree_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3t_teacher_top2_agree_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3t_teacher_candidate_prob_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3t_teacher_second_prob_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3t_teacher_top2_margin_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3t_candidate_second_gap_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3t_candidate_second_gap_le005_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3t_static_empty_teacher_top2_agree_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3t_static_empty_second_gap_le005_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3t_static_partial_contains_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3t_static_partial_teacher_top2_agree_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3t_static_partial_second_gap_le005_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3u_soft_retain_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3u_soft_retain_candidate_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3u_soft_retain_teacher_top2_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        v3u_soft_retain_partial_weight_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        region_agreement_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        region_entropy_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        region_base_conflict_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        region_accept_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        region_downweight_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        region_empty_restore_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        region_before_has_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        region_evaluable_sum = torch.zeros((), dtype=torch.float32, device=label.device)
        region_coverage_sum = torch.zeros((), dtype=torch.float32, device=label.device)

        offset = input_dict["offset"].tolist()
        class_ids = torch.arange(
            self.cfg.data.num_bases,
            self.cfg.data.num_base_novels,
            device=label.device,
        )
        risk_local_mask = torch.zeros(
            class_ids.shape[0], dtype=torch.bool, device=label.device
        )
        if cqg_enable:
            for class_id in getattr(self.cfg, "rcpl_entropy_risk_class_ids", []):
                class_id = int(class_id)
                local_id = class_id - self.cfg.data.num_bases
                if 0 <= local_id < risk_local_mask.shape[0]:
                    risk_local_mask[local_id] = True

        for start_idx, end_idx in zip([0] + offset[:-1], offset):
            pred_cloud = prediction[start_idx:end_idx].clone()
            feat_cloud = ret_dict["all_feats"][start_idx:end_idx].clone()
            cur_label = label[start_idx:end_idx].clone()
            cur_baseline_target = baseline_target[start_idx:end_idx].clone()
            cur_bg_mask = bg_label_mask[start_idx:end_idx]
            cur_coord = input_dict["coord"][start_idx:end_idx]
            cur_grid_coord = (
                input_dict["grid_coord"][start_idx:end_idx]
                if "grid_coord" in input_dict
                else None
            )
            bg_pred_cloud = pred_cloud[cur_bg_mask]
            bg_feat_cloud = feat_cloud[cur_bg_mask]

            current_prototypes = {}
            for class_id in bg_pred_cloud.unique():
                if class_id < 0:
                    continue
                assert class_id >= self.cfg.data.num_bases
                class_features = bg_feat_cloud[bg_pred_cloud == class_id]
                current_prototypes[class_id.item()] = class_features.mean(
                    dim=0
                )

            updated_prototypes = []
            for class_id in class_ids.tolist():
                if class_id in current_prototypes:
                    updated_prototypes.append(current_prototypes[class_id])
                else:
                    updated_prototypes.append(
                        self.vlm_novel_proto[
                            class_id - self.cfg.data.num_bases
                        ].clone()
                    )
            updated_prototypes = torch.stack(updated_prototypes)

            q_values = self.rcpl_thresholds(updated_prototypes)

            if "mask" in input_dict:
                noda_mask = input_dict["mask"][start_idx:end_idx].clone()
                target_region = (
                    (cur_label == -1)
                    & (cur_baseline_target == -1)
                    & (noda_mask == 1)
                )
            else:
                target_region = (cur_label == -1) & (cur_baseline_target == -1)

            target_idx = torch.nonzero(target_region, as_tuple=False).view(-1)
            if target_idx.numel() == 0:
                continue

            feat_target = feat_cloud[target_idx]
            chunk_size = int(
                getattr(self.cfg, "rcpl_similarity_chunk_size", 32768)
            )
            if chunk_size <= 0 or feat_target.shape[0] <= chunk_size:
                similarities = F.cosine_similarity(
                    feat_target[:, None, :],
                    updated_prototypes[None, :, :],
                    dim=-1,
                )
            else:
                similarities = torch.cat(
                    [
                        F.cosine_similarity(
                            feat_target[i : i + chunk_size, None, :],
                            updated_prototypes[None, :, :],
                            dim=-1,
                        )
                        for i in range(0, feat_target.shape[0], chunk_size)
                    ],
                    dim=0,
                )
            nonconformity = 1 - similarities
            if self.cfg.rcpl_lambda_neg > 0 and similarities.shape[1] > 1:
                top2 = similarities.topk(k=2, dim=1).values
                max_other = torch.where(
                    similarities == top2[:, :1],
                    top2[:, 1:2],
                    top2[:, :1],
                )
                nonconformity = (
                    nonconformity + self.cfg.rcpl_lambda_neg * max_other
                )

            local_candidate = nonconformity <= q_values[None, :]

            if self.cfg.rcpl_min_similarity is not None:
                local_candidate &= (
                    similarities >= self.cfg.rcpl_min_similarity
                )

            if self.cfg.rcpl_topk_fallback > 0:
                topk = min(self.cfg.rcpl_topk_fallback, similarities.shape[1])
                fallback = torch.zeros_like(local_candidate)
                fallback.scatter_(
                    1, similarities.topk(k=topk, dim=1).indices, True
                )
                empty = local_candidate.sum(dim=1, keepdim=True) == 0
                local_candidate = torch.where(
                    empty, fallback, local_candidate
                )

            global_idx = target_idx + start_idx
            local_candidate_before_gate = local_candidate.clone()
            if (
                v3r_logging_enable
                or v3s_static_singleton_agreement_enable
                or v3t_singleton_bucket_logging_enable
                or v3u_static_partial_soft_retain_enable
                or v3next_candidate_fusion_enable
                or v3next_soft_consistency_enable
                or v3next_static_empty_rescue_enable
                or v3next_top2_soft_label_enable
            ):
                static_prototypes = self.vlm_novel_proto.to(feat_target.device)
                q_values_static = self.rcpl_thresholds(static_prototypes)
                if chunk_size <= 0 or feat_target.shape[0] <= chunk_size:
                    static_similarities = F.cosine_similarity(
                        feat_target[:, None, :],
                        static_prototypes[None, :, :],
                        dim=-1,
                    )
                else:
                    static_similarities = torch.cat(
                        [
                            F.cosine_similarity(
                                feat_target[i : i + chunk_size, None, :],
                                static_prototypes[None, :, :],
                                dim=-1,
                            )
                            for i in range(0, feat_target.shape[0], chunk_size)
                        ],
                        dim=0,
                    )
                static_nonconformity = 1 - static_similarities
                if (
                    self.cfg.rcpl_lambda_neg > 0
                    and static_similarities.shape[1] > 1
                ):
                    static_top2 = static_similarities.topk(k=2, dim=1).values
                    static_max_other = torch.where(
                        static_similarities == static_top2[:, :1],
                        static_top2[:, 1:2],
                        static_top2[:, :1],
                    )
                    static_nonconformity = (
                        static_nonconformity
                        + self.cfg.rcpl_lambda_neg * static_max_other
                    )

                static_candidate = static_nonconformity <= q_values_static[None, :]
                if self.cfg.rcpl_min_similarity is not None:
                    static_candidate &= (
                        static_similarities >= self.cfg.rcpl_min_similarity
                    )
                if self.cfg.rcpl_topk_fallback > 0:
                    topk = min(
                        self.cfg.rcpl_topk_fallback, static_similarities.shape[1]
                    )
                    static_fallback = torch.zeros_like(static_candidate)
                    static_fallback.scatter_(
                        1, static_similarities.topk(k=topk, dim=1).indices, True
                    )
                    static_empty = static_candidate.sum(dim=1, keepdim=True) == 0
                    static_candidate = torch.where(
                        static_empty, static_fallback, static_candidate
                    )

                dynamic_candidate = local_candidate_before_gate
                dynamic_count = dynamic_candidate.sum(dim=1)
                static_count = static_candidate.sum(dim=1)
                candidate_intersection = dynamic_candidate & static_candidate
                candidate_union = dynamic_candidate | static_candidate
                v3r_point_sum += dynamic_candidate.new_tensor(
                    dynamic_candidate.shape[0], dtype=torch.float32
                )
                v3r_dynamic_has_sum += (dynamic_count > 0).float().sum()
                v3r_static_has_sum += (static_count > 0).float().sum()
                v3r_candidate_intersection_sum += (
                    candidate_intersection.float().sum()
                )
                v3r_candidate_union_sum += candidate_union.float().sum()
                v3r_dynamic_candidate_sum += dynamic_count.float().sum()
                v3r_static_candidate_sum += static_count.float().sum()
                v3r_dynamic_only_candidate_sum += (
                    (dynamic_candidate & (~static_candidate)).float().sum()
                )
                v3r_static_only_candidate_sum += (
                    ((~dynamic_candidate) & static_candidate).float().sum()
                )

                dynamic_singleton = dynamic_count == 1
                static_singleton = static_count == 1
                singleton_compare = dynamic_singleton & static_singleton
                v3r_dynamic_singleton_sum += dynamic_singleton.float().sum()
                v3r_dynamic_singleton_static_empty_sum += (
                    (dynamic_singleton & (static_count == 0)).float().sum()
                )
                v3r_dynamic_singleton_static_partial_sum += (
                    (dynamic_singleton & (static_count >= 2)).float().sum()
                )
                if singleton_compare.any():
                    dynamic_label = dynamic_candidate[singleton_compare].float().argmax(
                        dim=1
                    )
                    static_label = static_candidate[singleton_compare].float().argmax(
                        dim=1
                    )
                    v3r_singleton_compare_sum += singleton_compare.float().sum()
                    v3r_singleton_agree_sum += (
                        dynamic_label == static_label
                    ).float().sum()
                if v3s_static_singleton_agreement_enable and dynamic_singleton.any():
                    dynamic_singleton_label = dynamic_candidate[
                        dynamic_singleton
                    ].float().argmax(dim=1)
                    static_contains_dynamic = static_candidate[
                        dynamic_singleton
                    ].gather(1, dynamic_singleton_label[:, None]).squeeze(1)
                    v3s_static_singleton_compare_sum += dynamic_singleton.float().sum()
                    v3s_static_singleton_agree_sum += (
                        static_contains_dynamic.float().sum()
                    )
                    block_local = torch.zeros_like(dynamic_singleton)
                    block_local[dynamic_singleton] = ~static_contains_dynamic
                    if block_local.any():
                        region_blocked_singleton_mask[global_idx] |= block_local
                        region_blocked_singleton_mask_for_stats[global_idx] |= block_local
                        v3s_static_singleton_block_sum += block_local.float().sum()
                if v3next_candidate_fusion_enable:
                    mode = v3next_candidate_fusion_mode.lower()
                    if mode == "intersection":
                        local_candidate = local_candidate & static_candidate
                    elif mode == "union":
                        local_candidate = local_candidate | static_candidate
                    else:
                        alpha = min(max(v3next_candidate_fusion_alpha, 0.0), 1.0)
                        fused_similarities = (
                            similarities * (1.0 - alpha)
                            + static_similarities * alpha
                        )
                        fused_nonconformity = 1 - fused_similarities
                        if (
                            self.cfg.rcpl_lambda_neg > 0
                            and fused_similarities.shape[1] > 1
                        ):
                            fused_top2 = fused_similarities.topk(k=2, dim=1).values
                            fused_max_other = torch.where(
                                fused_similarities == fused_top2[:, :1],
                                fused_top2[:, 1:2],
                                fused_top2[:, :1],
                            )
                            fused_nonconformity = (
                                fused_nonconformity
                                + self.cfg.rcpl_lambda_neg * fused_max_other
                            )
                        local_candidate = fused_nonconformity <= q_values[None, :]
                        if self.cfg.rcpl_min_similarity is not None:
                            local_candidate &= (
                                fused_similarities >= self.cfg.rcpl_min_similarity
                            )
                        if self.cfg.rcpl_topk_fallback > 0:
                            topk = min(
                                self.cfg.rcpl_topk_fallback,
                                fused_similarities.shape[1],
                            )
                            fused_fallback = torch.zeros_like(local_candidate)
                            fused_fallback.scatter_(
                                1,
                                fused_similarities.topk(k=topk, dim=1).indices,
                                True,
                            )
                            fused_empty = local_candidate.sum(dim=1, keepdim=True) == 0
                            local_candidate = torch.where(
                                fused_empty, fused_fallback, local_candidate
                            )
            if cqg_enable:
                point_risk_mask = (local_candidate & risk_local_mask[None, :]).any(dim=1)
                cqg_point_risk_mask[global_idx] = point_risk_mask

                weight_all = torch.softmax(
                    -nonconformity / self.cfg.rcpl_weight_temp, dim=1
                )
                masked_weight = weight_all * local_candidate.float()
                normalized_candidate_weight = masked_weight / masked_weight.sum(
                    dim=1, keepdim=True
                ).clamp_min(1e-6)
                candidate_confidence = normalized_candidate_weight.max(dim=1).values
                if similarities.shape[1] >= 2:
                    top2_values = similarities.topk(k=2, dim=1).values
                    candidate_margin = top2_values[:, 0] - top2_values[:, 1]
                else:
                    candidate_margin = torch.ones_like(candidate_confidence)

                conf_th = torch.full_like(candidate_confidence, cqg_min_conf)
                conf_th = torch.where(
                    point_risk_mask,
                    conf_th.new_full(conf_th.shape, cqg_risk_min_conf),
                    conf_th,
                )
                margin_th = torch.full_like(candidate_margin, cqg_min_margin)
                margin_th = torch.where(
                    point_risk_mask,
                    margin_th.new_full(margin_th.shape, cqg_risk_min_margin),
                    margin_th,
                )
                conf_pass = candidate_confidence >= conf_th
                margin_pass = candidate_margin >= margin_th

                base_conflict = torch.zeros_like(candidate_confidence, dtype=torch.bool)
                teacher_prob = None
                if (
                    (cqg_base_reject_enable or cqg_teacher_agreement_enable)
                    and "seg_scores" in ret_dict
                    and self.cfg.data.num_bases > 0
                    and self.cfg.data.num_base_novels > self.cfg.data.num_bases
                ):
                    teacher_scores = ret_dict["seg_scores"][global_idx]
                    if teacher_scores.shape[1] >= self.cfg.data.num_base_novels:
                        teacher_prob = F.softmax(
                            teacher_scores[:, : self.cfg.data.num_base_novels].float(),
                            dim=1,
                        )

                if cqg_base_reject_enable and teacher_prob is not None:
                    base_prob, _ = teacher_prob[
                        :, : self.cfg.data.num_bases
                    ].max(dim=1)
                    novel_prob = teacher_prob[
                        :, self.cfg.data.num_bases : self.cfg.data.num_base_novels
                    ].max(dim=1).values
                    base_margin = base_prob - novel_prob
                    base_conflict = (
                        (base_prob >= cqg_base_reject_prob)
                        & (base_margin >= cqg_base_reject_margin)
                    )
                    if cqg_base_reject_require_top1:
                        base_conflict = base_conflict & (
                            teacher_prob.argmax(dim=1) < self.cfg.data.num_bases
                        )

                if cqg_enable and cqg_base_reject_enable:
                    before_candidate_count = local_candidate_before_gate.sum(dim=1)
                    base_conflict_singleton = (before_candidate_count == 1) & base_conflict
                    if base_conflict_singleton.any():
                        v3q_base_conflict_singleton_sum += (
                            base_conflict_singleton.float().sum()
                        )
                        singleton_local_idx = local_candidate_before_gate[
                            base_conflict_singleton
                        ].float().argmax(dim=1)
                        singleton_sim = similarities[
                            base_conflict_singleton
                        ].gather(1, singleton_local_idx[:, None]).squeeze(1)
                        if similarities.shape[1] > 1:
                            singleton_other_sim = similarities[
                                base_conflict_singleton
                            ].masked_fill(
                                local_candidate_before_gate[
                                    base_conflict_singleton
                                ],
                                float("-inf"),
                            ).max(dim=1).values
                            sim_gap = singleton_sim - singleton_other_sim
                            valid_gap = torch.isfinite(sim_gap)
                            if valid_gap.any():
                                v3q_bcs_candidate_second_sim_gap_sum += (
                                    sim_gap[valid_gap].sum()
                                )
                                v3q_bcs_candidate_second_sim_gap_le005_sum += (
                                    (sim_gap[valid_gap] <= 0.05).float().sum()
                                )
                        if teacher_prob is not None:
                            teacher_novel_prob = teacher_prob[
                                :, self.cfg.data.num_bases : self.cfg.data.num_base_novels
                            ][base_conflict_singleton]
                            if teacher_novel_prob.numel() > 0:
                                teacher_top1 = teacher_novel_prob.argmax(dim=1)
                                v3q_bcs_teacher_top1_agree_sum += (
                                    teacher_top1 == singleton_local_idx
                                ).float().sum()
                                k = min(2, teacher_novel_prob.shape[1])
                                teacher_topk = teacher_novel_prob.topk(k=k, dim=1)
                                v3q_bcs_teacher_top2_agree_sum += (
                                    teacher_topk.indices == singleton_local_idx[:, None]
                                ).any(dim=1).float().sum()
                                v3q_bcs_teacher_candidate_prob_sum += (
                                    teacher_novel_prob.gather(
                                        1, singleton_local_idx[:, None]
                                    ).squeeze(1).sum()
                                )
                                if teacher_novel_prob.shape[1] > 1:
                                    v3q_bcs_teacher_second_prob_sum += (
                                        teacher_topk.values[:, 1].sum()
                                    )
                                    v3q_bcs_teacher_top2_margin_sum += (
                                        teacher_topk.values[:, 0]
                                        - teacher_topk.values[:, 1]
                                    ).sum()

                    if v3t_singleton_bucket_logging_enable:
                        before_candidate_count = local_candidate_before_gate.sum(dim=1)
                        dynamic_singleton = before_candidate_count == 1
                        if dynamic_singleton.any():
                            dynamic_label = local_candidate_before_gate[
                                dynamic_singleton
                            ].float().argmax(dim=1)
                            static_count_for_bucket = static_candidate.sum(dim=1)[
                                dynamic_singleton
                            ]
                            static_contains = static_candidate[
                                dynamic_singleton
                            ].gather(1, dynamic_label[:, None]).squeeze(1)
                            static_empty_bucket = static_count_for_bucket == 0
                            static_partial_bucket = static_count_for_bucket >= 2

                            v3t_dynamic_singleton_sum += dynamic_singleton.float().sum()
                            v3t_static_contains_sum += static_contains.float().sum()
                            v3t_static_empty_sum += static_empty_bucket.float().sum()
                            v3t_static_partial_sum += static_partial_bucket.float().sum()
                            v3t_static_partial_contains_sum += (
                                static_partial_bucket & static_contains
                            ).float().sum()

                            singleton_similarities = similarities[dynamic_singleton]
                            singleton_candidate = local_candidate_before_gate[
                                dynamic_singleton
                            ]
                            selected_sim = singleton_similarities.gather(
                                1, dynamic_label[:, None]
                            ).squeeze(1)
                            if singleton_similarities.shape[1] > 1:
                                other_sim = singleton_similarities.masked_fill(
                                    singleton_candidate, float("-inf")
                                ).max(dim=1).values
                                sim_gap = selected_sim - other_sim
                                valid_gap = torch.isfinite(sim_gap)
                                if valid_gap.any():
                                    close_gap = (sim_gap <= 0.05) & valid_gap
                                    v3t_candidate_second_gap_sum += sim_gap[
                                        valid_gap
                                    ].sum()
                                    v3t_candidate_second_gap_le005_sum += (
                                        close_gap.float().sum()
                                    )
                                    v3t_static_empty_second_gap_le005_sum += (
                                        (close_gap & static_empty_bucket).float().sum()
                                    )
                                    v3t_static_partial_second_gap_le005_sum += (
                                        (close_gap & static_partial_bucket).float().sum()
                                    )

                            if teacher_prob is not None:
                                teacher_novel_prob_all = teacher_prob[
                                    :,
                                    self.cfg.data.num_bases : self.cfg.data.num_base_novels,
                                ][dynamic_singleton]
                                if teacher_novel_prob_all.numel() > 0:
                                    teacher_top1 = teacher_novel_prob_all.argmax(dim=1)
                                    v3t_teacher_top1_agree_sum += (
                                        teacher_top1 == dynamic_label
                                    ).float().sum()
                                    k = min(2, teacher_novel_prob_all.shape[1])
                                    teacher_topk = teacher_novel_prob_all.topk(
                                        k=k, dim=1
                                    )
                                    teacher_top2_agree = (
                                        teacher_topk.indices == dynamic_label[:, None]
                                    ).any(dim=1)
                                    v3t_teacher_top2_agree_sum += (
                                        teacher_top2_agree.float().sum()
                                    )
                                    v3t_static_empty_teacher_top2_agree_sum += (
                                        (
                                            teacher_top2_agree
                                            & static_empty_bucket
                                        ).float().sum()
                                    )
                                    v3t_static_partial_teacher_top2_agree_sum += (
                                        (
                                            teacher_top2_agree
                                            & static_partial_bucket
                                        ).float().sum()
                                    )
                                    v3t_teacher_candidate_prob_sum += (
                                        teacher_novel_prob_all.gather(
                                            1, dynamic_label[:, None]
                                        ).squeeze(1).sum()
                                    )
                                    if teacher_novel_prob_all.shape[1] > 1:
                                        v3t_teacher_second_prob_sum += (
                                            teacher_topk.values[:, 1].sum()
                                        )
                                        v3t_teacher_top2_margin_sum += (
                                            teacher_topk.values[:, 0]
                                            - teacher_topk.values[:, 1]
                                        ).sum()

                if cqg_base_reject_mode in ("soft_weight", "singleton_block") or cqg_logging_only:
                    cqg_base_conflict_mask[global_idx] = base_conflict
                    keep_point = conf_pass & margin_pass
                else:
                    keep_point = conf_pass & margin_pass & (~base_conflict)
                local_candidate_after_point_gate = local_candidate & keep_point[:, None]
                if not cqg_logging_only:
                    local_candidate = local_candidate_after_point_gate

                if cqg_teacher_agreement_enable and teacher_prob is not None:
                    teacher_novel_prob = teacher_prob[
                        :, self.cfg.data.num_bases : self.cfg.data.num_base_novels
                    ]
                    teacher_agreement_mask = torch.zeros_like(local_candidate)
                    if cqg_teacher_agreement_topk > 0:
                        topk = min(
                            max(cqg_teacher_agreement_topk, 1),
                            teacher_novel_prob.shape[1],
                        )
                        topk_mask = torch.zeros_like(local_candidate)
                        topk_mask.scatter_(
                            1,
                            teacher_novel_prob.topk(k=topk, dim=1).indices,
                            True,
                        )
                        teacher_agreement_mask |= topk_mask
                    if cqg_teacher_agreement_min_prob > 0:
                        teacher_agreement_mask |= (
                            teacher_novel_prob >= cqg_teacher_agreement_min_prob
                        )
                    if cqg_teacher_agreement_min_ratio > 0:
                        max_novel_prob = teacher_novel_prob.max(
                            dim=1, keepdim=True
                        ).values
                        teacher_agreement_mask |= (
                            teacher_novel_prob
                            >= max_novel_prob
                            * max(cqg_teacher_agreement_min_ratio, 0.0)
                        )
                    if not (
                        cqg_teacher_agreement_topk > 0
                        or cqg_teacher_agreement_min_prob > 0
                        or cqg_teacher_agreement_min_ratio > 0
                    ):
                        teacher_agreement_mask = torch.ones_like(local_candidate)

                    before_teacher_agreement = local_candidate.clone()
                    local_candidate = local_candidate & teacher_agreement_mask
                    before_teacher_has = before_teacher_agreement.sum(dim=1) > 0
                    empty_by_teacher = before_teacher_has & (
                        local_candidate.sum(dim=1) == 0
                    )
                    if cqg_teacher_agreement_restore_empty and empty_by_teacher.any():
                        local_candidate = torch.where(
                            empty_by_teacher[:, None],
                            before_teacher_agreement,
                            local_candidate,
                        )
                    teacher_removed = before_teacher_agreement & (~local_candidate)
                    cqg_teacher_agreement_removed_sum += (
                        teacher_removed.float().sum()
                    )
                    cqg_teacher_agreement_before_sum += (
                        before_teacher_agreement.float().sum()
                    )
                    cqg_teacher_agreement_empty_sum += empty_by_teacher.float().sum()

                if cqg_max_candidate_count > 0:
                    candidate_count_tmp = local_candidate.sum(dim=1)
                    point_max_count = torch.full(
                        candidate_count_tmp.shape,
                        max(cqg_max_candidate_count, 1),
                        dtype=torch.long,
                        device=label.device,
                    )
                    point_max_count = torch.where(
                        point_risk_mask,
                        point_max_count.new_full(
                            point_max_count.shape, max(cqg_risk_max_candidate_count, 1)
                        ),
                        point_max_count,
                    )
                    over_count_mask = candidate_count_tmp > point_max_count
                    if over_count_mask.any():
                        masked_similarity = similarities.masked_fill(
                            ~local_candidate, float("-inf")
                        )
                        sorted_idx = torch.argsort(
                            masked_similarity, dim=1, descending=True
                        )
                        rank = torch.empty_like(sorted_idx)
                        rank.scatter_(
                            1,
                            sorted_idx,
                            torch.arange(
                                sorted_idx.shape[1], device=label.device
                            )[None, :].expand_as(sorted_idx),
                        )
                        keep_by_rank = rank < point_max_count[:, None]
                        local_candidate = local_candidate & (
                            (~over_count_mask)[:, None] | keep_by_rank
                        )
                        over_removed = over_count_mask & (
                            local_candidate.sum(dim=1) < candidate_count_tmp
                        )
                        cqg_over_count_reject_sum += over_removed.float().sum()

                if (
                    cqg_class_quota_factor > 0
                    or cqg_class_quota_max_ratio > 0
                ):
                    class_counts_before = local_candidate.sum(dim=0)
                    active_class_counts = class_counts_before[
                        class_counts_before > 0
                    ].float()
                    if active_class_counts.numel() > 0:
                        num_target_points = max(local_candidate.shape[0], 1)
                        quota = torch.full(
                            class_counts_before.shape,
                            num_target_points,
                            dtype=torch.long,
                            device=label.device,
                        )
                        if cqg_class_quota_factor > 0:
                            normal_quota = torch.ceil(
                                active_class_counts.mean()
                                * max(cqg_class_quota_factor, 0.0)
                            ).long()
                            risk_quota = torch.ceil(
                                active_class_counts.mean()
                                * max(cqg_risk_class_quota_factor, 0.0)
                            ).long()
                            factor_quota = torch.where(
                                risk_local_mask,
                                risk_quota.expand_as(class_counts_before),
                                normal_quota.expand_as(class_counts_before),
                            )
                            quota = torch.minimum(quota, factor_quota)
                        if cqg_class_quota_max_ratio > 0:
                            normal_ratio_quota = torch.ceil(
                                class_counts_before.new_tensor(
                                    num_target_points
                                    * max(cqg_class_quota_max_ratio, 0.0),
                                    dtype=torch.float32,
                                )
                            ).long()
                            risk_ratio_quota = torch.ceil(
                                class_counts_before.new_tensor(
                                    num_target_points
                                    * max(cqg_risk_class_quota_max_ratio, 0.0),
                                    dtype=torch.float32,
                                )
                            ).long()
                            ratio_quota = torch.where(
                                risk_local_mask,
                                risk_ratio_quota.expand_as(class_counts_before),
                                normal_ratio_quota.expand_as(class_counts_before),
                            )
                            quota = torch.minimum(quota, ratio_quota)

                        quota = quota.clamp(
                            min=max(cqg_class_quota_min_count, 1),
                            max=num_target_points,
                        )
                        over_classes = class_counts_before > quota
                        if over_classes.any():
                            for class_offset in torch.nonzero(
                                over_classes, as_tuple=False
                            ).view(-1).tolist():
                                class_point_idx = torch.nonzero(
                                    local_candidate[:, class_offset],
                                    as_tuple=False,
                                ).view(-1)
                                keep_count = int(quota[class_offset].item())
                                if class_point_idx.numel() <= keep_count:
                                    continue
                                class_scores = similarities[
                                    class_point_idx, class_offset
                                ]
                                keep_rel = torch.topk(
                                    class_scores,
                                    k=max(keep_count, 1),
                                    largest=True,
                                ).indices
                                keep_mask = torch.zeros(
                                    class_point_idx.shape[0],
                                    dtype=torch.bool,
                                    device=label.device,
                                )
                                keep_mask[keep_rel] = True
                                drop_idx = class_point_idx[~keep_mask]
                                local_candidate[drop_idx, class_offset] = False
                            class_counts_after = local_candidate.sum(dim=0)
                            cqg_class_quota_removed_sum += (
                                class_counts_before - class_counts_after
                            ).clamp_min(0).float().sum()
                            cqg_class_quota_before_sum += (
                                class_counts_before.float().sum()
                            )

                if (
                    v3u_static_partial_soft_retain_enable
                    and cqg_base_reject_enable
                    and teacher_prob is not None
                ):
                    before_candidate_count = local_candidate_before_gate.sum(dim=1)
                    dynamic_singleton = before_candidate_count == 1
                    if dynamic_singleton.any():
                        dynamic_label = local_candidate_before_gate.float().argmax(dim=1)
                        static_count_for_retain = static_candidate.sum(dim=1)
                        static_contains_dynamic = static_candidate.gather(
                            1, dynamic_label[:, None]
                        ).squeeze(1)
                        static_partial = (
                            (static_count_for_retain >= 2)
                            & (static_count_for_retain <= self.cfg.rcpl_k_max)
                        )
                        retain_mask = (
                            dynamic_singleton
                            & base_conflict
                            & static_partial
                            & static_contains_dynamic
                        )

                        teacher_top2_agree = torch.zeros_like(retain_mask)
                        if retain_mask.any():
                            teacher_novel_prob = teacher_prob[
                                :,
                                self.cfg.data.num_bases : self.cfg.data.num_base_novels,
                            ]
                            if teacher_novel_prob.numel() > 0:
                                topk = min(2, teacher_novel_prob.shape[1])
                                teacher_topk = teacher_novel_prob.topk(k=topk, dim=1)
                                teacher_top2_agree = (
                                    teacher_topk.indices == dynamic_label[:, None]
                                ).any(dim=1)
                                if v3u_require_teacher_top2:
                                    retain_mask = retain_mask & teacher_top2_agree

                        if retain_mask.any():
                            local_candidate[retain_mask] = static_candidate[retain_mask]
                            retain_global_idx = global_idx[retain_mask]
                            retain_weight = max(v3u_soft_retain_weight, 0.0)
                            if v3next_static_partial_adaptive_retain:
                                teacher_novel_prob = teacher_prob[
                                    :,
                                    self.cfg.data.num_bases : self.cfg.data.num_base_novels,
                                ]
                                teacher_candidate_prob = teacher_novel_prob.gather(
                                    1, dynamic_label[:, None]
                                ).squeeze(1)
                                adaptive_weight = (
                                    retain_weight
                                    + teacher_candidate_prob[retain_mask] * 2.0
                                ).clamp(min=0.15, max=0.70)
                                v3u_soft_retain_partial_loss_weight[
                                    retain_global_idx
                                ] = adaptive_weight
                                v3u_soft_retain_sum += retain_mask.float().sum()
                                v3u_soft_retain_candidate_sum += static_count_for_retain[
                                    retain_mask
                                ].float().sum()
                                v3u_soft_retain_teacher_top2_sum += teacher_top2_agree[
                                    retain_mask
                                ].float().sum()
                                v3u_soft_retain_partial_weight_sum += (
                                    adaptive_weight.sum()
                                )
                                retain_mask = torch.zeros_like(retain_mask)
                            if not retain_mask.any():
                                pass
                            else:
                                v3u_soft_retain_partial_loss_weight[
                                    retain_global_idx
                                ] = retain_weight
                                v3u_soft_retain_sum += retain_mask.float().sum()
                                v3u_soft_retain_candidate_sum += static_count_for_retain[
                                    retain_mask
                                ].float().sum()
                                v3u_soft_retain_teacher_top2_sum += teacher_top2_agree[
                                    retain_mask
                                ].float().sum()
                                v3u_soft_retain_partial_weight_sum += (
                                    retain_mask.float().sum() * retain_weight
                                )

                if (
                    cqg_base_reject_enable
                    and teacher_prob is not None
                    and (
                        v3next_soft_consistency_enable
                        or v3next_static_empty_rescue_enable
                        or v3next_top2_soft_label_enable
                    )
                ):
                    before_candidate_count = local_candidate_before_gate.sum(dim=1)
                    dynamic_singleton = before_candidate_count == 1
                    if dynamic_singleton.any():
                        dynamic_label = local_candidate_before_gate.float().argmax(dim=1)
                        static_count_for_soft = static_candidate.sum(dim=1)
                        static_contains_dynamic = static_candidate.gather(
                            1, dynamic_label[:, None]
                        ).squeeze(1)
                        teacher_novel_prob = teacher_prob[
                            :,
                            self.cfg.data.num_bases : self.cfg.data.num_base_novels,
                        ]
                        topk = min(2, teacher_novel_prob.shape[1])
                        teacher_topk = teacher_novel_prob.topk(k=topk, dim=1)
                        teacher_top2_mask = torch.zeros_like(local_candidate)
                        teacher_top2_mask.scatter_(1, teacher_topk.indices, True)
                        teacher_dynamic_prob = teacher_novel_prob.gather(
                            1, dynamic_label[:, None]
                        ).squeeze(1)
                        if similarities.shape[1] > 1:
                            selected_sim = similarities.gather(
                                1, dynamic_label[:, None]
                            ).squeeze(1)
                            other_sim = similarities.masked_fill(
                                local_candidate_before_gate, float("-inf")
                            ).max(dim=1).values
                            sim_gap = selected_sim - other_sim
                        else:
                            sim_gap = torch.ones_like(teacher_dynamic_prob)

                        if v3next_soft_consistency_enable:
                            soft_mask = (
                                dynamic_singleton
                                & base_conflict
                                & (static_count_for_soft >= 2)
                                & static_contains_dynamic
                            )
                            if soft_mask.any():
                                local_candidate[soft_mask] = static_candidate[soft_mask]
                                soft_global_idx = global_idx[soft_mask]
                                v3u_soft_retain_partial_loss_weight[
                                    soft_global_idx
                                ] = max(v3next_soft_consistency_weight, 0.0)

                        if v3next_static_empty_rescue_enable:
                            rescue_mask = (
                                dynamic_singleton
                                & base_conflict
                                & (static_count_for_soft == 0)
                                & (teacher_dynamic_prob >= v3next_static_empty_rescue_min_prob)
                                & (sim_gap <= v3next_static_empty_rescue_gap)
                            )
                            if rescue_mask.any():
                                local_candidate[rescue_mask] = teacher_top2_mask[rescue_mask]
                                rescue_global_idx = global_idx[rescue_mask]
                                v3u_soft_retain_partial_loss_weight[
                                    rescue_global_idx
                                ] = max(v3next_static_empty_rescue_weight, 0.0)

                        if v3next_top2_soft_label_enable:
                            top2_mask = dynamic_singleton & base_conflict
                            if top2_mask.any():
                                candidate_top2 = torch.zeros_like(local_candidate)
                                candidate_top2.scatter_(
                                    1,
                                    similarities.topk(k=topk, dim=1).indices,
                                    True,
                                )
                                local_candidate[top2_mask] = (
                                    candidate_top2[top2_mask]
                                    | teacher_top2_mask[top2_mask]
                                )
                                top2_global_idx = global_idx[top2_mask]
                                v3u_soft_retain_partial_loss_weight[
                                    top2_global_idx
                                ] = max(v3next_top2_soft_label_weight, 0.0)

                before_has = local_candidate_before_gate.sum(dim=1) > 0
                if cqg_logging_only:
                    after_has = local_candidate_after_point_gate.sum(dim=1) > 0
                else:
                    after_has = local_candidate.sum(dim=1) > 0
                rejected = before_has & (~after_has)
                cqg_before_has_sum += before_has.float().sum()
                cqg_any_reject_sum += rejected.float().sum()
                cqg_risk_reject_sum += (rejected & point_risk_mask).float().sum()
                cqg_low_conf_reject_sum += (before_has & (~conf_pass)).float().sum()
                cqg_low_margin_reject_sum += (before_has & (~margin_pass)).float().sum()
                cqg_base_reject_sum += (before_has & base_conflict).float().sum()
                valid_stat_mask = before_has
                if valid_stat_mask.any():
                    cqg_conf_mean_sum += candidate_confidence[valid_stat_mask].sum()
                    cqg_margin_mean_sum += candidate_margin[valid_stat_mask].sum()
                    cqg_stat_count_sum += valid_stat_mask.float().sum()

            region_candidate_prior_local = None
            if region_consistency_enable:
                region_input = (
                    cur_grid_coord[target_idx]
                    if cur_grid_coord is not None
                    else cur_coord[target_idx]
                )
                region_result = self.rcpl_region_consistency(
                    region_input,
                    local_candidate,
                    similarities,
                    local_candidate_before_gate.sum(dim=1) > 0,
                    cqg_base_conflict_mask[global_idx],
                )
                region_stats = region_result["stats"]
                region_before_has_sum += region_stats["before_has_sum"]
                region_evaluable_sum += region_stats["evaluable_sum"]
                region_agreement_sum += region_stats["agreement_sum"]
                region_entropy_sum += region_stats["entropy_sum"]
                region_base_conflict_sum += region_stats["base_conflict_sum"]
                region_accept_sum += region_stats["accept_sum"]
                region_downweight_sum += region_stats["downweight_sum"]
                region_empty_restore_sum += region_stats["empty_restore_sum"]
                region_coverage_sum += region_stats["coverage_sum"]
                region_partial_loss_weight_for_stats[global_idx] = (
                    region_result["partial_loss_weight"].clamp_min(0.0)
                )
                if region_block_downweight_singleton:
                    region_blocked_singleton_mask_for_stats[global_idx] = (
                        region_result["singleton_block_mask"]
                    )
                if region_apply_soft_weight:
                    region_candidate_prior_local = region_result["candidate_prior"]
                    region_partial_loss_weight[global_idx] = region_result[
                        "partial_loss_weight"
                    ].clamp_min(0.0)
                    if region_block_downweight_singleton:
                        region_blocked_singleton_mask[global_idx] = region_result[
                            "singleton_block_mask"
                        ]

            candidate_count_local = local_candidate.sum(dim=1)
            has_candidate = candidate_count_local > 0
            pred_target = pred_cloud[target_idx]
            pred_is_novel = (
                (pred_target >= self.cfg.data.num_bases)
                & (pred_target < self.cfg.data.num_base_novels)
            )
            proxy_mask = has_candidate & pred_is_novel
            if proxy_mask.any():
                pred_local_idx = pred_target[proxy_mask] - self.cfg.data.num_bases
                proxy_hit = local_candidate[proxy_mask, pred_local_idx]
                precision_proxy_sum += proxy_hit.float().sum()
                precision_proxy_count += proxy_mask.float().sum()
            candidate_mask[global_idx[:, None], class_ids[None, :]] = (
                local_candidate
            )

            if candidate_weight is not None:
                weights = torch.softmax(
                    -nonconformity / self.cfg.rcpl_weight_temp, dim=1
                )
                if (
                    region_apply_soft_weight
                    and region_candidate_prior_local is not None
                ):
                    weights = weights * region_candidate_prior_local
                weights = weights * local_candidate.float()
                weights = weights / weights.sum(
                    dim=1, keepdim=True
                ).clamp_min(1e-6)
                candidate_weight[global_idx[:, None], class_ids[None, :]] = (
                    weights
                )

        candidate_count = candidate_mask.sum(dim=1)
        singleton_mask_raw = (candidate_count == 1) & baseline_ignore_mask
        risk_blocked_singleton_mask = (
            singleton_mask_raw & cqg_point_risk_mask
            if (cqg_enable and cqg_disable_risk_singleton_hard)
            else torch.zeros_like(singleton_mask_raw)
        )
        base_blocked_singleton_mask = (
            singleton_mask_raw & cqg_base_conflict_mask
            if (
                cqg_enable
                and cqg_base_reject_enable
                and not cqg_logging_only
                and cqg_base_reject_mode in ("soft_weight", "singleton_block")
            )
            else torch.zeros_like(singleton_mask_raw)
        )
        blocked_singleton_mask = (
            risk_blocked_singleton_mask
            | base_blocked_singleton_mask
            | region_blocked_singleton_mask
        )
        singleton_mask = singleton_mask_raw & (~blocked_singleton_mask)
        partial_point_mask = (
            (candidate_count >= 2)
            & (candidate_count <= self.cfg.rcpl_k_max)
            & baseline_ignore_mask
        )
        too_many_mask = (candidate_count > self.cfg.rcpl_k_max) & baseline_ignore_mask
        rcpl_ignore_mask = baseline_ignore_mask & ~(singleton_mask | partial_point_mask)

        if singleton_mask.any():
            hard_target[singleton_mask] = candidate_mask[
                singleton_mask
            ].float().argmax(dim=1)
        hard_target[partial_point_mask | too_many_mask] = -1

        num_points_tensor = torch.tensor(
            max(num_points, 1), dtype=torch.float32, device=label.device
        )
        unknown_count = bg_label_mask.float().sum().clamp_min(1.0)
        baseline_ignore_count = baseline_ignore_mask.float().sum().clamp_min(1.0)
        baseline_pseudo_count = baseline_pseudo_mask.float().sum()

        def ratio(mask, denom_mask=None):
            if denom_mask is None:
                return mask.float().sum() / num_points_tensor
            return (mask & denom_mask).float().sum() / denom_mask.float().sum().clamp_min(1.0)

        def mean_count(mask=None):
            if mask is None:
                return candidate_count.float().sum() / num_points_tensor
            return (
                candidate_count[mask].float().sum()
                / mask.float().sum().clamp_min(1.0)
            )

        baseline_kept = (
            (hard_target == baseline_target) & baseline_pseudo_mask
        ).float().sum()
        candidate_precision_proxy = (
            precision_proxy_sum / precision_proxy_count.clamp_min(1.0)
        )
        partial_loss_weight = torch.ones(
            num_points, dtype=torch.float32, device=label.device
        )
        if (
            cqg_enable
            and cqg_base_reject_enable
            and not cqg_logging_only
            and cqg_base_reject_mode == "soft_weight"
        ):
            partial_loss_weight = torch.where(
                cqg_base_conflict_mask,
                partial_loss_weight.new_full(
                    partial_loss_weight.shape,
                    max(cqg_base_conflict_partial_weight, 0.0),
                ),
                partial_loss_weight,
            )
        if region_apply_soft_weight:
            partial_loss_weight = partial_loss_weight * region_partial_loss_weight
        if v3u_static_partial_soft_retain_enable:
            partial_loss_weight = partial_loss_weight * v3u_soft_retain_partial_loss_weight
        if (
            v3next_soft_consistency_enable
            or v3next_static_empty_rescue_enable
            or v3next_top2_soft_label_enable
        ):
            partial_loss_weight = partial_loss_weight * v3u_soft_retain_partial_loss_weight
        if v3next_bucket_partial_weight_enable:
            gt3_mask = candidate_count > 3
            static_partial_supported = (
                (v3u_soft_retain_partial_loss_weight < 1.0)
                & partial_point_mask
            )
            partial_loss_weight = torch.where(
                gt3_mask,
                partial_loss_weight.new_full(
                    partial_loss_weight.shape,
                    max(v3next_bucket_gt3_weight, 0.0),
                ),
                partial_loss_weight,
            )
            partial_loss_weight = torch.where(
                static_partial_supported,
                partial_loss_weight.new_full(
                    partial_loss_weight.shape,
                    max(v3next_bucket_static_partial_weight, 0.0),
                ),
                partial_loss_weight,
            )
        stats = {
            "rcpl_candidate_size": candidate_count.float().mean(),
            "rcpl_candidate_size_unknown": mean_count(bg_label_mask),
            "rcpl_candidate_size_on_baseline_ignore": mean_count(
                baseline_ignore_mask
            ),
            "rcpl_singleton_ratio": singleton_mask.float().mean(),
            "rcpl_singleton_ratio_unknown": ratio(
                singleton_mask, bg_label_mask
            ),
            "rcpl_partial_ratio": partial_point_mask.float().mean(),
            "rcpl_partial_ratio_unknown": ratio(
                partial_point_mask, bg_label_mask
            ),
            "rcpl_ignore_ratio": rcpl_ignore_mask.float().mean(),
            "rcpl_unknown_ignore_ratio": ratio(rcpl_ignore_mask, bg_label_mask),
            "rcpl_ignore_ratio_on_baseline_ignore": (
                rcpl_ignore_mask.float().sum() / baseline_ignore_count
            ),
            "baseline_pseudo_ratio": baseline_pseudo_mask.float().mean(),
            "baseline_pseudo_ratio_unknown": (
                baseline_pseudo_count / unknown_count
            ),
            "baseline_ignore_ratio": baseline_ignore_mask.float().mean(),
            "baseline_ignore_ratio_unknown": (
                baseline_ignore_mask.float().sum() / unknown_count
            ),
            "baseline_kept_by_rcpl_ratio": (
                baseline_kept / baseline_pseudo_count.clamp_min(1.0)
            ),
            "rcpl_added_singleton_ratio_on_baseline_ignore": (
                singleton_mask.float().sum() / baseline_ignore_count
            ),
            "rcpl_added_partial_ratio_on_baseline_ignore": (
                partial_point_mask.float().sum() / baseline_ignore_count
            ),
            "candidate_precision_proxy": candidate_precision_proxy,
            "candidate_precision_proxy_count": precision_proxy_count,
            "hard_supervision_ratio": (hard_target != -1).float().mean(),
            "partial_to_hard_ratio": (
                partial_point_mask.float().sum()
                / (hard_target != -1).float().sum().clamp_min(1.0)
            ),
            "rcpl_cqg_candidate_reject_ratio": (
                cqg_any_reject_sum / cqg_before_has_sum.clamp_min(1.0)
            ),
            "rcpl_cqg_logging_only": torch.tensor(
                float(cqg_logging_only), dtype=torch.float32, device=label.device
            ),
            "rcpl_cqg_risk_reject_ratio": (
                cqg_risk_reject_sum / cqg_before_has_sum.clamp_min(1.0)
            ),
            "rcpl_cqg_low_conf_reject_ratio": (
                cqg_low_conf_reject_sum / cqg_before_has_sum.clamp_min(1.0)
            ),
            "rcpl_cqg_low_margin_reject_ratio": (
                cqg_low_margin_reject_sum / cqg_before_has_sum.clamp_min(1.0)
            ),
            "rcpl_cqg_base_reject_ratio": (
                cqg_base_reject_sum / cqg_before_has_sum.clamp_min(1.0)
            ),
            "rcpl_cqg_over_count_reject_ratio": (
                cqg_over_count_reject_sum / cqg_before_has_sum.clamp_min(1.0)
            ),
            "rcpl_cqg_class_quota_removed_ratio": (
                cqg_class_quota_removed_sum
                / cqg_class_quota_before_sum.clamp_min(1.0)
            ),
            "rcpl_cqg_teacher_agreement_removed_ratio": (
                cqg_teacher_agreement_removed_sum
                / cqg_teacher_agreement_before_sum.clamp_min(1.0)
            ),
            "rcpl_cqg_teacher_agreement_empty_ratio": (
                cqg_teacher_agreement_empty_sum
                / cqg_before_has_sum.clamp_min(1.0)
            ),
            "rcpl_cqg_singleton_blocked_ratio": (
                blocked_singleton_mask.float().sum()
                / baseline_ignore_count
            ),
            "rcpl_cqg_base_singleton_blocked_ratio": (
                base_blocked_singleton_mask.float().sum()
                / baseline_ignore_count
            ),
            "rcpl_cqg_partial_loss_weight_mean": (
                partial_loss_weight[partial_point_mask].mean()
                if partial_point_mask.any()
                else partial_loss_weight.new_tensor(0.0)
            ),
            "rcpl_cqg_candidate_confidence_mean": (
                cqg_conf_mean_sum / cqg_stat_count_sum.clamp_min(1.0)
            ),
            "rcpl_cqg_candidate_margin_mean": (
                cqg_margin_mean_sum / cqg_stat_count_sum.clamp_min(1.0)
            ),
            "rcpl_v3q_base_conflict_singleton_ratio_on_baseline_ignore": (
                v3q_base_conflict_singleton_sum / baseline_ignore_count
            ),
            "rcpl_v3q_bcs_teacher_novel_top1_agree_ratio": (
                v3q_bcs_teacher_top1_agree_sum
                / v3q_base_conflict_singleton_sum.clamp_min(1.0)
            ),
            "rcpl_v3q_bcs_teacher_novel_top2_agree_ratio": (
                v3q_bcs_teacher_top2_agree_sum
                / v3q_base_conflict_singleton_sum.clamp_min(1.0)
            ),
            "rcpl_v3q_bcs_teacher_candidate_prob_mean": (
                v3q_bcs_teacher_candidate_prob_sum
                / v3q_base_conflict_singleton_sum.clamp_min(1.0)
            ),
            "rcpl_v3q_bcs_teacher_second_prob_mean": (
                v3q_bcs_teacher_second_prob_sum
                / v3q_base_conflict_singleton_sum.clamp_min(1.0)
            ),
            "rcpl_v3q_bcs_teacher_top2_margin_mean": (
                v3q_bcs_teacher_top2_margin_sum
                / v3q_base_conflict_singleton_sum.clamp_min(1.0)
            ),
            "rcpl_v3q_bcs_candidate_second_sim_gap_mean": (
                v3q_bcs_candidate_second_sim_gap_sum
                / v3q_base_conflict_singleton_sum.clamp_min(1.0)
            ),
            "rcpl_v3q_bcs_candidate_second_sim_gap_le005_ratio": (
                v3q_bcs_candidate_second_sim_gap_le005_sum
                / v3q_base_conflict_singleton_sum.clamp_min(1.0)
            ),
            "rcpl_v3r_dynamic_candidate_has_ratio": (
                v3r_dynamic_has_sum / v3r_point_sum.clamp_min(1.0)
            ),
            "rcpl_v3r_static_candidate_has_ratio": (
                v3r_static_has_sum / v3r_point_sum.clamp_min(1.0)
            ),
            "rcpl_v3r_dynamic_static_candidate_iou": (
                v3r_candidate_intersection_sum
                / v3r_candidate_union_sum.clamp_min(1.0)
            ),
            "rcpl_v3r_dynamic_only_candidate_ratio": (
                v3r_dynamic_only_candidate_sum
                / v3r_dynamic_candidate_sum.clamp_min(1.0)
            ),
            "rcpl_v3r_static_only_candidate_ratio": (
                v3r_static_only_candidate_sum
                / v3r_static_candidate_sum.clamp_min(1.0)
            ),
            "rcpl_v3r_singleton_label_agree_ratio": (
                v3r_singleton_agree_sum
                / v3r_singleton_compare_sum.clamp_min(1.0)
            ),
            "rcpl_v3r_dynamic_singleton_static_empty_ratio": (
                v3r_dynamic_singleton_static_empty_sum
                / v3r_dynamic_singleton_sum.clamp_min(1.0)
            ),
            "rcpl_v3r_dynamic_singleton_static_partial_ratio": (
                v3r_dynamic_singleton_static_partial_sum
                / v3r_dynamic_singleton_sum.clamp_min(1.0)
            ),
            "rcpl_v3s_static_singleton_agree_ratio": (
                v3s_static_singleton_agree_sum
                / v3s_static_singleton_compare_sum.clamp_min(1.0)
            ),
            "rcpl_v3s_static_singleton_blocked_ratio": (
                v3s_static_singleton_block_sum / baseline_ignore_count
            ),
            "rcpl_v3t_dynamic_singleton_ratio_on_baseline_ignore": (
                v3t_dynamic_singleton_sum / baseline_ignore_count
            ),
            "rcpl_v3t_static_contains_ratio": (
                v3t_static_contains_sum / v3t_dynamic_singleton_sum.clamp_min(1.0)
            ),
            "rcpl_v3t_static_empty_ratio": (
                v3t_static_empty_sum / v3t_dynamic_singleton_sum.clamp_min(1.0)
            ),
            "rcpl_v3t_static_partial_ratio": (
                v3t_static_partial_sum / v3t_dynamic_singleton_sum.clamp_min(1.0)
            ),
            "rcpl_v3t_static_partial_contains_ratio": (
                v3t_static_partial_contains_sum / v3t_static_partial_sum.clamp_min(1.0)
            ),
            "rcpl_v3t_teacher_novel_top1_agree_ratio": (
                v3t_teacher_top1_agree_sum / v3t_dynamic_singleton_sum.clamp_min(1.0)
            ),
            "rcpl_v3t_teacher_novel_top2_agree_ratio": (
                v3t_teacher_top2_agree_sum / v3t_dynamic_singleton_sum.clamp_min(1.0)
            ),
            "rcpl_v3t_teacher_candidate_prob_mean": (
                v3t_teacher_candidate_prob_sum
                / v3t_dynamic_singleton_sum.clamp_min(1.0)
            ),
            "rcpl_v3t_teacher_second_prob_mean": (
                v3t_teacher_second_prob_sum / v3t_dynamic_singleton_sum.clamp_min(1.0)
            ),
            "rcpl_v3t_teacher_top2_margin_mean": (
                v3t_teacher_top2_margin_sum
                / v3t_dynamic_singleton_sum.clamp_min(1.0)
            ),
            "rcpl_v3t_candidate_second_gap_mean": (
                v3t_candidate_second_gap_sum
                / v3t_dynamic_singleton_sum.clamp_min(1.0)
            ),
            "rcpl_v3t_candidate_second_gap_le005_ratio": (
                v3t_candidate_second_gap_le005_sum
                / v3t_dynamic_singleton_sum.clamp_min(1.0)
            ),
            "rcpl_v3t_static_empty_teacher_top2_agree_ratio": (
                v3t_static_empty_teacher_top2_agree_sum
                / v3t_static_empty_sum.clamp_min(1.0)
            ),
            "rcpl_v3t_static_empty_second_gap_le005_ratio": (
                v3t_static_empty_second_gap_le005_sum
                / v3t_static_empty_sum.clamp_min(1.0)
            ),
            "rcpl_v3t_static_partial_teacher_top2_agree_ratio": (
                v3t_static_partial_teacher_top2_agree_sum
                / v3t_static_partial_sum.clamp_min(1.0)
            ),
            "rcpl_v3t_static_partial_second_gap_le005_ratio": (
                v3t_static_partial_second_gap_le005_sum
                / v3t_static_partial_sum.clamp_min(1.0)
            ),
            "rcpl_v3u_static_partial_soft_retain_ratio_on_baseline_ignore": (
                v3u_soft_retain_sum / baseline_ignore_count
            ),
            "rcpl_v3u_soft_retain_to_base_conflict_singleton_ratio": (
                v3u_soft_retain_sum
                / v3q_base_conflict_singleton_sum.clamp_min(1.0)
            ),
            "rcpl_v3u_soft_retain_candidate_size_mean": (
                v3u_soft_retain_candidate_sum / v3u_soft_retain_sum.clamp_min(1.0)
            ),
            "rcpl_v3u_soft_retain_teacher_top2_agree_ratio": (
                v3u_soft_retain_teacher_top2_sum
                / v3u_soft_retain_sum.clamp_min(1.0)
            ),
            "rcpl_v3u_soft_retain_partial_weight_mean": (
                v3u_soft_retain_partial_weight_sum
                / v3u_soft_retain_sum.clamp_min(1.0)
            ),
            "rcpl_region_candidate_agreement_mean": (
                region_agreement_sum / region_evaluable_sum.clamp_min(1.0)
            ),
            "rcpl_region_candidate_entropy_mean": (
                region_entropy_sum / region_evaluable_sum.clamp_min(1.0)
            ),
            "rcpl_region_base_conflict_ratio": (
                region_base_conflict_sum / region_evaluable_sum.clamp_min(1.0)
            ),
            "rcpl_region_accept_ratio": (
                region_accept_sum / region_evaluable_sum.clamp_min(1.0)
            ),
            "rcpl_region_downweight_ratio": (
                region_downweight_sum / region_evaluable_sum.clamp_min(1.0)
            ),
            "rcpl_region_empty_restore_ratio": (
                region_empty_restore_sum / region_evaluable_sum.clamp_min(1.0)
            ),
            "rcpl_region_candidate_coverage_on_baseline_ignore": (
                region_coverage_sum / baseline_ignore_count
            ),
            "rcpl_region_evaluable_ratio": (
                region_evaluable_sum / region_before_has_sum.clamp_min(1.0)
            ),
            "rcpl_region_partial_loss_weight_mean": (
                region_partial_loss_weight_for_stats[partial_point_mask].mean()
                if partial_point_mask.any()
                else region_partial_loss_weight_for_stats.new_tensor(0.0)
            ),
            "rcpl_region_singleton_blocked_ratio": (
                region_blocked_singleton_mask_for_stats.float().sum()
                / baseline_ignore_count
            ),
        }
        hist_masks = {
            "0": candidate_count == 0,
            "1": candidate_count == 1,
            "2": candidate_count == 2,
            "3": candidate_count == 3,
            "gt3": candidate_count > 3,
        }
        for name, hist_mask in hist_masks.items():
            stats[f"candidate_size_histogram_{name}"] = ratio(hist_mask)
            stats[f"candidate_size_histogram_unknown_{name}"] = ratio(
                hist_mask, bg_label_mask
            )
            stats[f"candidate_size_histogram_baseline_ignore_{name}"] = ratio(
                hist_mask, baseline_ignore_mask
            )
        return {
            "hard_target": hard_target,
            "candidate_mask": candidate_mask,
            "candidate_weight": candidate_weight,
            "partial_loss_weight": partial_loss_weight,
            "singleton_mask": singleton_mask,
            "partial_point_mask": partial_point_mask,
            "vlm_feats": ret_dict["all_feats"].detach(),
            "stats": stats,
        }

    @torch.no_grad()
    def rcpl_region_consistency(
        self,
        region_input,
        local_candidate,
        similarities,
        before_has,
        base_conflict,
    ):
        device = local_candidate.device
        num_points = local_candidate.shape[0]
        num_classes = local_candidate.shape[1]
        def scalar_zero():
            return torch.zeros((), dtype=torch.float32, device=device)

        result = {
            "candidate_prior": torch.ones(
                (num_points, num_classes), dtype=torch.float32, device=device
            ),
            "partial_loss_weight": torch.ones(
                num_points, dtype=torch.float32, device=device
            ),
            "singleton_block_mask": torch.zeros(
                num_points, dtype=torch.bool, device=device
            ),
            "stats": {
                "before_has_sum": scalar_zero(),
                "evaluable_sum": scalar_zero(),
                "agreement_sum": scalar_zero(),
                "entropy_sum": scalar_zero(),
                "base_conflict_sum": scalar_zero(),
                "accept_sum": scalar_zero(),
                "downweight_sum": scalar_zero(),
                "empty_restore_sum": scalar_zero(),
                "coverage_sum": scalar_zero(),
            },
        }
        if num_points == 0 or num_classes == 0:
            return result

        region_grid_size = max(
            int(getattr(self.cfg, "rcpl_region_grid_size", 4)), 1
        )
        region_min_points = max(
            int(getattr(self.cfg, "rcpl_region_min_points", 8)), 1
        )
        region_min_agreement = float(
            getattr(self.cfg, "rcpl_region_min_agreement", 0.55)
        )
        region_max_entropy = float(
            getattr(self.cfg, "rcpl_region_max_entropy", 0.70)
        )
        region_max_base_conflict = float(
            getattr(self.cfg, "rcpl_region_max_base_conflict", 0.60)
        )
        region_min_coverage = float(
            getattr(self.cfg, "rcpl_region_min_coverage", 0.20)
        )
        region_prior_strength = float(
            getattr(self.cfg, "rcpl_region_candidate_prior_strength", 0.35)
        )
        region_accept_weight = float(
            getattr(self.cfg, "rcpl_region_accept_partial_weight", 1.0)
        )
        region_downweight_weight = float(
            getattr(self.cfg, "rcpl_region_downweight_partial_weight", 0.35)
        )
        region_block_downweight_singleton = bool(
            getattr(self.cfg, "rcpl_region_block_downweight_singleton", True)
        )
        region_restore_empty = bool(
            getattr(self.cfg, "rcpl_region_restore_empty", False)
        )

        if torch.is_floating_point(region_input):
            region_scale = float(getattr(self.cfg, "rcpl_region_coord_scale", 0.08))
            region_scale = max(region_scale, 1e-6)
            region_coord = torch.floor(region_input.float() / region_scale).long()
        else:
            region_coord = torch.div(
                region_input.long(),
                region_grid_size,
                rounding_mode="floor",
            )
        if region_coord.ndim == 1:
            region_coord = region_coord[:, None]

        unique_region, inverse = torch.unique(
            region_coord.contiguous(), dim=0, return_inverse=True
        )
        if inverse.numel() == 0:
            return result

        log_base = torch.log(
            torch.tensor(max(num_classes, 2), dtype=torch.float32, device=device)
        )

        for region_id in range(int(unique_region.shape[0])):
            region_mask = inverse == region_id
            if not region_mask.any():
                continue

            region_before_mask = region_mask & before_has
            before_count = int(region_before_mask.sum().item())
            if before_count == 0:
                continue
            result["stats"]["before_has_sum"] += region_before_mask.float().sum()

            region_candidate = local_candidate[region_before_mask]
            region_candidate_count = region_candidate.sum(dim=1)
            valid_mask = region_candidate_count > 0
            valid_count = int(valid_mask.sum().item())
            if valid_count == 0:
                continue

            valid_candidate = region_candidate[valid_mask]
            valid_base_conflict = base_conflict[region_before_mask][valid_mask]
            class_count = valid_candidate.float().sum(dim=0)
            total_candidate = class_count.sum().clamp_min(1.0)
            top_count = class_count.max()
            agreement = top_count / total_candidate
            class_prob = class_count / total_candidate
            entropy = (
                -(class_prob[class_prob > 0] * class_prob[class_prob > 0].log()).sum()
                / log_base
            )
            coverage = valid_count / float(before_count)
            base_conflict_ratio = valid_base_conflict.float().mean()

            result["stats"]["evaluable_sum"] += torch.tensor(
                float(valid_count), dtype=torch.float32, device=device
            )
            result["stats"]["agreement_sum"] += agreement * valid_count
            result["stats"]["entropy_sum"] += entropy * valid_count
            result["stats"]["base_conflict_sum"] += (
                base_conflict_ratio * valid_count
            )
            result["stats"]["coverage_sum"] += (
                torch.tensor(coverage, dtype=torch.float32, device=device)
                * valid_count
            )

            accepted = (
                valid_count >= region_min_points
                and float(agreement.item()) >= region_min_agreement
                and float(entropy.item()) <= region_max_entropy
                and float(base_conflict_ratio.item()) <= region_max_base_conflict
                and coverage >= region_min_coverage
            )
            if accepted:
                result["stats"]["accept_sum"] += torch.tensor(
                    float(valid_count), dtype=torch.float32, device=device
                )
            else:
                result["stats"]["downweight_sum"] += torch.tensor(
                    float(valid_count), dtype=torch.float32, device=device
                )

            prior = 1.0 + region_prior_strength * class_prob[None, :]
            result["candidate_prior"][region_before_mask] = prior.expand(
                before_count, -1
            )
            if accepted:
                result["partial_loss_weight"][region_before_mask] = region_accept_weight
            else:
                result["partial_loss_weight"][region_before_mask] = (
                    region_downweight_weight
                )
                if region_block_downweight_singleton:
                    singleton_mask = region_candidate_count == 1
                    if singleton_mask.any():
                        full_singleton_mask = torch.zeros_like(region_before_mask)
                        full_singleton_mask[region_before_mask] = singleton_mask
                        result["singleton_block_mask"] |= full_singleton_mask

            if region_restore_empty and (~valid_mask).any():
                empty_mask = torch.zeros_like(region_before_mask)
                empty_mask[region_before_mask] = ~valid_mask
                if empty_mask.any() and accepted:
                    top_class = int(class_count.argmax().item())
                    result["candidate_prior"][empty_mask] = 1.0
                    result["candidate_prior"][empty_mask, top_class] = (
                        1.0 + region_prior_strength
                    )
                    result["stats"]["empty_restore_sum"] += torch.tensor(
                        float(empty_mask.sum().item()),
                        dtype=torch.float32,
                        device=device,
                    )

        return result

    @torch.no_grad()
    def rcpl_thresholds(self, updated_prototypes):
        if hasattr(self, "rcpl_support_q"):
            q_support = self.rcpl_support_q.to(updated_prototypes.device)
        else:
            q_support = torch.full(
                (updated_prototypes.shape[0],),
                1 - self.cfg.ai_thresh,
                dtype=updated_prototypes.dtype,
                device=updated_prototypes.device,
            )

        if self.cfg.rcpl_threshold_mode == "fixed":
            q_values = torch.full_like(q_support, 1 - self.cfg.ai_thresh)
        elif self.cfg.rcpl_threshold_mode == "support":
            q_values = q_support + self.cfg.rcpl_quantile_margin
        elif self.cfg.rcpl_threshold_mode == "hybrid":
            q_base = torch.quantile(
                q_support.float(),
                1 - self.cfg.rcpl_alpha,
            ).to(q_support.dtype)
            q_values = (
                self.cfg.rcpl_eta * q_support
                + (1 - self.cfg.rcpl_eta) * q_base
                + self.cfg.rcpl_quantile_margin
            )
        else:
            raise ValueError(
                f"Unknown rcpl_threshold_mode: {self.cfg.rcpl_threshold_mode}"
            )

        return q_values.clamp(
            min=self.cfg.rcpl_q_min,
            max=self.cfg.rcpl_q_max,
        )

    def partial_label_loss(
        self,
        seg_logits,
        candidate_mask,
        partial_point_mask,
        candidate_weight,
        partial_loss_weight=None,
    ):
        if not partial_point_mask.any():
            return seg_logits.sum() * 0
        prob = F.softmax(seg_logits, dim=1)
        if candidate_weight is None:
            candidate_prob = (
                prob * candidate_mask.float()
            ).sum(dim=1).clamp_min(1e-6)
        else:
            candidate_prob = (
                prob * candidate_weight
            ).sum(dim=1).clamp_min(1e-6)
        point_loss = -candidate_prob[partial_point_mask].log()
        if partial_loss_weight is None:
            return point_loss.mean()
        weight = partial_loss_weight[partial_point_mask].to(point_loss.dtype)
        return (point_loss * weight).sum() / weight.sum().clamp_min(1e-6)

    def partial_label_loss_scale(self, target_dict):
        mode = getattr(self.cfg, "rcpl_partial_loss_scale", "none")
        candidate_mask = target_dict["candidate_mask"]
        partial_mask = target_dict["partial_point_mask"]
        hard_target = target_dict["hard_target"]
        scale = candidate_mask.new_tensor(1.0, dtype=torch.float32)
        if mode in (None, "", "none"):
            return scale

        partial_count = partial_mask.float().sum()
        if mode == "all_points":
            return partial_count / max(candidate_mask.shape[0], 1)
        if mode == "hard_points":
            hard_count = (hard_target != -1).float().sum().clamp_min(1.0)
            return partial_count / hard_count
        if mode == "sqrt_hard_points":
            hard_count = (hard_target != -1).float().sum().clamp_min(1.0)
            return torch.sqrt((partial_count / hard_count).clamp_min(0.0))
        raise ValueError(f"Unknown rcpl_partial_loss_scale: {mode}")

    def effective_beta_pl(self):
        beta = float(getattr(self.cfg, "rcpl_beta_pl", 0.0))
        warmup_epochs = int(getattr(self.cfg, "rcpl_partial_warmup_epochs", 0))
        if warmup_epochs <= 0:
            return next(self.model.parameters()).new_tensor(beta)
        if self.epoch < warmup_epochs:
            return next(self.model.parameters()).new_tensor(0.0)
        return next(self.model.parameters()).new_tensor(beta)

    def rcpl_entropy_enabled(self):
        return (
            getattr(self.cfg, "rcpl_cond_entropy_weight", 0) > 0
            or getattr(self.cfg, "rcpl_marginal_entropy_weight", 0) > 0
        )

    def rcpl_entropy_regularization(self, seg_logits, target_dict):
        model_zero = seg_logits.sum() * 0
        stats = {
            "loss_entropy_cond": model_zero.detach(),
            "loss_entropy_marginal": model_zero.detach(),
            "rcpl_entropy_selected_ratio": model_zero.detach(),
            "rcpl_entropy_risk_candidate_ratio": model_zero.detach(),
            "rcpl_entropy_risk_selected_ratio": model_zero.detach(),
        }
        if not self.rcpl_entropy_enabled():
            return model_zero, stats

        cond_weight = float(getattr(self.cfg, "rcpl_cond_entropy_weight", 0.0))
        marginal_weight = float(getattr(self.cfg, "rcpl_marginal_entropy_weight", 0.0))
        min_candidate_confidence = float(
            getattr(self.cfg, "rcpl_entropy_min_candidate_confidence", 0.0)
        )
        risk_class_ids = [
            int(class_id)
            for class_id in getattr(self.cfg, "rcpl_entropy_risk_class_ids", [])
            if 0 <= int(class_id) < seg_logits.shape[1]
        ]
        risk_cond_scale = float(
            getattr(self.cfg, "rcpl_entropy_risk_cond_scale", 1.0)
        )
        risk_min_candidate_confidence = float(
            getattr(
                self.cfg,
                "rcpl_entropy_risk_min_candidate_confidence",
                min_candidate_confidence,
            )
        )
        risk_disable_singleton_entropy = bool(
            getattr(self.cfg, "rcpl_entropy_risk_disable_singleton_entropy", False)
        )
        risk_use_logit_top1 = bool(
            getattr(self.cfg, "rcpl_entropy_risk_use_logit_top1", False)
        )
        eps = 1e-6

        candidate_mask = target_dict["candidate_mask"]
        singleton_mask = target_dict.get(
            "singleton_mask", candidate_mask.sum(dim=1) == 1
        )
        partial_mask = target_dict["partial_point_mask"]
        partial_entropy_mask = partial_mask.clone()
        candidate_weight = target_dict.get("candidate_weight", None)

        point_risk_mask = torch.zeros(
            candidate_mask.shape[0], dtype=torch.bool, device=candidate_mask.device
        )
        if risk_class_ids:
            risk_class_mask = torch.zeros(
                seg_logits.shape[1], dtype=torch.bool, device=seg_logits.device
            )
            risk_class_mask[risk_class_ids] = True
            candidate_risk_mask = (candidate_mask & risk_class_mask[None, :]).any(
                dim=1
            )
            point_risk_mask = candidate_risk_mask
            if risk_use_logit_top1:
                logit_risk_mask = risk_class_mask[seg_logits.detach().argmax(dim=1)]
                point_risk_mask = point_risk_mask | logit_risk_mask

        candidate_confidence = None
        if candidate_weight is not None and (
            min_candidate_confidence > 0 or risk_min_candidate_confidence > 0
        ):
            candidate_confidence = candidate_weight.max(dim=1).values
        if candidate_confidence is not None and min_candidate_confidence > 0:
            partial_entropy_mask = (
                partial_entropy_mask
                & (candidate_confidence >= min_candidate_confidence)
            )
        if candidate_confidence is not None and risk_min_candidate_confidence > 0:
            partial_entropy_mask = (
                partial_entropy_mask
                & (
                    (~point_risk_mask)
                    | (candidate_confidence >= risk_min_candidate_confidence)
                )
            )

        singleton_entropy_mask = singleton_mask
        if risk_disable_singleton_entropy:
            singleton_entropy_mask = singleton_entropy_mask & (~point_risk_mask)

        selected_mask = singleton_entropy_mask | partial_entropy_mask
        if not selected_mask.any():
            return model_zero, stats

        prob = F.softmax(seg_logits, dim=1)
        loss = model_zero

        if cond_weight > 0:
            cond_sum = model_zero
            cond_count = seg_logits.new_tensor(0.0)
            if singleton_entropy_mask.any():
                singleton_prob = prob[singleton_entropy_mask].clamp_min(eps)
                singleton_entropy = -(
                    singleton_prob * singleton_prob.log()
                ).sum(dim=1)
                norm = torch.log(
                    seg_logits.new_tensor(float(max(seg_logits.shape[1], 2)))
                )
                singleton_weight = singleton_entropy.new_ones(singleton_entropy.shape)
                if risk_cond_scale != 1.0:
                    singleton_weight = torch.where(
                        point_risk_mask[singleton_entropy_mask],
                        singleton_weight.new_full(
                            singleton_weight.shape, risk_cond_scale
                        ),
                        singleton_weight,
                    )
                cond_sum = cond_sum + (
                    (singleton_entropy / norm) * singleton_weight
                ).sum()
                cond_count = cond_count + singleton_weight.sum()
            if partial_entropy_mask.any():
                partial_prob = (
                    prob[partial_entropy_mask]
                    * candidate_mask[partial_entropy_mask].float()
                )
                partial_prob = partial_prob / partial_prob.sum(
                    dim=1, keepdim=True
                ).clamp_min(eps)
                partial_entropy = -(
                    partial_prob.clamp_min(eps) * partial_prob.clamp_min(eps).log()
                ).sum(dim=1)
                candidate_count = candidate_mask[partial_entropy_mask].sum(
                    dim=1
                ).float()
                norm = torch.log(candidate_count.clamp_min(2.0))
                partial_weight = partial_entropy.new_ones(partial_entropy.shape)
                if risk_cond_scale != 1.0:
                    partial_weight = torch.where(
                        point_risk_mask[partial_entropy_mask],
                        partial_weight.new_full(partial_weight.shape, risk_cond_scale),
                        partial_weight,
                    )
                cond_sum = cond_sum + (
                    (partial_entropy / norm) * partial_weight
                ).sum()
                cond_count = cond_count + partial_weight.sum()
            if cond_count.item() > 0:
                loss_cond = cond_sum / cond_count.clamp_min(1.0)
                loss = loss + cond_weight * loss_cond
                stats["loss_entropy_cond"] = loss_cond.detach()

        if marginal_weight > 0:
            novel_start = self.cfg.data.num_bases
            novel_end = self.cfg.data.num_base_novels
            candidate_prob = (
                prob[selected_mask, novel_start:novel_end]
                * candidate_mask[selected_mask, novel_start:novel_end].float()
            )
            class_mass = candidate_prob.sum(dim=0)
            if class_mass.sum().item() > 0:
                marginal_prob = class_mass / class_mass.sum().clamp_min(eps)
                marginal_entropy = -(
                    marginal_prob.clamp_min(eps)
                    * marginal_prob.clamp_min(eps).log()
                ).sum()
                norm = torch.log(
                    seg_logits.new_tensor(float(max(novel_end - novel_start, 2)))
                )
                loss_marginal = -(marginal_entropy / norm)
                loss = loss + marginal_weight * loss_marginal
                stats["loss_entropy_marginal"] = loss_marginal.detach()

        stats["rcpl_entropy_selected_ratio"] = selected_mask.float().mean().detach()
        stats["rcpl_entropy_risk_candidate_ratio"] = (
            point_risk_mask.float().mean().detach()
        )
        stats["rcpl_entropy_risk_selected_ratio"] = (
            (selected_mask & point_risk_mask).float().sum()
            / selected_mask.float().sum().clamp_min(1.0)
        ).detach()
        return loss, stats

    def rcpl_bar_enabled(self):
        return (
            getattr(self.cfg, "rcpl_beta_anchor", 0) > 0
            or getattr(self.cfg, "rcpl_beta_rep", 0) > 0
        )

    def base_anchored_regularization(self):
        if not self.rcpl_bar_enabled():
            return next(self.model.parameters()).sum() * 0
        model = self.model.module if comm.get_world_size() > 1 else self.model
        loss = model.seg_head.weight.sum() * 0
        if self.cfg.rcpl_beta_anchor > 0 and self._base_head_anchor is not None:
            base_w = F.normalize(model.seg_head.weight, dim=1)
            anchor = F.normalize(self._base_head_anchor.to(base_w.device), dim=1)
            loss = loss + self.cfg.rcpl_beta_anchor * (1 - (base_w * anchor).sum(dim=1)).mean()
        if self.cfg.rcpl_beta_rep > 0:
            base_w = F.normalize(model.seg_head.weight, dim=1)
            novel_w = F.normalize(model.novel_seg_head.weight, dim=1)
            sim = torch.matmul(novel_w, base_w.t())
            topk = min(self.cfg.rcpl_bar_topk_base, sim.shape[1])
            top_sim = sim.topk(k=topk, dim=1).values
            loss = loss + self.cfg.rcpl_beta_rep * F.relu(
                top_sim - self.cfg.rcpl_bar_margin
            ).mean()
        return loss


@TRAINERS.register_module("GFS_VL_RCPL_LowRisk_VLMDistill_Trainer")
class GFS_VL_RCPL_LowRisk_VLMDistill_Trainer(GFS_VL_RCPL_Trainer):
    """
    V3J/RCPL trainer with VLM feature distillation only on low-risk hard novel
    points retained by the risk-controlled target construction.

    This keeps the RCPL hard/partial supervision unchanged and uses the frozen
    VLM feature only as a light auxiliary signal after high-risk candidate
    points have been ignored or converted into partial labels.
    """

    def lowrisk_vlm_feature_distill_loss(self, point_feat, vlm_feat, target_dict):
        weight = float(getattr(self.cfg, "vlm_distill_weight", 0.0))
        model = self.model.module if comm.get_world_size() > 1 else self.model
        zero = point_feat.sum() * 0.0
        if weight <= 0 or not hasattr(model, "vlm_feat_proj"):
            self.lowrisk_vlm_distill_selected_count = 0.0
            return zero

        hard_target = target_dict["hard_target"]
        num_base = int(self.cfg.data.num_bases)
        num_total = int(self.cfg.data.num_base_novels)
        selected_mask = (hard_target >= num_base) & (hard_target < num_total)

        if bool(getattr(self.cfg, "lowrisk_vlm_distill_singleton_only", False)):
            selected_mask = selected_mask & target_dict["singleton_mask"]

        if not torch.any(selected_mask):
            self.lowrisk_vlm_distill_selected_count = 0.0
            return zero

        idx = torch.nonzero(selected_mask, as_tuple=False).flatten()
        max_points = int(getattr(self.cfg, "vlm_distill_max_points", 8192))
        if max_points > 0 and idx.numel() > max_points:
            sample = torch.linspace(
                0, idx.numel() - 1, steps=max_points, device=idx.device
            ).long()
            idx = idx[sample]

        proj_feat = model.vlm_feat_proj(point_feat[idx].float())
        proj_feat = F.normalize(proj_feat, dim=1)
        teacher_feat = F.normalize(vlm_feat[idx].float().detach(), dim=1)
        loss = 1.0 - (proj_feat * teacher_feat).sum(dim=1)
        self.lowrisk_vlm_distill_selected_count = float(idx.numel())
        return weight * loss.mean()

    def run_step(self):
        input_dict = self.comm_info["input_dict"]
        for key, value in input_dict.items():
            if isinstance(value, torch.Tensor):
                input_dict[key] = value.cuda(non_blocking=True)

        target_dict = self.target_calibrate_rcpl(input_dict)
        input_dict["return_point_feat"] = True

        with torch.cuda.amp.autocast(enabled=self.cfg.enable_amp):
            output_dict = self.model(input_dict)
            seg_logits = output_dict.pop("seg_logits")
            point_feat = output_dict.pop("point_feat")
            criteria = (
                self.model.module.criteria
                if comm.get_world_size() > 1
                else self.model.criteria
            )
            loss_hard = criteria(seg_logits, target_dict["hard_target"])
            loss_partial = self.partial_label_loss(
                seg_logits,
                target_dict["candidate_mask"],
                target_dict["partial_point_mask"],
                target_dict.get("candidate_weight", None),
                target_dict.get("partial_loss_weight", None),
            )
            partial_loss_scale = self.partial_label_loss_scale(target_dict)
            effective_beta_pl = self.effective_beta_pl()
            loss_partial_scaled = loss_partial * partial_loss_scale
            loss_bar = self.base_anchored_regularization()
            loss_entropy, entropy_stats = self.rcpl_entropy_regularization(
                seg_logits, target_dict
            )
            loss_vlm_distill = self.lowrisk_vlm_feature_distill_loss(
                point_feat, target_dict["vlm_feats"], target_dict
            )
            loss = (
                loss_hard
                + effective_beta_pl * loss_partial_scaled
                + loss_bar
                + loss_entropy
                + loss_vlm_distill
            )
            output_dict["loss"] = loss
            output_dict["loss_hard"] = loss_hard.detach()
            output_dict["loss_partial"] = loss_partial.detach()
            output_dict["loss_partial_scaled"] = loss_partial_scaled.detach()
            output_dict["rcpl_partial_loss_scale"] = partial_loss_scale.detach()
            output_dict["rcpl_effective_beta_pl"] = effective_beta_pl.detach()
            output_dict["loss_bar"] = loss_bar.detach()
            output_dict["loss_entropy"] = loss_entropy.detach()
            output_dict["loss_vlm_distill"] = loss_vlm_distill.detach()
            output_dict["lowrisk_vlm_distill_selected_count"] = torch.as_tensor(
                getattr(self, "lowrisk_vlm_distill_selected_count", 0.0),
                device=loss.device,
                dtype=loss.dtype,
            )
            for key, value in entropy_stats.items():
                output_dict[key] = value.detach()
            for key, value in target_dict["stats"].items():
                output_dict[key] = value.detach()

        self.optimizer.zero_grad()
        if self.cfg.enable_amp:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            scaler = self.scaler.get_scale()
            self.scaler.update()
            if scaler <= self.scaler.get_scale():
                self.scheduler.step()
        else:
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

        if self.cfg.empty_cache:
            torch.cuda.empty_cache()
        self.comm_info["model_output_dict"] = output_dict


@TRAINERS.register_module("GFS_VL_RCPL_LowRisk_LPFA_Trainer")
class GFS_VL_RCPL_LowRisk_LPFA_Trainer(GFS_VL_RCPL_Trainer):
    """
    V3J/RCPL trainer with low-risk support-prototype feature alignment.

    Unlike LPFA-lite, this variant does not replace the novel classifier head
    and does not use the original hard pseudo-label path. It keeps the v3J
    candidate-risk gate unchanged, extracts PTv3 support prototypes after the
    base checkpoint is loaded, and adds a weak alignment loss only on labeled
    support novel points plus low-risk novel hard points kept by RCPL.
    """

    def train(self):
        self._base_head_anchor = None
        for self.regis_str in self.cfg.regis_train_list:
            if hasattr(self.cfg.data, self.regis_str):
                val_data_cfg = getattr(self.cfg.data, self.regis_str)
            else:
                raise AttributeError(
                    f"{self.regis_str} not found in self.cfg.data"
                )
            val_data = build_dataset(val_data_cfg)
            regis_val_loader = torch.utils.data.DataLoader(
                val_data,
                batch_size=1,
                shuffle=False,
                num_workers=self.cfg.num_worker_per_gpu,
                pin_memory=True,
                sampler=None,
                collate_fn=collate_fn,
            )

            self.vlm_novel_proto = self.extract_3d_vlm_proto(regis_val_loader)
            self.cfg.data.train.k_shot = self.cfg.k_shot
            self.cfg.data.train.seed = val_data_cfg["seed"]
            self.cfg.data.train.nb_mix_blks = self.cfg.nb_mix_blks
            self.train_loader = self.build_train_loader()

            with EventStorage() as self.storage, ExceptionWriter():
                self.before_train()
                self.extract_lowrisk_lpfa_support_proto(regis_val_loader)
                self.logger.info(
                    ">>>>>>>>>>>>>>>> Start Training >>>>>>>>>>>>>>>>"
                )
                for self.epoch in range(self.start_epoch, self.max_epoch):
                    if comm.get_world_size() > 1:
                        self.train_loader.sampler.set_epoch(self.epoch)
                    self.model.train()
                    self.data_iterator = enumerate(self.train_loader)
                    self.before_epoch()
                    for (
                        self.comm_info["iter"],
                        self.comm_info["input_dict"],
                    ) in self.data_iterator:
                        self.before_step()
                        self.run_step()
                        self.after_step()
                    self.after_epoch()
                self.after_train()

        if comm.is_main_process() and len(self.cfg.regis_train_list) > 1:
            class_names = (
                self.train_loader.dataset.base_class_names
                + self.train_loader.dataset.novel_class_names
            )
            mean_mIoUs = self.hooks[-1].mean_mIoUs / len(
                self.hooks[-1].mean_iou_list
            )
            mIoU_val, base_mIoU, novel_mIoU, hm_mIoU = mean_mIoUs
            self.logger.info(
                f"Final Eval result from {self.cfg.regis_train_list}: mIoU: {mIoU_val:.4f}, "
                f"BASE: {base_mIoU:.4f}, NOVEL: {novel_mIoU:.4f}, hm_mIoU: {hm_mIoU:.4f}"
            )
            stack_iou = np.mean(
                np.stack(self.hooks[-1].mean_iou_list, axis=0), axis=0
            )
            for i, iou in enumerate(stack_iou):
                self.logger.info(
                    f"Class_{i} - {class_names[i]} Final Result: iou {iou:.4f}"
                )

    @torch.no_grad()
    def extract_lowrisk_lpfa_support_proto(self, regis_val_loader):
        model = self.model.module if comm.get_world_size() > 1 else self.model
        num_novel = self.cfg.data.num_base_novels - self.cfg.data.num_bases
        feat_dim = model.novel_seg_head.in_features
        proto_sum = torch.zeros(num_novel, feat_dim, device="cuda")
        counts = torch.zeros(num_novel, device="cuda")

        model_was_training = model.training
        model.eval()
        for input_dict in regis_val_loader:
            for key, value in input_dict.items():
                if isinstance(value, torch.Tensor):
                    input_dict[key] = value.cuda(non_blocking=True)

            point = Point(input_dict)
            point = model.backbone(point)
            feat = point.feat if isinstance(point, Point) else point
            segment = input_dict["segment"]
            for class_id in segment.unique():
                class_id = class_id.item()
                if class_id < self.cfg.data.num_bases:
                    continue
                novel_idx = class_id - self.cfg.data.num_bases
                if novel_idx < 0 or novel_idx >= num_novel:
                    continue
                class_mask = segment == class_id
                class_feat = feat[class_mask]
                if class_feat.numel() == 0:
                    continue
                proto_sum[novel_idx] += class_feat.sum(dim=0)
                counts[novel_idx] += class_feat.shape[0]

        if comm.get_world_size() > 1:
            dist.all_reduce(proto_sum)
            dist.all_reduce(counts)

        support_proto = torch.zeros_like(proto_sum)
        valid = counts > 0
        support_proto[valid] = proto_sum[valid] / counts[valid].unsqueeze(1)
        self.lowrisk_lpfa_support_proto = support_proto.detach()
        self.lowrisk_lpfa_support_valid = valid.detach()

        if model_was_training:
            model.train()

        if comm.is_main_process():
            valid_ratio = valid.float().mean().item()
            count_mean = counts[valid].mean().item() if valid.any() else 0.0
            self.logger.info(
                "LowRisk-LPFA support proto: regis=%s valid_ratio=%.4f count_mean=%.2f"
                % (self.regis_str, valid_ratio, count_mean)
            )

    def lowrisk_lpfa_align_loss(self, point_feat, hard_target, source_target, target_dict):
        weight = float(getattr(self.cfg, "lpfa_align_weight", 0.0))
        zero = point_feat.sum() * 0.0
        if weight <= 0:
            self.lowrisk_lpfa_selected_count = 0.0
            return zero
        if not hasattr(self, "lowrisk_lpfa_support_proto") or not hasattr(
            self, "lowrisk_lpfa_support_valid"
        ):
            self.lowrisk_lpfa_selected_count = 0.0
            return zero

        num_base = int(self.cfg.data.num_bases)
        num_total = int(self.cfg.data.num_base_novels)
        support_mask = (source_target >= num_base) & (source_target < num_total)
        pseudo_mask = (hard_target >= num_base) & (hard_target < num_total)
        if bool(getattr(self.cfg, "lowrisk_lpfa_singleton_only", True)):
            pseudo_mask = pseudo_mask & target_dict["singleton_mask"]

        selected_mask = support_mask | pseudo_mask
        if not torch.any(selected_mask):
            self.lowrisk_lpfa_selected_count = 0.0
            return zero

        align_target = hard_target.clone()
        align_target[support_mask] = source_target[support_mask]
        idx = torch.nonzero(selected_mask, as_tuple=False).flatten()
        max_points = int(getattr(self.cfg, "lpfa_max_points", 8192))
        if max_points > 0 and idx.numel() > max_points:
            sample = torch.linspace(
                0, idx.numel() - 1, steps=max_points, device=idx.device
            ).long()
            idx = idx[sample]

        local_target = (align_target[idx] - num_base).long()
        valid = self.lowrisk_lpfa_support_valid.to(point_feat.device)
        valid_point = valid[local_target]
        if not torch.any(valid_point):
            self.lowrisk_lpfa_selected_count = 0.0
            return zero

        idx = idx[valid_point]
        local_target = local_target[valid_point]
        feat = F.normalize(point_feat[idx], dim=1)
        proto = self.lowrisk_lpfa_support_proto.to(point_feat.device)
        proto = F.normalize(proto[local_target], dim=1)
        align = 1.0 - (feat * proto).sum(dim=1)
        self.lowrisk_lpfa_selected_count = float(idx.numel())
        return weight * align.mean()

    def run_step(self):
        input_dict = self.comm_info["input_dict"]
        for key, value in input_dict.items():
            if isinstance(value, torch.Tensor):
                input_dict[key] = value.cuda(non_blocking=True)

        source_target = input_dict["segment"].clone()
        target_dict = self.target_calibrate_rcpl(input_dict)
        input_dict["return_point_feat"] = True

        with torch.cuda.amp.autocast(enabled=self.cfg.enable_amp):
            output_dict = self.model(input_dict)
            seg_logits = output_dict.pop("seg_logits")
            point_feat = output_dict.pop("point_feat")
            criteria = (
                self.model.module.criteria
                if comm.get_world_size() > 1
                else self.model.criteria
            )
            loss_hard = criteria(seg_logits, target_dict["hard_target"])
            loss_partial = self.partial_label_loss(
                seg_logits,
                target_dict["candidate_mask"],
                target_dict["partial_point_mask"],
                target_dict.get("candidate_weight", None),
                target_dict.get("partial_loss_weight", None),
            )
            partial_loss_scale = self.partial_label_loss_scale(target_dict)
            effective_beta_pl = self.effective_beta_pl()
            loss_partial_scaled = loss_partial * partial_loss_scale
            loss_bar = self.base_anchored_regularization()
            loss_entropy, entropy_stats = self.rcpl_entropy_regularization(
                seg_logits, target_dict
            )
            loss_lpfa_align = self.lowrisk_lpfa_align_loss(
                point_feat, target_dict["hard_target"], source_target, target_dict
            )
            loss = (
                loss_hard
                + effective_beta_pl * loss_partial_scaled
                + loss_bar
                + loss_entropy
                + loss_lpfa_align
            )
            output_dict["loss"] = loss
            output_dict["loss_hard"] = loss_hard.detach()
            output_dict["loss_partial"] = loss_partial.detach()
            output_dict["loss_partial_scaled"] = loss_partial_scaled.detach()
            output_dict["rcpl_partial_loss_scale"] = partial_loss_scale.detach()
            output_dict["rcpl_effective_beta_pl"] = effective_beta_pl.detach()
            output_dict["loss_bar"] = loss_bar.detach()
            output_dict["loss_entropy"] = loss_entropy.detach()
            output_dict["loss_lpfa_align"] = loss_lpfa_align.detach()
            output_dict["lowrisk_lpfa_selected_count"] = torch.as_tensor(
                getattr(self, "lowrisk_lpfa_selected_count", 0.0),
                device=loss.device,
                dtype=loss.dtype,
            )
            for key, value in entropy_stats.items():
                output_dict[key] = value.detach()
            for key, value in target_dict["stats"].items():
                output_dict[key] = value.detach()

        self.optimizer.zero_grad()
        if self.cfg.enable_amp:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            scaler = self.scaler.get_scale()
            self.scaler.update()
            if scaler <= self.scaler.get_scale():
                self.scheduler.step()
        else:
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

        if self.cfg.empty_cache:
            torch.cuda.empty_cache()
        self.comm_info["model_output_dict"] = output_dict
