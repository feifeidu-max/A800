"""
Trainer (training engine)

Overview:
- This file implements the standard training workflow (`TrainerBase` / `Trainer`) and
  a specialized trainer `GFS_VL_Trainer` for generalized few-shot 3D segmentation.
- Mapping to the paper:
  - Hook & Storage: training lifecycle (before/after train/epoch/step) for logging,
    evaluation, and visualization records (engineering infrastructure).
  - DDP & AMP: distributed training and mixed precision for speed/memory efficiency
    (engineering infrastructure).
  - 3D VLM (`build_zero_shot_model`): the vision-language branch used to generate
    pseudo labels and class semantic prototypes.
  - Prototype extraction (`extract_3d_vlm_proto`): compute feature prototypes for
    novel classes on the registration set ("class prototype construction").
  - Pseudo-label selection PS (`pseudo_label_selection`): filter noisy pseudo labels
    by a prototype-similarity threshold.
  - Adaptive infilling AI (inside `target_calibrate`): match background points to
    novel prototypes and fill as novel labels when exceeding a threshold.
"""

import json
import os
import sys
import weakref
import torch
import torch.nn as nn
import torch.utils.data

# The remote training nodes expose a 1024-file descriptor limit.  Use the
# filesystem-backed sharing strategy before DataLoader workers are created so
# multi-process batches do not exhaust per-process descriptors.
torch.multiprocessing.set_sharing_strategy("file_system")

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
    """Trainer base class defining lifecycle and hook mechanism.

    Responsibilities:
      1) Register and trigger lifecycle callbacks (hooks)
      2) Maintain `epoch`/`iter` and the shared context `comm_info`
      3) Declare `run_step`, implemented by subclasses for a single training step

    Relation to the paper: engineering infrastructure that makes it easy to plug in
    logging and evaluation at critical moments.
    """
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
        """Register hooks (e.g., logging, evaluation, checkpointing).

        Use `weakref` to avoid circular references.
        """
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
        """Standard training loop.

        before_train -> [per-epoch: before_epoch -> (per-step: before_step -> run_step -> after_step) -> after_epoch] -> after_train
        """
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
        """Call `before_train` for all hooks."""
        for h in self.hooks:
            h.before_train()

    def before_epoch(self):
        """Call `before_epoch` for all hooks."""
        for h in self.hooks:
            h.before_epoch()

    def before_step(self):
        """Call `before_step` for all hooks."""
        for h in self.hooks:
            h.before_step()

    def run_step(self):
        """One training step implemented by subclasses (forward/loss/backward/opt/schedule)."""
        raise NotImplementedError

    def after_step(self):
        """Call `after_step` for all hooks."""
        for h in self.hooks:
            h.after_step()

    def after_epoch(self):
        """Call `after_epoch` for all hooks and reset histories."""
        for h in self.hooks:
            h.after_epoch()
        self.storage.reset_histories()

    def after_train(self):
        """Synchronize and clean up after training (main process closes TensorBoard)."""
        # Sync GPU before running train hooks
        comm.synchronize()
        for h in self.hooks:
            h.after_train()
        if comm.is_main_process():
            self.writer.close()


@TRAINERS.register_module("DefaultTrainer")
class Trainer(TrainerBase):
    """Default trainer.

    Builds model/data/optimizer/scheduler/AMP/hooks and runs the standard training loop.

    Relation to the paper: the generic supervised training pipeline; in GFS-VL
    experiments, `GFS_VL_Trainer` specializes it.
    """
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
        """Standard supervised training loop (without GFS-VL pseudo-label calibration)."""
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
        """One supervised training step.

        Forward -> read `loss` -> backward & optimizer -> LR scheduler.

        Note: with AMP, if gradient scaling causes `optimizer.step` to be skipped,
        we conditionally call `scheduler.step` based on the scaling-factor update.

        Extension: supports orthogonal-prototype training (Phase 1). If the model
        returns `proto_sim`, an orthogonality loss will be computed automatically.
        """
        input_dict = self.comm_info["input_dict"]
        for key in input_dict.keys():
            if isinstance(input_dict[key], torch.Tensor):
                input_dict[key] = input_dict[key].cuda(non_blocking=True)
        with torch.cuda.amp.autocast(enabled=self.cfg.enable_amp):
            output_dict = self.model(input_dict)
            
            # ========== Orthogonal-prototype training support (Phase 1) ==========
            if "loss" in output_dict:
                # Standard training: model already returns loss.
                loss = output_dict["loss"]
            else:
                # Orthogonal-prototype training: compute seg_loss + orth_loss.
                seg_logits = output_dict.pop("seg_logits")
                proto_sim = output_dict.pop("proto_sim", None)
                
                criteria = (
                    self.model.module.criteria
                    if comm.get_world_size() > 1
                    else self.model.criteria
                )
                seg_loss = criteria(seg_logits, input_dict["segment"])
                
                if proto_sim is not None:
                    # Match the paper's OrthLoss: penalize off-diagonal entries in the upper triangle only.
                    upper_mask = torch.triu(torch.ones_like(proto_sim), diagonal=1)
                    orth_loss = torch.abs(proto_sim[upper_mask == 1]).mean()
                    
                    # Read orthogonality-loss weight from config.
                    w_orth = self.cfg.get('w_orth', 1.0)
                    loss = seg_loss + orth_loss * w_orth
                    
                    # Record to output dict for logging.
                    output_dict["seg_loss"] = seg_loss
                    output_dict["orth_loss"] = orth_loss
                else:
                    loss = seg_loss
                
                output_dict["loss"] = loss
            # ========== End orthogonal-prototype training support ==========
            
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
        """Call hooks after each epoch and optionally free CUDA cache."""
        for h in self.hooks:
            h.after_epoch()
        self.storage.reset_histories()
        if self.cfg.empty_cache_per_epoch:
            torch.cuda.empty_cache()

    def build_model(self):
        """Build model, optionally convert SyncBN, and wrap with DDP."""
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
        """Create TensorBoardX `SummaryWriter` (main process only)."""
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
        """Build training dataset and DataLoader.

        In distributed training, use `DistributedSampler`. `point_collate_fn`
        supports point-cloud mixing (controlled by `mix_prob`).
        """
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
        """Build validation dataset and DataLoader (when `cfg.evaluate` is enabled)."""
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
        """Build optimizer from config (supports param groups / per-group LR, etc.)."""
        return build_optimizer(
            self.cfg.optimizer, self.model, self.cfg.param_dicts
        )

    def build_scheduler(self):
        """Build LR scheduler and set total steps to `len(train_loader) * eval_epoch`."""
        assert hasattr(self, "optimizer")
        assert hasattr(self, "train_loader")
        self.cfg.scheduler.total_steps = (
            len(self.train_loader) * self.cfg.eval_epoch
        )
        return build_scheduler(self.cfg.scheduler, self.optimizer)

    def build_scaler(self):
        """Gradient scaler for mixed precision (AMP)."""
        scaler = torch.cuda.amp.GradScaler() if self.cfg.enable_amp else None
        return scaler

    def compute_gradient_basis_ogd(self, n_samples=1000):
        """
        Collect gradient samples and build an orthogonal basis (OGD-GTL implementation).

        Match the paper: Orthogonal Gradient Descent for Continual Learning
        - Collect gradient samples from Phase 1
        - Build an orthogonal basis via the Gram-Schmidt process

        Returns:
            gradient_basis: dict {param_name: orthogonal_basis_matrix}
            param_dict: dict {param_name: param_value} current parameter values
        """
        self.logger.info("========== Start collecting gradient samples and building orthogonal basis (OGD-GTL) ==========")
        
        # Get model
        if comm.get_world_size() > 1:
            model = self.model.module
        else:
            model = self.model
        
        # Collect parameter names
        collect_params = self.cfg.get('ogd_collect_params', ['base_proto', 'classifier'])
        target_params = []
        param_shapes = {}
        
        for name, param in model.named_parameters():
            should_collect = any(keyword in name for keyword in collect_params)
            if should_collect and param.requires_grad:
                target_params.append(name)
                param_shapes[name] = param.shape
        
        self.logger.info(f"  Collect gradient samples for parameters: {target_params}")
        
        # Collect gradient samples
        gradient_samples = {name: [] for name in target_params}
        original_mode = model.training
        model.eval()
        
        sample_count = 0
        successful_samples = 0
        
        try:
            for i, input_dict in enumerate(self.train_loader):
                if sample_count >= n_samples:
                    break
                
                try:
                    # Move data to GPU
                    for key in input_dict.keys():
                        if isinstance(input_dict[key], torch.Tensor):
                            input_dict[key] = input_dict[key].cuda(non_blocking=True)
                    
                    # Forward
                    model.zero_grad()
                    with torch.cuda.amp.autocast(enabled=False):
                        output_dict = model(input_dict)
                        if "seg_logits" not in output_dict:
                            continue
                        
                        seg_logits = output_dict["seg_logits"]
                        criteria = model.criteria
                        loss = criteria(seg_logits, input_dict["segment"])
                    
                    # Backward to obtain gradients
                    loss.backward()
                    
                    # Collect gradient samples
                    valid_grads = True
                    current_grads = {}
                    for name, param in model.named_parameters():
                        if name in target_params:
                            if param.grad is not None:
                                # Flatten gradient into a vector
                                current_grads[name] = param.grad.data.flatten().clone()
                            else:
                                valid_grads = False
                                break
                    
                    if valid_grads:
                        for name in target_params:
                            gradient_samples[name].append(current_grads[name])
                        successful_samples += 1
                    
                    sample_count += 1
                    
                    if sample_count % 100 == 0:
                        self.logger.info(f"  Collected {sample_count}/{n_samples} samples, successful {successful_samples}")
                        
                except Exception as e:
                    self.logger.warning(f"  Skip batch {i}, error: {str(e)[:100]}...")
                    continue
            
            if successful_samples == 0:
                self.logger.error("❌ Failed to collect gradient samples")
                return {}, {}
            
            # Build orthogonal basis via Gram-Schmidt
            self.logger.info(f"  Start building orthogonal basis, total gradient samples: {successful_samples} ...")
            gradient_basis = {}
            
            for name in target_params:
                samples = gradient_samples[name]
                if len(samples) == 0:
                    continue
                
                # Convert to a matrix: [n_samples, param_dim]
                grad_matrix = torch.stack(samples)  # [n_samples, param_dim]
                
                # Gram-Schmidt orthogonalization
                basis_vectors = []
                for i, grad_vec in enumerate(grad_matrix):
                    # Project onto previous basis vectors
                    projected = grad_vec.clone()
                    for basis in basis_vectors:
                        proj_coeff = torch.dot(projected, basis) / (torch.norm(basis) ** 2 + 1e-8)
                        projected = projected - proj_coeff * basis
                    
                    # Normalize
                    norm = torch.norm(projected)
                    if norm > 1e-8:  # avoid zero vectors
                        projected = projected / norm
                        basis_vectors.append(projected)
                    
                    # Limit the number of basis vectors
                    if len(basis_vectors) >= min(200, len(samples)):
                        break
                
                if len(basis_vectors) > 0:
                    # Convert to matrix: [param_dim, n_basis]
                    gradient_basis[name] = torch.stack(basis_vectors, dim=1)
                    self.logger.info(f"    {name}: {len(basis_vectors)} basis vectors")
            
            # Save current parameter values
            param_dict = {}
            for name in target_params:
                param_dict[name] = model.state_dict()[name].clone()
            
            self.logger.info("✅ Orthogonal basis built")
            self.logger.info("========== Finished building gradient basis ==========")
            
            return gradient_basis, param_dict
            
        except Exception as e:
            self.logger.error(f"❌ Fatal error while building gradient basis: {e}")
            return {}, {}
        
        finally:
            model.train(original_mode)
            torch.cuda.empty_cache()



@TRAINERS.register_module("GFS_VL_Trainer")
class GFS_VL_Trainer(Trainer):
    """
    Trainer for generalized few-shot 3D point cloud segmentation.

    GFS-VL trainer (generalized few-shot 3D segmentation).
    - Mapping to the paper:
      1) Build and freeze the 3D VLM (vision-language model) for pseudo labels and class prototypes;
      2) Extract novel-class prototypes on each registration set;
      3) During segmentation training, calibrate targets based on VLM predictions (PS + AI);
      4) Introduce marginal/conditional entropy losses (CVPR2023) to improve novel-class performance.
    """

    def __init__(self, cfg):
        """Initialize and build the 3D VLM (zero-shot / text-guided) for pseudo labels and prototype extraction."""
        super().__init__(cfg)
        self.max_optimizer_steps = int(cfg.get("max_optimizer_steps", 0) or 0)
        if self.max_optimizer_steps < 0:
            raise ValueError("max_optimizer_steps must be non-negative")
        if self.max_optimizer_steps and len(cfg.regis_train_list) != 1:
            raise ValueError(
                "max_optimizer_steps requires exactly one registration split per run"
            )
        self.optimizer_steps = 0
        self.budget_exhausted = False
        self.budget_exhausted_epoch = None
        self.budget_exhausted_iteration = None
        self.build_zero_shot_model()

    def write_budget_exhausted_manifest(self):
        """Record the fixed-step terminal checkpoint after the normal saver runs."""
        if not self.budget_exhausted or not comm.is_main_process():
            return
        model_dir = Path(self.cfg.save_path) / "model"
        canonical_checkpoint = model_dir / f"{self.regis_str}_model_last.pth"
        budget_checkpoint = model_dir / f"{self.regis_str}_budget_exhausted.pth"
        if not canonical_checkpoint.is_file():
            raise FileNotFoundError(f"Missing budget checkpoint: {canonical_checkpoint}")
        if budget_checkpoint.exists() or budget_checkpoint.is_symlink():
            budget_checkpoint.unlink()
        budget_checkpoint.symlink_to(canonical_checkpoint.name)
        manifest = {
            "status": "budget_exhausted",
            "max_optimizer_steps": self.max_optimizer_steps,
            "actual_optimizer_steps": self.optimizer_steps,
            "epoch_completed": self.budget_exhausted_epoch,
            "optimizer_steps_in_terminal_epoch": self.budget_exhausted_iteration,
            "canonical_checkpoint": str(canonical_checkpoint),
            "budget_checkpoint": str(budget_checkpoint),
        }
        manifest_path = model_dir / f"{self.regis_str}_budget_exhausted.json"
        temp_path = manifest_path.with_suffix(".json.tmp")
        with temp_path.open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temp_path, manifest_path)
        self.logger.info("Budget exhausted at optimizer step %d/%d", self.optimizer_steps, self.max_optimizer_steps)
    
    def compute_marginal_entropy_loss(self, seg_logits, mode='entropy'):
        """
        Compute marginal entropy loss.

        Match the paper: A Strong Baseline for GFSS (CVPR2023)
        Purpose: encourage a balanced batch-level class prediction distribution, avoiding collapse to a few classes.
        
        Args:
            seg_logits: [N, K_base+K_novel] segmentation logits
            mode: 'entropy' | 'kl' 
                - 'entropy': maximize marginal entropy (simple variant)
                - 'kl': minimize KL divergence to the uniform distribution (match the authors' implementation)
        
        Returns:
            me_loss: scalar marginal-entropy loss
        """
        # Only compute marginal entropy on novel classes
        num_base = self.cfg.data.num_bases
        novel_logits = seg_logits[:, num_base:]  # [N, K_novel]
        K_novel = novel_logits.size(1)
        
        # Probability distribution
        novel_probs = torch.softmax(novel_logits, dim=1)  # [N, K_novel]
        
        # Batch-averaged class distribution (marginal distribution)
        marginal_dist = novel_probs.mean(dim=0)  # [K_novel]
        
        if mode == 'entropy':
            # Option 1: maximize marginal entropy (simple)
            me_loss = -torch.sum(marginal_dist * torch.log(marginal_dist + 1e-10))
        elif mode == 'kl':
            # Option 2: minimize KL divergence to uniform (match CVPR2023 authors' implementation)
            # KL(marginal || uniform) = Σ p * log(p / (1/K))
            uniform_prior = 1.0 / K_novel
            me_loss = torch.sum(marginal_dist * torch.log((marginal_dist + 1e-10) / uniform_prior))
        else:
            raise ValueError(f"Unknown mode: {mode}, must be 'entropy' or 'kl'")
        
        return me_loss
    
    def compute_conditional_entropy_loss(self, seg_logits, mask=None):
        """
        Compute conditional entropy loss.

        Match the paper: A Strong Baseline for GFSS (CVPR2023)
        Purpose: in pseudo-labeled / unlabeled regions, encourage confident predictions (minimize entropy).
        
        Args:
            seg_logits: [N, K_base+K_novel] segmentation logits
            mask: [N] optional boolean mask; compute conditional entropy where True
        
        Returns:
            ce_loss: scalar conditional-entropy loss (to minimize)
        """
        # Probability distribution
        probs = torch.softmax(seg_logits, dim=1)  # [N, K_base+K_novel]
        
        # Per-point conditional entropy: H(Y|X) = -Σ p(y|x) log p(y|x)
        log_probs = torch.log(probs + 1e-8)
        point_entropy = -torch.sum(probs * log_probs, dim=1)  # [N]
        
        # If mask is provided, compute entropy on the selected region only
        if mask is not None:
            point_entropy = point_entropy[mask]
        
        # Mean entropy (to minimize)
        ce_loss = point_entropy.mean()
        
        return ce_loss

    def build_zero_shot_model(self):
        """
        Build the 3D VLM model used for pseudo-label generation.

        Build the 3D VLM and set the classification head based on the text encoder.
        Key customization points:
        - Prompt design and text encoding (`build_text_network` / `load_text_embedding_*`)
        - VLM weight loading and freezing strategy
        - Feature-dimension alignment and downstream usage
        """
        # Specify the VLM config file (can be replaced with other datasets/models)
        cfg_file = "./pointcept/models/PLA/tools/cfgs/scannet200_models/zs/spconv_clip_caption_openscene.yaml"
        self.VLM_3D_cfg = cfg_from_yaml_file(cfg_file, cfg)

        # Combine base and novel class names for the 3D VLM classification head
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
                # Extract text embeddings directly from the encoder
                text_embed = load_text_embedding_from_encoder(
                    cfg.TEXT_ENCODER, text_encoder, logger
                )
            else:
                # Load pre-computed text embeddings from disk
                text_embed = load_text_embedding_from_path(
                    cfg.MODEL.TASK_HEAD.TEXT_EMBED, logger
                )
            # Write text-embedding dimension and class count back to config for the task head
            cfg.MODEL.TASK_HEAD.TEXT_EMBED.CHANNEL = text_embed.shape[1]
            cfg.MODEL.TASK_HEAD.TEXT_EMBED.NUM_CLASS = text_embed.shape[0]
            if cfg.MODEL.get("ADAPTER", False):
                cfg.MODEL.ADAPTER.TEXT_DIM = text_embed.shape[1]
        else:
            text_embed = None

        # Build the 3D VLM model and load weights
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
        # Freeze parameters of the 3D VLM model (inference-only)
        for param in self.VLM_3D.parameters():
            param.requires_grad = False

    def extract_3d_vlm_proto(self, regis_val_loader):
        """
        Compute novel classes prototypes using the 3D VLM.

        Compute novel-class prototypes (feature means) on the registration set for PS/AI.
        """
        num_novel = self.cfg.data.num_base_novels - self.cfg.data.num_bases
        # Accumulate novel-class features and counts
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
                    # Iterate classes in the sample and accumulate features and counts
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
            # Normalize to get the average feature per class (prototype)
            average_features = average_features / class_counts.unsqueeze(1)

        # Broadcast the computed prototypes to all processes in distributed training
        if comm.get_world_size() > 1:
            dist.broadcast(average_features, src=0)
        return average_features

    def build_model(self):
        """
        Construct the model, convert it for DDP if needed,
        and load pre-trained weights.

        Build the main segmentation model and optionally load pre-trained weights.
        Handles key-prefix differences between single-GPU and multi-GPU checkpoints.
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
            
            # ========== Checkpoint compatibility (new/legacy Phase 1) ==========
            if comm.get_world_size() > 1:
                has_base_proto = 'module.base_proto' in weight
                has_seg_head = 'module.seg_head.weight' in weight
                has_phase1_classifier = 'module.classifier.0.weight' in weight
            else:
                has_base_proto = 'base_proto' in weight
                has_seg_head = 'seg_head.weight' in weight
                has_phase1_classifier = 'classifier.0.weight' in weight
            
            if has_base_proto and has_phase1_classifier:
                # New Phase 1 format (OrthoProtoSegmentorBase)
                self.logger.info("✅ Detected new Phase 1 checkpoint format (orthogonal prototypes)")
                # Keep classifier weights for Phase 2 initialization (inherit instead of re-init)
                self.logger.info("  ✅ base_proto comes from new Phase 1 (already orthogonally trained)")
                self.logger.info("  ✅ classifier weights will be inherited (not re-initialized)")
                
            elif not has_base_proto and has_seg_head:
                # Legacy Phase 1 format (DefaultSegmentorV2, linear head)
                self.logger.info("⚠️  Detected legacy Phase 1 checkpoint format (linear head). Converting seg_head.weight -> base_proto")
                
                if comm.get_world_size() > 1:
                    seg_head_weight = weight['module.seg_head.weight']  # [K_base, C]
                    weight['module.base_proto'] = seg_head_weight.clone()
                    keys_to_remove = [k for k in weight.keys() if 'seg_head' in k and 'novel' not in k]
                    for k in keys_to_remove:
                        weight.pop(k)
                    self.logger.info(f"  ✅ Conversion done: shape {seg_head_weight.shape} -> module.base_proto")
                else:
                    seg_head_weight = weight['seg_head.weight']
                    weight['base_proto'] = seg_head_weight.clone()
                    keys_to_remove = [k for k in weight.keys() if 'seg_head' in k and 'novel' not in k]
                    for k in keys_to_remove:
                        weight.pop(k)
                    self.logger.info(f"  ✅ Conversion done: shape {seg_head_weight.shape} -> base_proto")
                
                self.logger.info("  ⚠️  base_proto comes from legacy Phase 1 seg_head (not orthogonally trained)")
            
            # Remove unnecessary keys (e.g., novel_seg_head)
            if comm.get_world_size() > 1:
                keys_to_remove = [k for k in weight.keys() if 'novel_seg_head' in k]
            else:
                keys_to_remove = [k for k in weight.keys() if 'novel_seg_head' in k]
            for k in keys_to_remove:
                weight.pop(k)
            # ========== End checkpoint compatibility handling ==========
            
            strict = False  # allow missing novel_proto/classifier/classifier_n (random init)
            missing_keys, unexpected_keys = model.load_state_dict(
                weight, strict=strict
            )
            self.logger.info(
                f"=> Loaded weight '{self.cfg.weight}' (epoch {checkpoint['epoch']})"
            )
            self.logger.info(
                f"=> missing_keys {missing_keys}, unexpected_keys {unexpected_keys}"
            )
            
            # ========== Validate base_proto loading and freeze status ==========
            if comm.get_world_size() > 1:
                if hasattr(model.module, 'base_proto'):
                    base_proto = model.module.base_proto
                    freeze_base = model.module.freeze_base
                    self.logger.info(f"✅ base_proto loaded, shape: {base_proto.shape}")
                    if freeze_base:
                        assert not base_proto.requires_grad, "❌ When freeze_base=True, base_proto should be frozen!"
                        self.logger.info("✅ base_proto is frozen (freeze_base=True)")
                    else:
                        assert base_proto.requires_grad, "❌ When freeze_base=False, base_proto should be trainable!"
                        self.logger.info("✅ base_proto is trainable (freeze_base=False, OGD enabled)")
            else:
                if hasattr(model, 'base_proto'):
                    base_proto = model.base_proto
                    freeze_base = model.freeze_base
                    self.logger.info(f"✅ base_proto loaded, shape: {base_proto.shape}")
                    if freeze_base:
                        assert not base_proto.requires_grad, "❌ When freeze_base=True, base_proto should be frozen!"
                        self.logger.info("✅ base_proto is frozen (freeze_base=True)")
                    else:
                        assert base_proto.requires_grad, "❌ When freeze_base=False, base_proto should be trainable!"
                        self.logger.info("✅ base_proto is trainable (freeze_base=False, OGD enabled)")
            # ========== End validation ==========
        
        # ========== Load OGD-GTL gradient basis ==========
        self.gradient_basis = None
        self.phase1_params = None
        
        if self.cfg.get('enable_ogd', False):
            # Prefer the directory of `weight`; fallback to `backbone_weight` if needed
            if self.cfg.weight and os.path.isfile(self.cfg.weight):
                weight_dir = os.path.dirname(self.cfg.weight)
            elif hasattr(self.cfg, 'backbone_weight') and self.cfg.backbone_weight:
                weight_dir = os.path.dirname(self.cfg.backbone_weight)
            else:
                self.logger.warning("⚠️  Cannot find `weight` or `backbone_weight`; unable to load OGD gradient basis")
                weight_dir = None
            
            if weight_dir:
                # Load gradient basis (OGD-GTL)
                gradient_path = os.path.join(weight_dir, "gradient_basis.pth")
                
                if os.path.isfile(gradient_path):
                    self.logger.info(f"🔍 Loading gradient basis (OGD-GTL): {gradient_path}")
                    gradient_checkpoint = torch.load(gradient_path)
                    self.gradient_basis = gradient_checkpoint['gradient_basis']
                    self.phase1_params = gradient_checkpoint['param_dict']
                    
                    # Move basis to GPU
                    for name in self.gradient_basis:
                        self.gradient_basis[name] = self.gradient_basis[name].cuda()
                        self.phase1_params[name] = self.phase1_params[name].cuda()
                    
                    self.logger.info(f"✅ Gradient basis loaded, containing {len(self.gradient_basis)} parameters")
                    for name, basis in self.gradient_basis.items():
                        self.logger.info(f"  {name}: {basis.shape[1]} basis vectors")
                else:
                    self.logger.warning(f"⚠️  Gradient basis file not found: {gradient_path}")
                    self.logger.warning("  OGD-GTL will not take effect. Make sure gradient collection was enabled in Phase 1 training.")
        # ========== End loading OGD gradient basis ==========

        return model

    def train(self):
        """
        Main training loop for generalized few-shot learning. Iterates over multiple
        registration datasets and trains the segmentation model accordingly.

        GFS-VL main loop: for each registration set,
        1) extract novel prototypes; 2) inject few-shot configs; 3) run training.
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

            # Extract 3D VLM prototypes for novel classes on the current registration set
            self.vlm_novel_proto = self.extract_3d_vlm_proto(regis_val_loader)

            # Update training dataset configuration (inject k-shot/seed, etc.)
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
                        if self.budget_exhausted:
                            break
                    self.after_epoch()
                    if self.budget_exhausted:
                        self.write_budget_exhausted_manifest()
                        break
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
            mean_precisions = self.hooks[-1].mean_precisions / len(
                self.hooks[-1].mean_iou_list
            )
            mean_recalls = self.hooks[-1].mean_recalls / len(
                self.hooks[-1].mean_iou_list
            )
            mean_accs = self.hooks[-1].mean_accs / len(
                self.hooks[-1].mean_iou_list
            )
            
            mIoU_val, base_mIoU, novel_mIoU, hm_mIoU = mean_mIoUs
            mPrecision_val, base_Precision, novel_Precision, hm_Precision = mean_precisions
            mRecall_val, base_Recall, novel_Recall, hm_Recall = mean_recalls
            mAcc_val, allAcc_val, allPrecision_val = mean_accs
            
            self.logger.info(
                f"Final Eval result from {self.cfg.regis_train_list}: "
                f"mIoU: {mIoU_val:.4f}, BASE_IoU: {base_mIoU:.4f}, NOVEL_IoU: {novel_mIoU:.4f}, HM_IoU: {hm_mIoU:.4f}"
            )
            self.logger.info(
                f"Final Eval result from {self.cfg.regis_train_list}: "
                f"mPrecision: {mPrecision_val:.4f}, BASE_Precision: {base_Precision:.4f}, NOVEL_Precision: {novel_Precision:.4f}, HM_Precision: {hm_Precision:.4f}"
            )
            self.logger.info(
                f"Final Eval result from {self.cfg.regis_train_list}: "
                f"mRecall: {mRecall_val:.4f}, BASE_Recall: {base_Recall:.4f}, NOVEL_Recall: {novel_Recall:.4f}, HM_Recall: {hm_Recall:.4f}"
            )
            self.logger.info(
                f"Final Eval result from {self.cfg.regis_train_list}: "
                f"mAcc: {mAcc_val:.4f}, allAcc: {allAcc_val:.4f}, allPrecision: {allPrecision_val:.4f}"
            )
            
            # Log class-wise IoU, Precision and Recall results
            stack_iou = np.mean(
                np.stack(self.hooks[-1].mean_iou_list, axis=0), axis=0
            )
            stack_recall = np.mean(
                np.stack(self.hooks[-1].mean_acc_list, axis=0), axis=0
            )
            stack_prec = np.mean(
                np.stack(self.hooks[-1].mean_prec_list, axis=0), axis=0
            )
            for i, (iou, prec, recall) in enumerate(zip(stack_iou, stack_prec, stack_recall)):
                self.logger.info(
                    f"Class_{i} - {class_names[i]} Final Result: iou {iou:.4f}, precision {prec:.4f}, recall {recall:.4f}"
                )

    def project_gradients_ogd(self):
        """
        OGD-GTL gradient projection (OGD implementation).

        Match the paper formula: g̃ = g - Σ(i=1..nA) proj_vi(g)
        Project current gradients onto the space orthogonal to the Phase-1 gradient subspace.
        """
        if not hasattr(self, 'gradient_basis') or self.gradient_basis is None:
            return False  # no basis; skip projection
        
        # Get current model
        if comm.get_world_size() > 1:
            model = self.model.module
        else:
            model = self.model
        
        projected_count = 0
        
        # Project gradients for each parameter
        for name, param in model.named_parameters():
            if name in self.gradient_basis and param.grad is not None:
                # Original gradient vector
                original_grad = param.grad.data.flatten()  # [param_dim]
                
                # Orthogonal basis matrix
                basis_matrix = self.gradient_basis[name]  # [param_dim, n_basis]
                
                # Projection coefficients: proj_coeff = basis^T * grad
                proj_coeffs = torch.matmul(basis_matrix.T, original_grad)  # [n_basis]
                
                # Projected component: proj = basis * proj_coeff
                projection = torch.matmul(basis_matrix, proj_coeffs)  # [param_dim]
                
                # Orthogonal component: g̃ = g - proj
                orthogonal_grad = original_grad - projection
                
                # Update parameter gradient
                param.grad.data = orthogonal_grad.reshape(param.shape)
                projected_count += 1
        
        return projected_count > 0


    def run_step(self):
        """
        Execute a single training step:
          - Calibrate target labels using the 3D VLM.
          - Forward pass through the segmentation model.
          - Compute loss and update model parameters.

        GFS-VL single step: target calibration (PS+AI) -> forward -> loss -> backward/optimize.
        Extension: integrates marginal/conditional entropy losses (CVPR2023).
        """
        input_dict = self.comm_info["input_dict"]
        # Move tensor inputs to GPU
        for key, value in input_dict.items():
            if isinstance(value, torch.Tensor):
                input_dict[key] = value.cuda(non_blocking=True)

        # Calibrate target labels based on 3D VLM predictions
        new_target, pseudo_label_mask, vlm_confidence = self.target_calibrate(input_dict)

        with torch.cuda.amp.autocast(enabled=self.cfg.enable_amp):
            # Forward; fetch logits and compute losses
            output_dict = self.model(input_dict)
            seg_logits = output_dict.pop("seg_logits")
            proto_sim = output_dict.pop("proto_sim", None)  # prototype similarity matrix
            
            criteria = (
                self.model.module.criteria
                if comm.get_world_size() > 1
                else self.model.criteria
            )
            
            # ========== Main segmentation losses (cross-entropy + conditional entropy) ==========
            # Identify three point types: labeled (gt+pseudo), pseudo-labeled, and background
            real_label_mask = new_target != -1  # labeled points (gt + pseudo labels)
            background_mask = new_target == -1  # points still considered background
            
            # For labeled points: cross-entropy
            if real_label_mask.sum() > 0:
                seg_loss = criteria(seg_logits, new_target)
            else:
                seg_loss = torch.tensor(0.0, device=seg_logits.device)
            
            # For pseudo-labeled points: optional conditional-entropy loss (encourage confidence)
            ce_loss = torch.tensor(0.0, device=seg_logits.device)
            if self.cfg.get('w_ce', 0.0) > 0 and pseudo_label_mask.sum() > 0:
                # Compute conditional entropy on low-confidence pseudo labels only
                ce_thresh = self.cfg.get('ce_confidence_thresh', 0.7)
                if ce_thresh >= 1.0:
                    # ce_thresh >= 1.0: apply to all pseudo labels
                    low_conf_pseudo_mask = pseudo_label_mask
                else:
                    # ce_thresh < 1.0: apply to low-confidence pseudo labels only
                    low_conf_pseudo_mask = pseudo_label_mask & (vlm_confidence < ce_thresh)
                
                if low_conf_pseudo_mask.sum() > 0:
                    ce_loss = self.compute_conditional_entropy_loss(seg_logits, low_conf_pseudo_mask)
            
            # For background points: optionally apply conditional entropy
            if self.cfg.get('w_ce_bg', 0.0) > 0 and background_mask.sum() > 0:
                ce_loss_bg = self.compute_conditional_entropy_loss(seg_logits, background_mask)
                ce_loss = ce_loss + ce_loss_bg * self.cfg.get('w_ce_bg', 0.0)
            # ========== End main segmentation losses ==========
            
            # ========== Orthogonality loss (match the paper's OrthLoss) ==========
            orth_loss = torch.tensor(0.0, device=seg_logits.device)
            if proto_sim is not None:
                # Match get_orth_loss in the paper: penalize off-diagonal entries in the upper triangle only
                upper_mask = torch.triu(torch.ones_like(proto_sim), diagonal=1)
                orth_loss = torch.abs(proto_sim[upper_mask == 1]).mean()
            # ========== End orthogonality loss ==========
            
            # ========== Marginal entropy loss (CVPR2023) ==========
            me_loss = torch.tensor(0.0, device=seg_logits.device)
            if self.cfg.get('w_me', 0.0) > 0:
                me_mode = self.cfg.get('me_mode', 'kl')  # default: KL mode (match authors)
                me_loss = self.compute_marginal_entropy_loss(seg_logits, mode=me_mode)
            # ========== End marginal entropy loss ==========
            
            # ========== Total loss ==========
            w_orth = self.cfg.get('w_orth', 1.0)
            w_ce = self.cfg.get('w_ce', 0.0)
            w_me = self.cfg.get('w_me', 0.0)
            
            total_loss = seg_loss + orth_loss * w_orth + ce_loss * w_ce + me_loss * w_me
            
            # Record for logging
            output_dict["seg_loss"] = seg_loss
            output_dict["orth_loss"] = orth_loss
            output_dict["ce_loss"] = ce_loss
            output_dict["me_loss"] = me_loss
            output_dict["loss"] = total_loss
            loss = total_loss

        self.optimizer.zero_grad()
        optimizer_stepped = False
        if self.cfg.enable_amp:
            # AMP backward & optimize
            self.scaler.scale(loss).backward()
            
            # ========== OGD-GTL gradient projection (before optimizer.step) ==========
            if (self.cfg.get('enable_ogd', False) and 
                hasattr(self, 'gradient_basis') and self.gradient_basis is not None):
                # Unscale gradients for projection
                self.scaler.unscale_(self.optimizer)
                # Execute OGD-GTL projection
                projected = self.project_gradients_ogd()
                if projected:
                    self.logger.debug("✅ OGD-GTL gradient projection applied")
            # ========== End OGD-GTL projection ==========
            
            self.scaler.step(self.optimizer)
            # Adjust the scheduler if loss scaling factor remains unchanged
            scaler = self.scaler.get_scale()
            self.scaler.update()
            if scaler <= self.scaler.get_scale():
                self.scheduler.step()
                optimizer_stepped = True
        else:
            loss.backward()
            
            # ========== OGD-GTL gradient projection (before optimizer.step) ==========
            if (self.cfg.get('enable_ogd', False) and 
                hasattr(self, 'gradient_basis') and self.gradient_basis is not None):
                # Execute OGD-GTL projection
                projected = self.project_gradients_ogd()
                if projected:
                    self.logger.debug("✅ OGD-GTL gradient projection applied")
            # ========== End OGD-GTL projection ==========
            
            self.optimizer.step()
            self.scheduler.step()
            optimizer_stepped = True

        if self.max_optimizer_steps and optimizer_stepped:
            self.optimizer_steps += 1
            if self.optimizer_steps >= self.max_optimizer_steps:
                self.budget_exhausted = True
                self.budget_exhausted_epoch = self.epoch + 1
                self.budget_exhausted_iteration = self.comm_info["iter"] + 1

        if self.cfg.empty_cache:
            torch.cuda.empty_cache()
        self.comm_info["model_output_dict"] = output_dict

    def pseudo_label_selection(
        self, all_pred_cloud, all_feat_cloud, offset, ps_thresh=0.6
    ):
        """
        Filter raw 3D VLM predictions based on prototype similarity.

        Pseudo-label selection (PS). If cosine similarity to the novel prototype is below
        a threshold, set the label to background (-1).

        Args:
            all_pred_cloud (Tensor): Raw 3D VLM predictions for all points.
            all_feat_cloud (Tensor): Feature vectors for all points.
            offset (list): Batch offsets indicating point indices.
            ps_thresh (float): Cosine similarity threshold for filtering.

        Returns:
            Tensor: Filtered 3D VLM predictions.
        """
        filtered_preds = []
        # Process per batch slice (offset is cumulative point count, e.g., [N1, N1+N2, ...])
        # Process each batch using provided offsets
        for start_idx, end_idx in zip([0] + offset[:-1], offset):
            class_prototypes = {}
            # Slice predictions/features for this batch and clone to avoid in-place modification
            pred_cloud = all_pred_cloud[start_idx:end_idx].clone()
            feat_cloud = all_feat_cloud[start_idx:end_idx].clone()

            # Compute per-class mean features within this batch (temporary prototypes)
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
                    # Global prototype from registration stage for the corresponding novel class
                    novel_proto = self.vlm_novel_proto[
                        class_id - self.cfg.data.num_bases
                    ]
                    # Cosine similarity between current temporary prototype and global novel prototype
                    similarity = torch.cosine_similarity(
                        proto, novel_proto, dim=0
                    )
                    if similarity < ps_thresh:
                        # Below threshold: filter as background to reduce noisy pseudo labels
                        self.logger.info(
                            f"=> Filtering class {class_id}, similarity {similarity}"
                        )
                        pred_cloud[pred_cloud == class_id] = -1

            filtered_preds.append(pred_cloud)

        # Concatenate filtered results for all batches
        return torch.cat(filtered_preds, dim=0)

    @torch.no_grad()
    def target_calibrate(self, input_dict):
        """
        Calibrate the segmentation target labels using 3D VLM and few-shot data.

        Target calibration (PS + AI): refine `segment` labels using VLM predictions and few-shot data.
        
        Returns:
            label_one_hot: [N] calibrated labels
            pseudo_label_mask: [N] bool mask indicating which points are VLM pseudo labels (for conditional entropy)
            vlm_confidence: [N] VLM prediction confidence (for mixed losses)
        """
        # Convert current batch to the data dict required by the VLM (voxelization/features/etc.)
        data_dict = self.construct_3D_vlm_input(input_dict)
        
        # ========== Safety check: skip VLM when spatial_shape is too small ==========
        # Fix: spconv requires sufficiently large spatial_shape for multi-stage downsampling
        min_spatial_dim = 32  # for a 5-6 layer UNet with stride=2, need at least 32
        spatial_shape = data_dict.get("spatial_shape", torch.tensor([0, 0, 0]))
        if (spatial_shape < min_spatial_dim).any():
            # Skip VLM and return original labels (no modification)
            self.logger.warning(
                f"⚠️ Spatial shape {spatial_shape.tolist()} too small (min={min_spatial_dim}), "
                f"skipping VLM for this batch to avoid spconv error."
            )
            label = input_dict["segment"].clone()
            pseudo_label_mask = torch.zeros_like(label, dtype=torch.bool)
            vlm_confidence = torch.ones_like(label, dtype=torch.float)
            return label, pseudo_label_mask, vlm_confidence
        # ========== End safety check ==========
        
        # Run the 3D VLM to obtain segmentation predictions and intermediate features
        ret_dict = self.VLM_3D(data_dict)

        # Original training labels and background mask (-1 indicates background/unknown)
        label = input_dict["segment"].clone()
        bg_label_mask = label == -1  # Default background label

        # Initial pseudo-label predictions from VLM
        prediction = ret_dict["seg_preds"].clone()
        
        # ========== Extract VLM confidence (for conditional entropy) ==========
        # Compute confidence from VLM logits (max probability)
        if "seg_logits" in ret_dict:
            vlm_probs = torch.softmax(ret_dict["seg_logits"], dim=1)
            vlm_confidence, _ = vlm_probs.max(dim=1)  # [N]
        else:
            # If logits are unavailable, use a dummy confidence
            vlm_confidence = torch.ones_like(label, dtype=torch.float)
        
        # Apply PS first (prototype-similarity filtering for novel classes)
        prediction = self.pseudo_label_selection(
            prediction,
            ret_dict["all_feats"],
            input_dict["offset"].tolist(),
            ps_thresh=self.cfg.ps_thresh,
        )

        # Adaptive Infilling (AI) to further refine pseudo labels
        offset = input_dict["offset"].tolist()
        new_predictions = []
        # Process each batch of points
        # Run AI per batch (bounded by offset)
        for start_idx, end_idx in zip([0] + offset[:-1], offset):
            current_prototypes = {}
            # Slice predictions/features/labels for this batch
            pred_cloud = prediction[start_idx:end_idx].clone()
            feat_cloud = ret_dict["all_feats"][start_idx:end_idx].clone()
            cur_label = label[start_idx:end_idx].clone()
            cur_bg_mask = bg_label_mask[start_idx:end_idx]
            # Only consider infilling for positions still labeled as background
            bg_pred_cloud = pred_cloud[cur_bg_mask]
            bg_feat_cloud = feat_cloud[cur_bg_mask]

            # If `mask` exists (e.g., visible region), restrict AI to that region
            if "mask" in input_dict:
                noda_mask = input_dict["mask"][start_idx:end_idx].clone()

            # Compute prototypes for novel classes present in the background region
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
            # Prepare prototypes for all novel classes (prefer current sample; otherwise use registration prototypes)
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

            # Identify unlabeled points (-1) for refinement (optionally constrained by mask)
            if "mask" in input_dict:
                mask_neg_one = (
                    (pred_cloud == -1) & (cur_label == -1) & (noda_mask == 1)
                )
            else:
                mask_neg_one = (pred_cloud == -1) & (cur_label == -1)
            feat_neg_one = feat_cloud[mask_neg_one]

            # Cosine similarity to novel prototypes; assign if above `ai_thresh`
            similarities = torch.cosine_similarity(
                feat_neg_one[:, None, :],
                updated_prototypes[None, :, :],
                dim=-1,
            )
            max_similarity, max_class_idx = similarities.max(dim=1)
            refined_labels = pred_cloud.clone()
            refined_labels[mask_neg_one] = torch.where(
                max_similarity >= self.cfg.ai_thresh,
                torch.tensor(updated_class_ids, device=pred_cloud.device)[
                    max_class_idx
                ],
                -1,  # Retain -1 if below threshold
            )
            new_predictions.append(refined_labels)

        # Merge predictions from all batches and update background regions only
        prediction = torch.cat(new_predictions, dim=0)
        label_one_hot = label.clone()
        label_one_hot[bg_label_mask] = prediction[bg_label_mask]
        
        # ========== Build pseudo-label mask (for conditional entropy) ==========
        # Mark points that are VLM-filled pseudo labels (originally background -1 but filled)
        pseudo_label_mask = bg_label_mask & (prediction != -1)

        return label_one_hot, pseudo_label_mask, vlm_confidence

    def construct_3D_vlm_input(self, input_dict):
        """
        Construct the input dictionary required for 3D VLM.

        Construct VLM inputs (coords/colors/voxelization/batch indices, etc.).
        Key knobs: feature composition (RGB/XYZ), voxel scale/spatial shape, and offset/batch organization.
        """
        # Raw point coordinates and colors (colors are typically normalized to [-1, 1])
        xyz = input_dict["coord"]
        rgb = input_dict["color"]  # Colors normalized to [-1, 1]

        # Adjust RGB if not normalized
        # If the VLM expects integer pixel range, map [-1, 1] back to [0, 255]
        if not self.VLM_3D_cfg.DATA_CONFIG.DATA_PROCESSOR.rgb_norm:
            rgb = (rgb + 1) * 127.5

        # Basic fields
        data_dict = {
            "points_xyz": xyz,
            "rgb": rgb,
            "pc_count": xyz.shape[0],
        }
        # Scale coordinates for voxelization (scale and shift to start from zero)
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

        # Process offsets to generate indexed voxel coordinates (prepend batch index: B, X, Y, Z)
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

        # Concatenate sparse coordinates across batches into [N, 4] (B, X, Y, Z)
        data_dict["points_xyz_voxel_scale"] = torch.cat(result, dim=0)

        # Determine voxel-grid spatial shape (based on max coordinates, clamped to minimum)
        data_dict["spatial_shape"] = torch.clamp(
            (data_dict["points_xyz_voxel_scale"].max(0).values[1:] + 1),
            min=self.VLM_3D_cfg.DATA_CONFIG.MIN_SPATIAL_SCALE,
        )
        data_dict["batch_idxs"] = data_dict["points_xyz_voxel_scale"][:, 0].to(
            torch.int32
        )

        # Build offsets from batch indices (common format for sparse tensors/convs)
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
