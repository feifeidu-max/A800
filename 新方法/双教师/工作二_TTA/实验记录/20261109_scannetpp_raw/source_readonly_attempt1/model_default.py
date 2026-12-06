import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import torch_scatter

from pointcept.models.losses import build_criteria
from pointcept.models.utils.structure import Point
from .builder import MODELS, build_model
from collections import OrderedDict


@MODELS.register_module()
class DefaultSegmentor(nn.Module):
    def __init__(self, backbone=None, criteria=None):
        super().__init__()
        self.backbone = build_model(backbone)
        self.criteria = build_criteria(criteria)

    def forward(self, input_dict):
        if "condition" in input_dict.keys():
            # PPT (https://arxiv.org/abs/2308.09718)
            # currently, only support one batch one condition
            input_dict["condition"] = input_dict["condition"][0]
        seg_logits = self.backbone(input_dict)
        # train
        if self.training:
            loss = self.criteria(seg_logits, input_dict["segment"])
            return dict(loss=loss)
        # eval
        elif "segment" in input_dict.keys():
            loss = self.criteria(seg_logits, input_dict["segment"])
            return dict(loss=loss, seg_logits=seg_logits)
        # test
        else:
            return dict(seg_logits=seg_logits)


@MODELS.register_module()
class DefaultSegmentorV2(nn.Module):
    def __init__(
        self,
        num_classes,
        backbone_out_channels,
        backbone=None,
        criteria=None,
    ):
        super().__init__()
        self.seg_head = (
            nn.Linear(backbone_out_channels, num_classes)
            if num_classes > 0
            else nn.Identity()
        )
        self.backbone = build_model(backbone)
        self.criteria = build_criteria(criteria)

    def getFeatures(self, input_dict):
        point = Point(input_dict)
        point = self.backbone(point)
        return point.feat

    def forward(self, input_dict):
        point = Point(input_dict)
        point = self.backbone(point)
        # Backbone added after v1.5.0 return Point instead of feat and use DefaultSegmentorV2
        # TODO: remove this part after make all backbone return Point only.
        if isinstance(point, Point):
            feat = point.feat
        else:
            feat = point
        seg_logits = self.seg_head(feat)
        # train
        if self.training:
            loss = self.criteria(seg_logits, input_dict["segment"])
            return dict(loss=loss)
        # eval
        elif "segment" in input_dict.keys():
            loss = self.criteria(seg_logits, input_dict["segment"])
            return dict(loss=loss, seg_logits=seg_logits)
        # test
        else:
            return dict(seg_logits=seg_logits)

@MODELS.register_module()
class OrthoProtoSegmentorBase(nn.Module):
    """
    Phase-1 model: train orthogonal prototypes for base classes only.

    Match the paper: Learning Orthogonal Prototypes for GFSS (Phase 1)
    - Learnable base prototype parameters (`base_proto`)
    - Orthogonally decompose features into the base-prototype subspace
    - An MLP classifier processes decomposed features
    - Return prototype similarity matrix for orthogonality-loss computation
    """
    def __init__(
        self,
        backbone=None,
        criteria=None,
        num_classes=200,
        backbone_out_channels=64,
    ):
        super().__init__()
        self.backbone = build_model(backbone)
        self.criteria = build_criteria(criteria)
        self.num_classes = num_classes
        d_model = backbone_out_channels
        
        # ========== Base prototype parameters (learnable in Phase 1) ==========
        self.base_proto = nn.Parameter(
            torch.randn(num_classes, d_model),
            requires_grad=True  # trained in Phase 1
        )
        # Orthogonal initialization (match the paper)
        nn.init.orthogonal_(self.base_proto)
        
        # ========== MLP classifier (match the paper's classifier) ==========
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, 1, bias=False)
        )
    
    @torch.cuda.amp.autocast(enabled=False)
    def orthogonal_decompose(self, feats, bases):
        """
        Orthogonally decompose features into the base-prototype subspace.
        
        Args:
            feats: [N, C] point features
            bases: [K, C] base prototypes
        
        Returns:
            out_fg: [N, K, C] projection onto the base subspace
            out_bg: [N, 1, C] background (orthogonal residual)
        """
        q = feats.to(torch.float)  # [N, C]
        s = F.normalize(bases.to(torch.float), p=2, dim=-1)  # [K, C]
        
        # Base projection: q_b = sum_i <q, s_i> * s_i
        proj = torch.matmul(q, s.t())  # [N, K]
        out_fg = proj.unsqueeze(2) * s.unsqueeze(0)  # [N, K, C]
        out_bg = q.unsqueeze(1) - out_fg.sum(1, keepdim=True)  # [N, 1, C]
        
        return out_fg, out_bg
    
    def forward(self, input_dict):
        point = Point(input_dict)
        point = self.backbone(point)
        
        if isinstance(point, Point):
            feat = point.feat  # [N, C]
        else:
            feat = point
        
        N, C = feat.shape
        
        # ========== Orthogonal decomposition + MLP classification (match the paper) ==========
        # 1) Decompose into the base subspace
        out_fg, out_bg = self.orthogonal_decompose(feat, self.base_proto)  # [N, K, C], [N, 1, C]
        
        # 2) Concatenate background and foreground features
        feats_all = torch.cat([out_bg, out_fg], dim=1)  # [N, 1+K, C]
        feats_all_flat = feats_all.reshape(N * (1 + self.num_classes), C)  # [N*(1+K), C]
        
        # 3) MLP classification
        preds = self.classifier(feats_all_flat).view(N, 1 + self.num_classes)  # [N, 1+K]
        
        # 4) Drop background; output foreground classes only (3D point cloud segmentation)
        seg_logits = preds[:, 1:]  # [N, K]
        
        # ========== Prototype similarity matrix (for orthogonality loss) ==========
        if self.training:
            # Normalize prototypes
            proto_norm = F.normalize(self.base_proto, p=2, dim=-1)  # [K, C]
            # Similarity matrix among base prototypes
            proto_sim = torch.matmul(proto_norm, proto_norm.t())  # [K, K]
            
            return dict(seg_logits=seg_logits, proto_sim=proto_sim)
        # eval
        elif "segment" in input_dict.keys():
            loss = self.criteria(seg_logits, input_dict["segment"])
            return dict(loss=loss, seg_logits=seg_logits)
        # test
        else:
            return dict(seg_logits=seg_logits)


@MODELS.register_module()
class RegisTrainSegmentor(nn.Module):
    """
    Phase-2 model: orthogonal-prototype implementation matching the paper.

    Match the paper: Learning Orthogonal Prototypes for GFSS
    - Learnable prototype parameters (`base_proto` + `novel_proto`)
    - Orthogonally decompose features into each prototype subspace
    - Dual MLP classifiers (`classifier` + `classifier_n`)
    - Return prototype similarity matrix for orthogonality-loss computation

    OGD support:
    - freeze_base=False: `base_proto` is trainable, protected by OGD soft constraints
    - freeze_base=True: `base_proto` is hard-frozen (legacy mode)
    """
    def __init__(
        self,
        num_base_classes,
        num_novel_classes,
        backbone_out_channels,
        backbone=None,
        criteria=None,
        freeze_base=False,  # whether to freeze base_proto (default False, for OGD)
    ):
        super().__init__()
        self.backbone = build_model(backbone)
        self.criteria = build_criteria(criteria)
        self.num_base = num_base_classes
        self.num_novel = num_novel_classes
        self.freeze_base = freeze_base
        d_model = backbone_out_channels
        
        # ========== Prototype parameters (match the paper's base_emb/novel_emb) ==========
        # Base prototypes (frozen or trainable depending on freeze_base)
        self.base_proto = nn.Parameter(
            torch.randn(num_base_classes, d_model),
            requires_grad=(not freeze_base)  # trainable for OGD or hard-frozen
        )
        
        # Novel prototypes (trained in Phase 2)
        self.novel_proto = nn.Parameter(
            torch.randn(num_novel_classes, d_model),
            requires_grad=True
        )
        # Orthogonal initialization
        nn.init.orthogonal_(self.novel_proto)
        
        # ========== MLP classifiers (match the paper's classifier) ==========
        # Base classifier: for components decomposed onto base prototypes
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, 1, bias=False)
        )
        
        # Novel classifier: for background + components decomposed onto novel prototypes
        self.classifier_n = nn.Sequential(
            nn.Linear(d_model, d_model, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, 1, bias=False)
        )
    
    @torch.cuda.amp.autocast(enabled=False)
    def orthogonal_decompose(self, feats, bases_b, bases_n=None):
        """
        Orthogonally decompose features into prototype subspaces (match the paper).
        
        Args:
            feats: [N, C] point features
            bases_b: [K_b, C] base prototypes
            bases_n: [K_n, C] novel prototypes (optional)
        
        Returns:
            If bases_n is None:
                out_fg: [N, K_b, C] projection onto the base subspace
                out_bg: [N, 1, C] background (orthogonal residual)
            If bases_n is not None:
                out_fg_b: [N, K_b, C] projection onto the base subspace
                out_fg_n: [N, K_n, C] projection onto the novel subspace
                out_bg: [N, 1, C] background (orthogonal residual)
        """
        q = feats.to(torch.float)  # [N, C]
        s1 = F.normalize(bases_b.to(torch.float), p=2, dim=-1)  # [K_b, C]
        
        # Base projection: q_b = sum_i <q, s1_i> * s1_i
        proj1 = torch.matmul(q, s1.t())  # [N, K_b]
        out_fg_b = proj1.unsqueeze(2) * s1.unsqueeze(0)  # [N, K_b, C]
        out_bg = q.unsqueeze(1) - out_fg_b.sum(1, keepdim=True)  # [N, 1, C]
        
        if bases_n is not None:
            # Novel projection (in the orthogonal complement of the base subspace)
            s2 = F.normalize(bases_n.to(torch.float), p=2, dim=-1)  # [K_n, C]
            proj2 = torch.matmul(out_bg.squeeze(1), s2.t())  # [N, K_n]
            out_fg_n = proj2.unsqueeze(2) * s2.unsqueeze(0)  # [N, K_n, C]
            out_bg = out_bg - out_fg_n.sum(1, keepdim=True)  # [N, 1, C]
            return out_fg_b, out_fg_n, out_bg
        else:
            return out_fg_b, out_bg

    def forward(self, input_dict):
        point = Point(input_dict)
        point = self.backbone(point)
        
        if isinstance(point, Point):
            feat = point.feat  # [N, C]
        else:
            feat = point
        
        N, C = feat.shape
        
        # ========== Orthogonal decomposition + MLP classification (match the paper) ==========
        # 1) Decompose into base/novel subspaces
        out_fg_b, out_fg_n, out_bg = self.orthogonal_decompose(
            feat, self.base_proto, self.novel_proto
        )  # [N, K_b, C], [N, K_n, C], [N, 1, C]
        
        # 2) Base classification: apply MLP to each base-projection component
        out_fg_b_flat = out_fg_b.reshape(N * self.num_base, C)  # [N*K_b, C]
        preds_base = self.classifier(out_fg_b_flat).view(N, self.num_base)  # [N, K_b]
        
        # 3) Novel classification: apply MLP to background + novel-projection components
        feats_n = torch.cat([out_bg, out_fg_n], dim=1)  # [N, 1+K_n, C]
        feats_n_flat = feats_n.reshape(N * (1 + self.num_novel), C)  # [N*(1+K_n), C]
        preds_novel = self.classifier_n(feats_n_flat).view(N, 1 + self.num_novel)  # [N, 1+K_n]
        
        # 4) Concatenate outputs: [base_1, ..., base_Kb, novel_1, ..., novel_Kn]
        # Note: 3D point cloud segmentation does not require an explicit background class.
        seg_logits = torch.cat([
            preds_base,            # base classes
            preds_novel[:, 1:]     # novel classes (drop background)
        ], dim=1)  # [N, K_b+K_n]
        
        # ========== Prototype similarity matrix (for orthogonality loss) ==========
        if self.training:
            # Normalize prototypes
            novel_norm = F.normalize(self.novel_proto, p=2, dim=-1)  # [K_n, C]
            base_norm = F.normalize(self.base_proto, p=2, dim=-1)  # [K_b, C]
            all_proto = torch.cat([novel_norm, base_norm], dim=0)  # [K_n+K_b, C]
            # Similarity matrix between novel prototypes and all prototypes
            proto_sim = torch.matmul(novel_norm, all_proto.t())  # [K_n, K_n+K_b]
            
            return dict(seg_logits=seg_logits, proto_sim=proto_sim)
        # eval
        elif "segment" in input_dict.keys():
            loss = self.criteria(seg_logits, input_dict["segment"])
            return dict(loss=loss, seg_logits=seg_logits)
        # test
        else:
            return dict(seg_logits=seg_logits)



@MODELS.register_module()
class DefaultClassifier(nn.Module):
    def __init__(
        self,
        backbone=None,
        criteria=None,
        num_classes=40,
        backbone_embed_dim=256,
    ):
        super().__init__()
        self.backbone = build_model(backbone)
        self.criteria = build_criteria(criteria)
        self.num_classes = num_classes
        self.backbone_embed_dim = backbone_embed_dim
        self.cls_head = nn.Sequential(
            nn.Linear(backbone_embed_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, input_dict):
        point = Point(input_dict)
        point = self.backbone(point)
        # Backbone added after v1.5.0 return Point instead of feat
        # And after v1.5.0 feature aggregation for classification operated in classifier
        # TODO: remove this part after make all backbone return Point only.
        if isinstance(point, Point):
            point.feat = torch_scatter.segment_csr(
                src=point.feat,
                indptr=nn.functional.pad(point.offset, (1, 0)),
                reduce="mean",
            )
            feat = point.feat
        else:
            feat = point
        cls_logits = self.cls_head(feat)
        if self.training:
            loss = self.criteria(cls_logits, input_dict["category"])
            return dict(loss=loss)
        elif "category" in input_dict.keys():
            loss = self.criteria(cls_logits, input_dict["category"])
            return dict(loss=loss, cls_logits=cls_logits)
        else:
            return dict(cls_logits=cls_logits)
