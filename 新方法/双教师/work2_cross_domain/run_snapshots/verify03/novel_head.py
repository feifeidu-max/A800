"""HOP3D 的 12 源基类 + 18 目标新类头，仅接收冻结骨干的特征。

公式依据 evidence/source_snapshot_20261106/model_default.py 的
OrthoProtoSegmentorBase / RegisTrainSegmentor（约 138--171、275--324 行）。
逐行归一化原型后做投影；不改用伪逆，不重新正交化源原型，也不把随机
novel_proto 额外投影到 base 的正交补。源码中的“正交”分解依赖已学原型。
本模块不加载文件、不创建骨干；接入方仍须把冻结骨干置为 eval。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import math
from numbers import Integral, Real

import torch
from torch import Tensor, nn
from torch.nn import functional as F


SOURCE_BASE_NAMES = (
    "refrigerator", "desk", "curtain", "bookshelf", "bed", "table", "window",
    "cabinet", "door", "chair", "floor", "wall",
)
COMMON_BASE_IDS = tuple(range(5, 12))
NUM_BASE = 12
NUM_NOVEL = 18
FEATURE_DIM = 256
_HEAD_SHAPES = {
    "base_proto": (12, 256),
    "classifier.0.weight": (256, 256),
    "classifier.2.weight": (256, 256),
    "classifier.4.weight": (1, 256),
}


def _check_weight(value: Tensor, shape: tuple[int, ...], name: str) -> None:
    if not isinstance(value, Tensor) or tuple(value.shape) != shape:
        raise ValueError(f"{name}: expected Tensor{shape}")
    # 已审计的源头为 float32；拒绝静默转换源参数，保持迁移含义明确。
    if value.dtype != torch.float32 or value.layout != torch.strided:
        raise ValueError(f"{name}: expected a dense float32 tensor")
    if value.device.type == "meta" or not torch.isfinite(value).all().item():
        raise ValueError(f"{name}: expected finite, materialized weights")


def _classifier_from_weights(weights: Sequence[Tensor]) -> nn.Sequential:
    # meta 层不消耗全局 RNG；权重由源张量或本地 CPU Generator 提供。
    modules: list[nn.Module] = []
    for index, weight in enumerate(weights):
        layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False,
                          device="meta", dtype=weight.dtype)
        layer.weight = nn.Parameter(weight.detach().clone())
        modules.append(layer)
        if index < 2:
            modules.append(nn.ReLU(inplace=True))
    return nn.Sequential(*modules)


def _check_classifier(classifier: nn.Module, device: torch.device) -> None:
    if not isinstance(classifier, nn.Sequential) or list(classifier._modules) != [
        "0", "1", "2", "3", "4"
    ]:
        raise ValueError("base_classifier must be Linear-ReLU-Linear-ReLU-Linear")
    expected = {0: (256, 256), 2: (256, 256), 4: (1, 256)}
    for index, shape in expected.items():
        layer = classifier[index]
        if not isinstance(layer, nn.Linear) or layer.bias is not None:
            raise ValueError(f"classifier.{index}: expected bias-free Linear")
        _check_weight(layer.weight, shape, f"classifier.{index}.weight")
        if layer.weight.device != device:
            raise ValueError("source prototype and classifier devices differ")
    if any(not isinstance(classifier[i], nn.ReLU) for i in (1, 3)):
        raise ValueError("source classifier activations must be ReLU")
    if set(classifier.state_dict()) != {"0.weight", "2.weight", "4.weight"}:
        raise ValueError("unexpected source classifier state")


class CrossDomainHead(nn.Module):
    """冻结源头的独立副本，只训练 novel_proto 与 classifier_n。

    输入 features[N,256]，输出内部顺序 logits[N,30]。输入特征会 detach，
    防止 head-only 优化意外回传骨干；这不能代替接入方的 backbone.eval()。
    源 12 类顺序固定，不按目标类别重排或裁成 7 类。
    """

    def __init__(self, base_proto: Tensor, base_classifier: nn.Module,
                 num_novel: int = NUM_NOVEL, seed: int = 20261106):
        super().__init__()
        if isinstance(num_novel, bool) or num_novel != NUM_NOVEL:
            raise ValueError("this protocol requires exactly 18 novel classes")
        if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        _check_weight(base_proto, _HEAD_SHAPES["base_proto"], "base_proto")
        if (base_proto.norm(dim=1) == 0).any().item():
            raise ValueError("base_proto contains a zero prototype")
        _check_classifier(base_classifier, base_proto.device)
        self.num_base = NUM_BASE
        self.num_novel = NUM_NOVEL
        self.num_classes = NUM_BASE + NUM_NOVEL
        self.feature_dim = FEATURE_DIM
        self.source_class_names = SOURCE_BASE_NAMES
        self.seed = int(seed)
        self.base_proto = nn.Parameter(base_proto.detach().clone(), requires_grad=False)
        self.classifier = copy.deepcopy(base_classifier)
        self.classifier.requires_grad_(False).eval()

        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        # 与真实源码一致：randn 创建参数，然后 orthogonal_ 覆写初始化。
        novel = torch.randn(NUM_NOVEL, FEATURE_DIM, generator=generator,
                            device="cpu", dtype=torch.float32)
        # Torch 2.1 的 nn.init.orthogonal_ 不接收 generator；按官方二维
        # normal_ -> QR -> R 对角符号校正公式实现，保留上面的 randn 消耗。
        flattened = novel.new_empty((NUM_NOVEL, FEATURE_DIM)).normal_(0, 1, generator=generator)
        q, r = torch.linalg.qr(flattened.t())  # 行数 < 列数：先转置，使行正交。
        q.mul_(torch.diag(r).sign())
        novel.copy_(q.t())
        self.novel_proto = nn.Parameter(novel.to(device=base_proto.device))
        weights = []
        for shape in ((256, 256), (256, 256), (1, 256)):
            weight = torch.empty(shape, device="cpu", dtype=torch.float32)
            # 等价于 kaiming_uniform_(a=sqrt(5), mode='fan_in')，但只向
            # Torch 2.1 已支持的 Tensor.uniform_ 传 generator。
            gain = nn.init.calculate_gain("leaky_relu", math.sqrt(5))
            bound = math.sqrt(3.0) * (gain / math.sqrt(shape[1]))
            weight.uniform_(-bound, bound, generator=generator)
            weights.append(weight.to(device=base_proto.device))
        self.classifier_n = _classifier_from_weights(weights)

    @classmethod
    def from_source_state(cls, state_dict: Mapping[str, Tensor],
                          expected_class_names: Sequence[str], *,
                          num_novel: int = NUM_NOVEL, seed: int = 20261106) -> CrossDomainHead:
        """仅提取已审计 Phase1 的 base_proto/classifier，不加载骨干。

        expected_class_names 必须是配置/类别证据给出的源 12 类原顺序；权重
        本身不含类名，不能从张量推断语义。忽略 backbone.* 的值，拒绝
        novel_proto/classifier_n、其他未知状态、遗漏、冲突与错误形状。
        自动剥除一个或多个 module. 前缀，不修改传入 mapping 或张量。
        """
        if tuple(expected_class_names) != SOURCE_BASE_NAMES:
            raise ValueError("expected_class_names must match the recorded source 12-class order")
        if not isinstance(state_dict, Mapping):
            raise TypeError("state_dict must be a flat parameter mapping")
        head = {}
        for original_key, value in state_dict.items():
            if not isinstance(original_key, str):
                raise ValueError("source state keys must be strings")
            key = original_key
            while key.startswith("module."):
                key = key[len("module."):]
            if key.startswith("backbone."):
                continue
            if key not in _HEAD_SHAPES:
                raise ValueError(f"unexpected source state key: {original_key}")
            if key in head:
                raise ValueError(f"duplicate source head key after module stripping: {key}")
            _check_weight(value, _HEAD_SHAPES[key], key)
            head[key] = value
        missing = sorted(set(_HEAD_SHAPES) - set(head))
        if missing:
            raise ValueError(f"missing source head keys: {missing}")
        device = head["base_proto"].device
        if any(value.device != device for value in head.values()):
            raise ValueError("source head tensors must share one device")
        classifier = _classifier_from_weights([
            head[f"classifier.{i}.weight"] for i in (0, 2, 4)
        ])
        return cls(head["base_proto"], classifier, num_novel=num_novel, seed=seed)

    def train(self, mode: bool = True) -> CrossDomainHead:
        super().train(mode)
        self.classifier.eval()
        return self

    def novel_parameters(self):
        """供优化器直接使用；只有 1 个新原型参数和 3 个新 MLP 权重。"""
        yield self.novel_proto
        yield from self.classifier_n.parameters()

    def _base_path(self, features: Tensor) -> tuple[Tensor, Tensor]:
        if not isinstance(features, Tensor) or features.ndim != 2 or features.shape[1] != FEATURE_DIM:
            raise ValueError("features must have shape [N,256]")
        if not features.is_floating_point() or features.device != self.base_proto.device:
            raise ValueError("features must be floating point on the head device")
        n = features.shape[0]
        # 真实源码显式用 float32 分解。禁用外部 autocast，且不使用 CUDA API。
        with torch.no_grad(), torch.autocast(device_type=features.device.type, enabled=False):
            q = features.detach().float()
            base = F.normalize(self.base_proto.float(), p=2, dim=-1)
            projection = q @ base.t()
            base_fg = projection.unsqueeze(2) * base.unsqueeze(0)
            residual = q.unsqueeze(1) - base_fg.sum(1, keepdim=True)
            base_logits = self.classifier(base_fg.reshape(n * NUM_BASE, FEATURE_DIM))
            return base_logits.view(n, NUM_BASE), residual

    def source_logits(self, features: Tensor) -> Tensor:
        """返回同一冻结源路径的 12 类 logits；不执行新头，用于 S0/选点。"""
        return self._base_path(features)[0]

    def forward(self, features: Tensor) -> Tensor:
        base_logits, residual = self._base_path(features)
        n = features.shape[0]
        with torch.autocast(device_type=features.device.type, enabled=False):
            novel = F.normalize(self.novel_proto.float(), p=2, dim=-1)
            projection_n = residual.squeeze(1) @ novel.t()
            novel_fg = projection_n.unsqueeze(2) * novel.unsqueeze(0)
            background = residual - novel_fg.sum(1, keepdim=True)
            feats_n = torch.cat([background, novel_fg], dim=1)
            novel_logits = self.classifier_n(
                feats_n.reshape(n * (1 + NUM_NOVEL), FEATURE_DIM)
            ).view(n, 1 + NUM_NOVEL)
            return torch.cat([base_logits, novel_logits[:, 1:]], dim=1)


def base_mass_anchor(logits30: Tensor, source_logits12: Tensor,
                     source_prediction_mask: Tensor | None = None,
                     support_target: Tensor | None = None, *,
                     common_base_ids: Sequence[int] = COMMON_BASE_IDS,
                     confidence_threshold: float = 0.9,
                     weight: float = 1.0) -> Tensor:
    """对源预测选出的共同基类代理点计算 weight * KL([q_source,0_18] || p)。

    q_source = softmax(source_logits12.detach(), dim=1)，保留完整 12 维分布；
    p = softmax(logits30, dim=1)，绝不在 base12 上重新归一化学生概率。
    默认选点：源 max softmax >= 固定 0.9，且 argmax 属于内部类 5..11。
    source_prediction_mask 只能进一步缩小集合，须来自源预测/合法无标签
    稳定性条件，不能来自未授权 GT。阈值须事先固定，不能用查询 GT 调参。

    support_target 仅允许 -1（ignore）或授权目标 novel 内部 ID 12..29；
    所有有效支持点排除。这里不接收目标 base/query GT；非法标签直接报错。
    代理 mask 不保证真实类别；source-only 0..4 不作为共同 base 选点。
    无选点/weight=0 时返回与学生相连的可导零；源教师和 mask 都不回传。
    """
    if not isinstance(logits30, Tensor) or logits30.ndim != 2 or logits30.shape[1] != 30:
        raise ValueError("logits30 must have shape [N,30]")
    n = logits30.shape[0]
    if not isinstance(source_logits12, Tensor) or tuple(source_logits12.shape) != (n, 12):
        raise ValueError("source_logits12 must have shape [N,12]")
    if (not logits30.is_floating_point() or not source_logits12.is_floating_point()
            or source_logits12.device != logits30.device):
        raise ValueError("source/student logits must be floating point on one device")
    if not torch.isfinite(logits30).all().item() or not torch.isfinite(source_logits12).all().item():
        raise ValueError("source/student logits must be finite")
    if (isinstance(weight, bool) or not isinstance(weight, Real)
            or not math.isfinite(weight) or weight < 0):
        raise ValueError("weight must be a finite nonnegative number")
    if (isinstance(confidence_threshold, bool) or not isinstance(confidence_threshold, Real)
            or not math.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1):
        raise ValueError("confidence_threshold must be in [0,1]")
    common_ids = tuple(common_base_ids)
    if (not common_ids or any(isinstance(i, bool) or not isinstance(i, Integral)
                              or i not in COMMON_BASE_IDS for i in common_ids)
            or len(set(common_ids)) != len(common_ids)):
        raise ValueError("common_base_ids must be a nonempty subset of internal IDs 5..11")
    if source_prediction_mask is not None:
        if (not isinstance(source_prediction_mask, Tensor)
                or tuple(source_prediction_mask.shape) != (n,)
                or source_prediction_mask.dtype != torch.bool
                or source_prediction_mask.device != logits30.device):
            raise ValueError("source_prediction_mask must be a boolean [N] tensor on the logits device")
    if support_target is not None:
        if (not isinstance(support_target, Tensor) or tuple(support_target.shape) != (n,)
                or support_target.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64)
                or support_target.device != logits30.device):
            raise ValueError("support_target must be an integer [N] tensor on the logits device")
        allowed = (support_target == -1) | ((support_target >= 12) & (support_target < 30))
        if not allowed.all().item():
            raise ValueError("support_target permits only ignore -1 and authorized novel IDs 12..29")

    dtype = torch.float64 if logits30.dtype == torch.float64 else torch.float32
    with torch.no_grad():
        q_source = F.softmax(source_logits12.detach().to(dtype=dtype), dim=1)
        confidence, prediction = q_source.max(dim=1)
        common = torch.tensor(common_ids, device=logits30.device, dtype=torch.long)
        mask = (confidence >= confidence_threshold) & (prediction[:, None] == common).any(dim=1)
        if source_prediction_mask is not None:
            mask &= source_prediction_mask
        if support_target is not None:
            mask &= support_target == -1
        # 显式嵌入 [q_source, 0_18]；零概率新类项的前向 KL 为零。
        q_full = F.pad(q_source, (0, 18), value=0.0)
    if weight == 0 or not mask.any().item():
        # 空切片求和避免先大规模求和再乘 0 的潜在溢出，仍保留 autograd 边。
        return logits30.reshape(-1)[:0].sum()
    log_p = F.log_softmax(logits30[mask].to(dtype=dtype), dim=1)
    return F.kl_div(log_p, q_full[mask], reduction="batchmean") * float(weight)
