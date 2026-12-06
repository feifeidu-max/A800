"""小规模合成 CPU 测试；不导入源码快照，不加载权重或真实样本。

运行：OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -B test_novel_head.py
测试中 torch 线程=2，最大合成点数 N=32，不设置或读取 CUDA 状态。
"""
import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(2)

from novel_head import (
    COMMON_BASE_IDS, SOURCE_BASE_NAMES, CrossDomainHead, base_mass_anchor,
)
from protocol import compile_protocol, evaluation_confusion, metrics


def reference_orthogonal_cpu_(tensor, generator):
    """用官方不带 generator 的 API 作独立参照，并恢复 CPU 全局 RNG。"""
    with torch.random.fork_rng(devices=[]):
        torch.random.set_rng_state(generator.get_state())
        nn.init.orthogonal_(tensor)
        generator.set_state(torch.random.get_rng_state())
    return tensor


def make_source_state(seed=91):
    """生成已审计形状的合成源参数，不读 checkpoint。"""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    state = {"base_proto": torch.randn(12, 256, generator=generator)}
    reference_orthogonal_cpu_(state["base_proto"], generator)
    # 已学习源原型不必精确正交；保留非正交与非单位行长以防错误 QR/伪逆。
    state["base_proto"][1].add_(state["base_proto"][0], alpha=0.03)
    state["base_proto"].mul_(torch.linspace(1.3, 3.9, 12).unsqueeze(1))
    for index, shape in ((0, (256, 256)), (2, (256, 256)), (4, (1, 256))):
        state[f"classifier.{index}.weight"] = torch.randn(shape, generator=generator) * 0.05
    return state


def source_classifier(state):
    """本地 CPU 测试夹具；不消耗全局 RNG。"""
    layers = []
    for index in (0, 2, 4):
        weight = state[f"classifier.{index}.weight"]
        layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
        layer.weight = nn.Parameter(weight.clone())
        layers.append(layer)
        if index != 4:
            layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


def phase1_reference(features, state):
    """逐步转写快照 Phase1 138--171 行，保留背景拼接后再丢弃。"""
    q = features.float()
    s = F.normalize(state["base_proto"].float(), p=2, dim=-1)
    foreground = (q @ s.t()).unsqueeze(2) * s.unsqueeze(0)
    background = q.unsqueeze(1) - foreground.sum(1, keepdim=True)
    all_components = torch.cat([background, foreground], dim=1)
    return source_classifier(state)(all_components.reshape(-1, 256)).view(-1, 13)[:, 1:]


def regis_reference(features, head):
    """快照 Regis 275--324 行的独立算式，不执行第三方模块。"""
    q = features.float()
    b = F.normalize(head.base_proto.float(), p=2, dim=-1)
    n = F.normalize(head.novel_proto.float(), p=2, dim=-1)
    base_parts = torch.einsum("nc,kc->nk", q, b)[..., None] * b
    base_residual = q - base_parts.sum(dim=1)
    novel_parts = torch.einsum("nc,kc->nk", base_residual, n)[..., None] * n
    residual = base_residual[:, None] - novel_parts.sum(dim=1, keepdim=True)
    base_scores = head.classifier(base_parts.reshape(-1, 256)).view(-1, 12)
    novel_parts_with_bg = torch.cat([residual, novel_parts], dim=1)
    novel_scores = head.classifier_n(novel_parts_with_bg.reshape(-1, 256)).view(-1, 19)
    return torch.cat([base_scores, novel_scores[:, 1:]], dim=1)


def confident_source(predictions):
    values = torch.zeros(len(predictions), 12)
    for i, prediction in enumerate(predictions):
        values[i, prediction] = 12.0
    return values


class CrossDomainHeadTests(unittest.TestCase):
    def setUp(self):
        self.state = make_source_state()
        self.generator = torch.Generator(device="cpu").manual_seed(13)
        self.features = torch.randn(32, 256, generator=self.generator)

    def make_head(self, **kwargs):
        return CrossDomainHead.from_source_state(self.state, SOURCE_BASE_NAMES, **kwargs)

    def test_actual_phase1_and_regis_formula_and_order(self):
        head = self.make_head()
        result = head(self.features)
        self.assertEqual(result.shape, (32, 30))
        torch.testing.assert_close(head.source_logits(self.features), result[:, :12], rtol=0, atol=0)
        self.assertFalse(head.source_logits(self.features).requires_grad)
        torch.testing.assert_close(result[:, :12], phase1_reference(self.features, self.state),
                                   rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(result, regis_reference(self.features, head),
                                   rtol=1e-6, atol=1e-7)
        self.assertEqual(head.source_class_names, SOURCE_BASE_NAMES)
        # 改变 novel 原型的方向不许影响 base 路径。
        before = result[:, :12].detach().clone()
        with torch.no_grad():
            head.novel_proto.copy_(torch.randn(18, 256, generator=self.generator))
        torch.testing.assert_close(head(self.features)[:, :12], before, rtol=0, atol=0)

    def test_base_logits_bitwise_unchanged_after_real_novel_update(self):
        head = self.make_head().train()
        features = self.features.clone().requires_grad_()
        source_before = {key: value.clone() for key, value in self.state.items()}
        before = head(features).detach().clone()
        frozen_before = {name: parameter.detach().clone() for name, parameter in head.named_parameters()
                         if not parameter.requires_grad}
        novel_before = {name: parameter.detach().clone() for name, parameter in head.named_parameters()
                        if parameter.requires_grad}
        trainable = {name for name, parameter in head.named_parameters() if parameter.requires_grad}
        self.assertEqual(trainable, {"novel_proto", "classifier_n.0.weight", "classifier_n.2.weight",
                                     "classifier_n.4.weight"})
        self.assertEqual({id(p) for p in head.novel_parameters()},
                         {id(p) for p in head.parameters() if p.requires_grad})
        optimizer = torch.optim.SGD(head.novel_parameters(), lr=0.2)
        target = 12 + torch.arange(32) % 18
        loss = F.cross_entropy(head(features), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for name, parameter in head.named_parameters():
            if parameter.requires_grad:
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all().item(), name)
                self.assertGreater(parameter.grad.norm().item(), 0, name)
            else:
                self.assertIsNone(parameter.grad, name)
        self.assertIsNone(features.grad)
        optimizer.step()
        after = head(features).detach()
        torch.testing.assert_close(before[:, :12], after[:, :12], rtol=0, atol=0)
        self.assertGreater((before[:, 12:] - after[:, 12:]).abs().max().item(), 0)
        parameters = dict(head.named_parameters())
        for name, value in frozen_before.items():
            torch.testing.assert_close(parameters[name], value, rtol=0, atol=0)
        for name, value in novel_before.items():
            self.assertFalse(torch.equal(parameters[name], value), name)
        for name, value in source_before.items():
            torch.testing.assert_close(self.state[name], value, rtol=0, atol=0)
        self.assertFalse(head.classifier.training)
        self.assertTrue(head.classifier_n.training)
        self.assertFalse(list(head.buffers()))

    def test_clone_and_freeze_never_mutate_original_module(self):
        classifier = source_classifier(self.state).train()
        proto = self.state["base_proto"].clone().requires_grad_()
        source_weights = [parameter.detach().clone() for parameter in classifier.parameters()]
        head = CrossDomainHead(proto, classifier)
        self.assertTrue(proto.requires_grad)
        self.assertTrue(classifier.training)
        self.assertTrue(all(parameter.requires_grad for parameter in classifier.parameters()))
        self.assertNotEqual(proto.data_ptr(), head.base_proto.data_ptr())
        for source, copied in zip(classifier.parameters(), head.classifier.parameters()):
            self.assertNotEqual(source.data_ptr(), copied.data_ptr())
            self.assertFalse(copied.requires_grad)
        before = head(self.features).detach().clone()
        with torch.no_grad():
            proto.fill_(20)
            for parameter in classifier.parameters():
                parameter.add_(1)
        torch.testing.assert_close(head(self.features), before, rtol=0, atol=0)
        # 原模块仍与构造时不同，证明头没有重新写入或重新绑定源参数。
        self.assertTrue(all(not torch.equal(now, old)
                            for now, old in zip(classifier.parameters(), source_weights)))

    def test_deterministic_orthogonal_init_without_global_rng_change(self):
        before = torch.random.get_rng_state().clone()
        first = self.make_head(seed=20261106)
        torch.testing.assert_close(torch.random.get_rng_state(), before, rtol=0, atol=0)
        second = self.make_head(seed=20261106)
        third = self.make_head(seed=20261107)
        torch.testing.assert_close(torch.random.get_rng_state(), before, rtol=0, atol=0)
        for name, value in first.state_dict().items():
            torch.testing.assert_close(value, second.state_dict()[name], rtol=0, atol=0)
        self.assertFalse(torch.equal(first.novel_proto, third.novel_proto))
        self.assertFalse(torch.equal(first.classifier_n[0].weight, third.classifier_n[0].weight))
        torch.testing.assert_close(first.novel_proto @ first.novel_proto.t(), torch.eye(18),
                                   rtol=1e-5, atol=1e-6)
        # 独立复现源码 randn -> orthogonal_，不能偷偷改成对 base 做 QR。
        generator = torch.Generator(device="cpu").manual_seed(20261106)
        expected = torch.randn(18, 256, generator=generator)
        reference_orthogonal_cpu_(expected, generator)
        torch.testing.assert_close(first.novel_proto, expected, rtol=0, atol=0)
        for index in (0, 2, 4):
            layer = first.classifier_n[index]
            self.assertIsNone(layer.bias)
            self.assertLessEqual(layer.weight.abs().max().item(), 1 / 256**0.5)

    def test_torch21_initializers_preserve_rng_and_match_official(self):
        before = torch.random.get_rng_state().clone()
        old_orthogonal, old_kaiming = nn.init.orthogonal_, nn.init.kaiming_uniform_
        # 模拟 Torch 2.1 的无 generator 签名；Linear(meta) 内部调用仍合法。
        def torch21_orthogonal(tensor, gain=1):
            return old_orthogonal(tensor, gain=gain)
        def torch21_kaiming(tensor, a=0, mode="fan_in", nonlinearity="leaky_relu"):
            return old_kaiming(tensor, a=a, mode=mode, nonlinearity=nonlinearity)
        with patch.object(nn.init, "orthogonal_", torch21_orthogonal), patch.object(
                nn.init, "kaiming_uniform_", torch21_kaiming):
            head = self.make_head(seed=20261106)
        torch.testing.assert_close(torch.random.get_rng_state(), before, rtol=0, atol=0)
        torch.testing.assert_close(head.novel_proto @ head.novel_proto.t(), torch.eye(18),
                                   rtol=1e-5, atol=1e-6)
        # 独立官方 API 复现完整随机流：包含最初被覆写的 randn 和全部 MLP。
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(20261106)
            expected = torch.randn(18, 256)
            old_orthogonal(expected)
            torch.testing.assert_close(head.novel_proto, expected, rtol=0, atol=0)
            for index in (0, 2, 4):
                weight = torch.empty_like(head.classifier_n[index].weight)
                old_kaiming(weight, a=5**0.5)
                torch.testing.assert_close(head.classifier_n[index].weight, weight, rtol=0, atol=0)
        torch.testing.assert_close(torch.random.get_rng_state(), before, rtol=0, atol=0)

    def test_transfer_module_prefix_and_only_source_head(self):
        before = {name: value.clone() for name, value in self.state.items()}
        wrapped = {"module.module." + key: value for key, value in self.state.items()}
        wrapped["module.backbone.unused"] = object()  # 不应尝试读取/拷贝骨干内容。
        head = CrossDomainHead.from_source_state(wrapped, list(SOURCE_BASE_NAMES))
        for key, value in before.items():
            torch.testing.assert_close(head.state_dict()[key], value, rtol=0, atol=0)
            torch.testing.assert_close(self.state[key], value, rtol=0, atol=0)
            self.assertNotEqual(head.state_dict()[key].data_ptr(), self.state[key].data_ptr())

    def test_transfer_rejects_each_missing_or_wrong_shaped_head_tensor(self):
        for key in self.state:
            with self.subTest(missing=key), self.assertRaisesRegex(ValueError, "missing"):
                CrossDomainHead.from_source_state({k: v for k, v in self.state.items() if k != key},
                                                 SOURCE_BASE_NAMES)
            wrong = dict(self.state)
            wrong[key] = wrong[key][:-1]
            with self.subTest(shape=key), self.assertRaisesRegex(ValueError, "expected Tensor"):
                CrossDomainHead.from_source_state(wrong, SOURCE_BASE_NAMES)

    def test_transfer_rejects_bad_class_order_dtype_phase2_and_duplicate(self):
        with self.assertRaisesRegex(ValueError, "source 12-class order"):
            CrossDomainHead.from_source_state(self.state, tuple(reversed(SOURCE_BASE_NAMES)))
        for key, value in (("novel_proto", torch.zeros(18, 256)),
                           ("classifier_n.0.weight", torch.zeros(256, 256)),
                           ("classifier.0.bias", torch.zeros(256)),
                           ("unknown", torch.zeros(1)),
                           ("module.base_proto", self.state["base_proto"])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                CrossDomainHead.from_source_state({**self.state, key: value}, SOURCE_BASE_NAMES)
        for broken in (self.state["base_proto"].double(), torch.zeros(12, 256),
                       torch.full((12, 256), float("nan"))):
            with self.subTest(broken=broken.dtype), self.assertRaises(ValueError):
                CrossDomainHead.from_source_state({**self.state, "base_proto": broken}, SOURCE_BASE_NAMES)
        with self.assertRaises(ValueError):
            self.make_head(num_novel=17)
        with self.assertRaises(ValueError):
            self.make_head(seed=-1)
        with self.assertRaises(ValueError):
            CrossDomainHead(self.state["base_proto"], nn.Identity())

    def test_empty_and_invalid_features(self):
        head = self.make_head()
        self.assertEqual(head(torch.zeros(0, 256)).shape, (0, 30))
        for invalid in (torch.zeros(4, 12), torch.zeros(256), torch.zeros(4, 256, dtype=torch.long)):
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                head(invalid)

    def test_conditional_12_kl_zero_novel_gradient_full_30_kl_nonzero(self):
        head = self.make_head()
        # 让真实冻结源路径在这些合成点上达到固定 .9 门槛。
        with torch.no_grad():
            head.classifier[0].weight.copy_(torch.eye(256))
            head.classifier[2].weight.copy_(torch.eye(256))
            head.classifier[4].weight.fill_(0.35)
        # 保留新类残差，并避免数百量级源 logit 让概率饱和到精确 1。
        feature = head.base_proto[7:8].detach().clone().repeat(8, 1) + 0.1 * self.features[:8]
        logits = head(feature)
        teacher = logits[:, :12].detach()
        self.assertTrue((teacher.softmax(1).max(1).values >= 0.9).all().item())
        self.assertTrue((teacher.argmax(1) == 7).all().item())
        novel_parameters = tuple(head.novel_parameters())
        conditional = F.kl_div(F.log_softmax(logits[:, :12], dim=1),
                               F.softmax(teacher, dim=1), reduction="batchmean")
        conditional_gradients = torch.autograd.grad(conditional, novel_parameters,
                                                     retain_graph=True, allow_unused=True)
        self.assertTrue(all(gradient is None or torch.count_nonzero(gradient).item() == 0
                            for gradient in conditional_gradients))
        full = base_mass_anchor(logits, teacher)
        full_gradients = torch.autograd.grad(full, novel_parameters, allow_unused=True)
        self.assertTrue(all(gradient is not None and gradient.norm().item() > 0
                            for gradient in full_gradients))
        expected = -logits.log_softmax(1)[:, :12].logsumexp(1).mean()
        torch.testing.assert_close(full, expected, rtol=1e-4, atol=1e-6)

    def test_source_private_five_never_become_evaluation_base(self):
        root = Path(__file__).parent
        evidence = json.loads((root / "evidence/source_target_taxonomy.json").read_text(encoding="utf-8"))
        protocol = compile_protocol(evidence)
        self.assertEqual(tuple(protocol["source_base_names"]), SOURCE_BASE_NAMES)
        self.assertEqual(protocol["internal_to_eval"][:5], [-2] * 5)
        self.assertEqual(protocol["internal_to_eval"][5:12], list(range(7)))
        # 全30 argmax保留私有错误，不先屏蔽 source-only logits。
        logits = torch.zeros(5, 30)
        logits[torch.arange(5), torch.arange(5)] = 20.0
        confusion = evaluation_confusion(logits.argmax(1).tolist(), [3] * 5, protocol)
        result = metrics(confusion, protocol["num_evaluation_base"])
        self.assertEqual(result["source_private_predictions_on_valid_gt"], 5)
        self.assertEqual(result["base"], 0)
        self.assertEqual(sum(confusion[0]), 5)
        anchor_input = logits.requires_grad_()
        loss = base_mass_anchor(anchor_input, confident_source(range(5)))
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertEqual(anchor_input.grad.count_nonzero().item(), 0)


class BaseMassAnchorTests(unittest.TestCase):
    def test_explicit_30_forward_kl_mask_and_detached_teacher(self):
        generator = torch.Generator(device="cpu").manual_seed(100)
        student = torch.randn(7, 30, generator=generator).requires_grad_()
        source = confident_source([5, 6, 0, 7, 8, 11, 9])
        source[5].zero_()  # 低置信共同基类候选不入选。
        source.requires_grad_()
        prediction_mask = torch.tensor([True, False, True, True, True, True, True])
        support = torch.tensor([-1, -1, -1, 12, 29, -1, -1])
        loss = base_mass_anchor(student, source, prediction_mask, support, weight=0.3)
        selected = torch.tensor([0, 6])
        q12 = source.detach()[selected].softmax(1)
        q30 = torch.cat([q12, torch.zeros(2, 18)], dim=1)
        log_p = student[selected].log_softmax(1)
        expected = (torch.xlogy(q30, q30) - q30 * log_p).sum(1).mean() * 0.3
        torch.testing.assert_close(loss, expected, rtol=1e-6, atol=1e-7)
        loss.backward()
        self.assertIsNone(source.grad)
        self.assertTrue((student.grad[selected, 12:] > 0).all().item())
        self.assertEqual(student.grad[[1, 2, 3, 4, 5]].count_nonzero().item(), 0)
        # 保留全部12教师概率，不能裁成共同7类后重归一化。
        self.assertTrue((q30[:, :5] > 0).all().item())

    def test_valid_novel_support_has_no_anchor_counter_gradient(self):
        generator = torch.Generator(device="cpu").manual_seed(35)
        values = torch.randn(4, 30, generator=generator)
        source = confident_source([5, 5, 5, 5])
        support = torch.tensor([12, -1, 29, -1])
        student = values.clone().requires_grad_()
        ce = F.cross_entropy(student, support, ignore_index=-1)
        ce_gradient = torch.autograd.grad(ce, student, retain_graph=True)[0]
        anchor = base_mass_anchor(student, source, support_target=support)
        anchor_gradient = torch.autograd.grad(anchor, student, retain_graph=True)[0]
        total_gradient = torch.autograd.grad(ce + anchor, student)[0]
        positives = support >= 12
        self.assertEqual(anchor_gradient[positives].count_nonzero().item(), 0)
        torch.testing.assert_close(total_gradient[positives], ce_gradient[positives], rtol=0, atol=0)
        self.assertTrue((total_gradient[torch.tensor([0, 2]), torch.tensor([12, 29])] < 0).all().item())
        self.assertGreater(anchor_gradient[~positives, 12:].norm().item(), 0)

    def test_empty_mask_empty_batch_all_support_and_zero_weight_are_differentiable(self):
        cases = [
            (torch.zeros(4, 12), None, None, 1.0),
            (confident_source([5] * 4), torch.zeros(4, dtype=torch.bool), None, 1.0),
            (confident_source([5] * 4), None, torch.tensor([12, 13, 14, 15]), 1.0),
            (confident_source([5] * 4), None, None, 0.0),
            (torch.zeros(0, 12), None, None, 1.0),
        ]
        for source, mask, support, weight in cases:
            with self.subTest(n=len(source), weight=weight, all_support=support is not None):
                student = torch.zeros(len(source), 30, requires_grad=True)
                loss = base_mass_anchor(student, source, mask, support, weight=weight)
                self.assertEqual(loss.item(), 0)
                self.assertTrue(loss.requires_grad)
                loss.backward()
                self.assertIsNotNone(student.grad)
                self.assertEqual(student.grad.count_nonzero().item(), 0)

    def test_default_fixed_threshold_and_extra_mask_only_shrink(self):
        source = confident_source([5, 6, 1, 7])
        source[0].zero_()
        # 0.899/0.901 位于预定门槛两侧；其余11类各 logit=0。
        source[0, 5] = torch.log(torch.tensor(11 * 0.899 / (1 - 0.899)))
        source[1].zero_()
        source[1, 6] = torch.log(torch.tensor(11 * 0.901 / (1 - 0.901)))
        student = torch.zeros(4, 30, requires_grad=True)
        loss = base_mass_anchor(student, source, torch.tensor([True, True, True, False]))
        loss.backward()
        self.assertEqual(student.grad[[0, 2, 3]].count_nonzero().item(), 0)
        self.assertGreater(student.grad[1, 12:].norm().item(), 0)

    def test_reject_unauthorized_gt_and_invalid_masks_or_options(self):
        student = torch.zeros(3, 30, requires_grad=True)
        source = confident_source([5, 6, 7])
        for labels in (torch.tensor([-1, 0, 12]), torch.tensor([-1, 11, 12]),
                       torch.tensor([-1, 30, 12]), torch.tensor([-2, -1, 12]),
                       torch.tensor([-1.0, -1.0, 12.0])):
            with self.subTest(labels=labels.tolist()), self.assertRaises(ValueError):
                base_mass_anchor(student, source, support_target=labels)
        for kwargs in ({"common_base_ids": (0, 5)}, {"common_base_ids": (5, 5)},
                       {"common_base_ids": ()}, {"confidence_threshold": 1.1},
                       {"weight": -1}, {"weight": float("nan")},
                       {"source_prediction_mask": torch.ones(3)},
                       {"source_prediction_mask": torch.ones(4, dtype=torch.bool)}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                base_mass_anchor(student, source, **kwargs)
        with self.assertRaises(ValueError):
            base_mass_anchor(student[:, :12], source)
        with self.assertRaises(ValueError):
            base_mass_anchor(student, source[:2])
        with self.assertRaises(ValueError):
            base_mass_anchor(student, torch.full((3, 12), float("nan")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
