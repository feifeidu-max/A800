#!/usr/bin/env python3
"""CPU-only N8 contract tests. Fake Flash is not a GPU parity claim or fallback."""
import copy
import importlib.util
from pathlib import Path
import sys
import time
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("n8_adapter", Path(__file__).with_name("adapter.py"))
p = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = p
spec.loader.exec_module(p)
torch.set_num_threads(4)


class Point:
    def __init__(self, **values):
        self.__dict__.update(values)


class PointSequential(nn.Sequential):
    def forward(self, value):
        for module in self:
            if isinstance(value, Point):
                value.feat = module(value.feat)
            else:
                value = module(value)
        return value


class FakeFlash:
    """Small deterministic CPU oracle; asserts the real kernel call contracts."""
    def __init__(self):
        self.calls = []
        self.perturb = False

    def cross(self, q, k, v, scale):
        score = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) * scale
        out = torch.einsum("bhqk,bkhd->bqhd", score.softmax(-1), v.float()).half()
        return out + .125 if self.perturb else out

    def flash_attn_varlen_qkvpacked_func(self, qkv, cu_seqlens, max_seqlen,
                                       dropout_p=0, softmax_scale=None, causal=False):
        assert qkv.dtype == torch.float16 and tuple(qkv.shape[1:]) == (3, 4, 64)
        assert cu_seqlens.dtype == torch.int32 and max_seqlen == 1024
        assert dropout_p == 0 and softmax_scale == 1/8 and causal is False
        self.calls.append(("varlen", tuple(qkv.shape), cu_seqlens.tolist()))
        pieces = []
        for start, stop in zip(cu_seqlens[:-1], cu_seqlens[1:]):
            part = qkv[int(start):int(stop)]
            pieces.append(self.cross(part[None, :, 0], part[None, :, 1],
                                     part[None, :, 2], softmax_scale)[0])
        return torch.cat(pieces)

    def flash_attn_func(self, q, k, v, dropout_p=0, softmax_scale=None, causal=False):
        assert q.dtype == k.dtype == v.dtype == torch.float16
        assert q.shape[1:] == (1, 4, 64) and k.shape == v.shape
        assert tuple(k.shape[2:]) == (4, 64) and 1 <= k.shape[1] <= 64
        assert dropout_p == 0 and softmax_scale == 1/8 and causal is False
        self.calls.append(("cross", tuple(q.shape), tuple(k.shape)))
        return self.cross(q, k, v, softmax_scale)


class FakeAttention(nn.Module):
    def __init__(self, flash):
        super().__init__()
        self.channels, self.num_heads, self.patch_size, self.order_index = 256, 4, 1024, 1
        self.enable_flash, self.enable_rpe = True, False
        self.upcast_attention = self.upcast_softmax = False
        self.scale, self.attn_drop = 1/8, 0
        self.qkv = nn.Linear(256, 768)
        self.proj = nn.Linear(256, 256)
        self.proj_drop = nn.Dropout(0)
        self.flash = flash
        self.qkv_calls = 0
        self.padding_calls = 0

    def get_padding_and_inverse(self, point):
        self.padding_calls += 1
        if not hasattr(point, "pad"):
            n, k = point.feat.shape[0], self.patch_size
            padded = ((n+k-1)//k)*k if n > k else n
            pad = torch.arange(padded)
            if n != padded:
                tail = n % k
                pad[padded-k+tail:padded] = pad[padded-2*k+tail:padded-k].clone()
            point.pad, point.unpad = pad, torch.arange(n)
            point.cu = torch.tensor(list(range(0, padded, k)) + [padded], dtype=torch.int32)
        return point.pad, point.unpad, point.cu

    def forward(self, point):
        pad, unpad, cu = self.get_padding_and_inverse(point)
        order = point.serialized_order[self.order_index][pad]
        inverse = unpad[point.serialized_inverse[self.order_index]]
        self.qkv_calls += 1
        qkv = self.qkv(point.feat)[order]
        feat = self.flash.flash_attn_varlen_qkvpacked_func(
            qkv.half().reshape(-1, 3, 4, 64), cu, max_seqlen=self.patch_size,
            dropout_p=self.attn_drop if self.training else 0, softmax_scale=self.scale).reshape(-1, 256)
        feat = feat.to(qkv.dtype)[inverse]
        point.feat = self.proj_drop(self.proj(feat))
        return point


class FakeBlock(nn.Module):
    def __init__(self, flash):
        super().__init__()
        self.pre_norm = True
        self.cpe = PointSequential(nn.Linear(256, 256), nn.LayerNorm(256))
        self.norm1 = PointSequential(nn.LayerNorm(256))
        self.attn = FakeAttention(flash)
        self.norm2 = PointSequential(nn.LayerNorm(256))
        self.mlp = PointSequential(nn.Linear(256, 1024), nn.GELU(), nn.Dropout(0),
                                   nn.Linear(1024, 256), nn.Dropout(0))
        self.drop_path = PointSequential(nn.Identity())

    def forward(self, point):
        shortcut = point.feat
        point = self.cpe(point)
        point.feat = shortcut + point.feat
        shortcut = point.feat
        point = self.norm1(point)
        point = self.drop_path(self.attn(point))
        point.feat = shortcut + point.feat
        shortcut = point.feat
        point = self.norm2(point)
        point = self.drop_path(self.mlp(point))
        point.feat = shortcut + point.feat
        return point


class FakeModel(nn.Module):
    def __init__(self, flash):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.dec = nn.Module()
        self.backbone.dec.dec0 = nn.Module()
        self.backbone.dec.dec0.block1 = FakeBlock(flash)
        self.num_base, self.num_novel = 12, 45
        self.base_proto = nn.Parameter(torch.randn(12, 256))
        self.novel_proto = nn.Parameter(torch.randn(45, 256))
        self.classifier = nn.Sequential(nn.Linear(256, 256, bias=False), nn.ReLU(inplace=True),
                                        nn.Linear(256, 256, bias=False), nn.ReLU(inplace=True),
                                        nn.Linear(256, 1, bias=False))
        self.classifier_n = copy.deepcopy(self.classifier)
        self.forward_calls = 0
        self.duplicate_qkv = False

    def orthogonal_decompose(self, feats, bases_b, bases_n):
        q = feats.to(torch.float)
        s1 = F.normalize(bases_b.to(torch.float), p=2, dim=-1)
        proj1 = torch.matmul(q, s1.t())
        base = proj1.unsqueeze(2) * s1.unsqueeze(0)
        bg = q.unsqueeze(1) - base.sum(1, keepdim=True)
        s2 = F.normalize(bases_n.to(torch.float), p=2, dim=-1)
        proj2 = torch.matmul(bg.squeeze(1), s2.t())
        novel = proj2.unsqueeze(2) * s2.unsqueeze(0)
        return base, novel, bg - novel.sum(1, keepdim=True)

    def forward(self, point):
        self.forward_calls += 1
        block = self.backbone.dec.dec0.block1
        point = block(point)
        if self.duplicate_qkv:
            block.attn.qkv(point.feat)
        n, c = point.feat.shape
        base, novel, bg = self.orthogonal_decompose(point.feat, self.base_proto, self.novel_proto)
        preds_b = self.classifier(base.reshape(n*self.num_base, c)).view(n, self.num_base)
        feats_n = torch.cat([bg, novel], dim=1)
        preds_n = self.classifier_n(feats_n.reshape(n*(1+self.num_novel), c)).view(n, 1+self.num_novel)
        return {"seg_logits": torch.cat([preds_b, preds_n[:, 1:]], dim=1)}


def point_fixture(n):
    order = torch.arange(n-1, -1, -1)
    orders = torch.stack([torch.arange(n), order])
    return Point(feat=torch.randn(n, 256), coord=torch.randn(n, 3),
                 offset=torch.tensor([n]), serialized_order=orders,
                 serialized_inverse=orders.argsort(dim=1))


def neighbors_fixture(n, k):
    return ((np.arange(n)[:, None]+np.arange(k)[None, :]) % n).astype(np.int32)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261107)
        self.flash = FakeFlash()
        self.model = FakeModel(self.flash).eval()
        self.adapter = p.LastBlockAdapter(self.model, flash_backend=self.flash)

    def captured(self, n):
        point = point_fixture(n)
        with self.adapter.capture() as rec:
            official = self.model(point)["seg_logits"]
            self.assertGreater(rec.prefix_s, 0)
            self.assertLessEqual(rec.prefix_s, time.perf_counter()-rec.source_start_perf)
        return rec, point, official

    def assert_no_hooks(self):
        for module in self.model.modules():
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)

    def test_exact_source_replay_full_learned_head_and_one_qkv(self):
        before = {k: v.clone() for k, v in self.model.state_dict().items()}
        point = point_fixture(9)
        rng = torch.get_rng_state().clone()
        with self.adapter.capture() as rec:
            official = self.model(point)["seg_logits"]
        classifier_rows = []
        handle = self.model.classifier.register_forward_pre_hook(
            lambda m, args: classifier_rows.append(args[0].shape[0]))
        feat, logits, attention = self.adapter.replay(rec)
        handle.remove()
        self.assertTrue(torch.equal(official, logits))
        self.assertTrue(torch.equal(attention, rec.attention))
        self.assertTrue(torch.equal(feat, rec.feat))
        self.assertTrue(torch.equal(logits.argmax(1), official.argmax(1)))
        self.assertEqual(classifier_rows, [9*12])
        self.assertEqual(self.model.forward_calls, 1)
        self.assertEqual(self.model.backbone.dec.dec0.block1.attn.qkv_calls, 1)
        self.assertEqual(rec.calls, dict.fromkeys(p.HOOKS, 1))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for name, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)
        self.assert_no_hooks()

    def test_capture_detaches_clones_aliases_prefix_and_costs(self):
        rec, point, official = self.captured(5)
        self.assertIs(rec.record, rec)
        self.assertIs(rec.coords, rec.coord)
        self.assertIs(rec.source_attention, rec.attention)
        self.assertIs(rec.source_feat, rec.feat)
        self.assertIs(rec.source_logits, rec.logits)
        self.assertEqual(rec.qkv_calls, 1)
        self.assertGreater(rec.source_start_perf, 0)
        self.assertGreaterEqual(rec.prefix_s, 0)
        self.assertGreaterEqual(rec.capture_cost["prefix_timing_sync_s"], 0)
        self.assertGreater(rec.capture_cost["cloned_bytes"], 0)
        self.assertNotEqual(rec.feat.data_ptr(), point.feat.data_ptr())
        self.assertNotEqual(rec.logits.data_ptr(), official.data_ptr())
        self.assertFalse(rec.feat.requires_grad or rec.qkv.requires_grad)
        before = rec.feat.clone()
        point.feat.add_(10)
        point.coord.add_(10)
        self.assertTrue(torch.equal(rec.feat, before))
        self.adapter.replay(rec)
        for key in ("attention_s", "tail_s", "head_s", "total_s", "transfer_s"):
            self.assertGreaterEqual(self.adapter.last_cost[key], 0)

    def test_padded_tail_borrowing_retains_official_keys_and_inverse(self):
        # Avoid costly MLPs for this IO/Flash layout fixture only.
        self.model.classifier = nn.Linear(256, 1, bias=False).eval()
        self.model.classifier_n = nn.Linear(256, 1, bias=False).eval()
        rec, _, _ = self.captured(1025)
        self.assertEqual(rec.pad.numel(), 2048)
        self.assertEqual(rec.cu_seqlens.tolist(), [0, 1024, 2048])
        self.assertEqual(rec.pad.unique().numel(), 1025)
        self.assertEqual(rec.order[rec.inverse].tolist(), list(range(1025)))
        feat, logits, attention = self.adapter.replay(rec)
        self.assertTrue(torch.equal(attention, rec.source_attention))
        self.assertTrue(torch.equal(feat, rec.source_feat))
        self.assertTrue(torch.equal(logits, rec.source_logits))
        self.assertEqual(self.flash.calls[-1][1][0], 2048)

    def test_branch_matches_independent_neighbor_flash_tail_and_head(self):
        rec, _, _ = self.captured(7)
        neighbors = neighbors_fixture(7, 3)
        qkv = rec.qkv.reshape(7, 3, 4, 64)
        ids = torch.tensor(neighbors, dtype=torch.long)
        out = self.flash.flash_attn_func(qkv[:, 0].unsqueeze(1).half(),
            qkv[:, 1][ids].half(), qkv[:, 2][ids].half(), dropout_p=0,
            softmax_scale=1/8, causal=False).reshape(7, 256).to(rec.qkv.dtype)
        block = self.model.backbone.dec.dec0.block1
        with torch.no_grad():
            h = rec.shortcut + block.drop_path(block.attn.proj_drop(block.attn.proj(out)))
            expected_feat = h + block.drop_path(block.mlp(block.norm2(h)))
            expected = p.head_from_feat(self.model, expected_feat)
        rng = torch.get_rng_state().clone()
        got = self.adapter.branch(rec, neighbors)
        self.assertTrue(torch.equal(got, expected))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(self.model.forward_calls, 1)
        self.assertEqual(rec.qkv_calls, 1)
        self.assertEqual(tuple(got.shape), (7, 57))

    def test_fixed_512_chunks_small_k_and_singleton(self):
        self.model.classifier = nn.Linear(256, 1, bias=False).eval()
        self.model.classifier_n = nn.Linear(256, 1, bias=False).eval()
        rec, _, _ = self.captured(513)
        self.flash.calls.clear()
        logits = self.adapter.branch(rec, neighbors_fixture(513, 1))
        cross = [c for c in self.flash.calls if c[0] == "cross"]
        self.assertEqual([c[1][0] for c in cross], [512, 1])
        self.assertEqual(tuple(logits.shape), (513, 57))
        self.assertGreaterEqual(self.adapter.last_cost["transfer_s"], 0)
        rec, _, _ = self.captured(1)
        self.assertEqual(tuple(self.adapter.branch(rec, neighbors_fixture(1, 1)).shape), (1, 57))

    def test_invalid_neighbors_rejected_before_kernel(self):
        rec, _, _ = self.captured(4)
        valid = neighbors_fixture(4, 3)
        bad = [valid.astype(float), valid[:, :0], valid.copy(), valid.copy(), valid.copy(),
               np.zeros((4, 5), dtype=np.int32), valid[:3]]
        bad[2][0, 0] = 1
        bad[3][0, 1] = 0
        bad[4][0, 1] = 4
        for value in bad:
            count = len(self.flash.calls)
            with self.assertRaises(ValueError):
                self.adapter.branch(rec, value)
            self.assertEqual(len(self.flash.calls), count)

    def test_exact_gate_rejects_tiny_logit_tail_attention_and_kernel_drift(self):
        rec, _, _ = self.captured(4)
        for field in ("attention", "feat", "logits"):
            value = getattr(rec, field)
            saved = value.clone()
            value.view(-1)[0] = torch.nextafter(value.view(-1)[0], torch.tensor(float("inf")))
            with self.assertRaisesRegex(p.ParityError, "rtol=0 atol=0"):
                self.adapter.replay(rec)
            value.copy_(saved)
        self.flash.perturb = True
        with self.assertRaises(p.ParityError):
            self.adapter.replay(rec)
        self.assertIn("parity_s", self.adapter.last_cost)

    def test_capture_cleanup_on_error_duplicate_forward_and_nested_context(self):
        with self.assertRaisesRegex(RuntimeError, "fixture"):
            with self.adapter.capture():
                raise RuntimeError("fixture")
        self.assert_no_hooks()
        self.model.duplicate_qkv = True
        with self.assertRaisesRegex(ValueError, "qkv hook called more than once"):
            with self.adapter.capture():
                self.model(point_fixture(2))
        self.assert_no_hooks()
        self.model.duplicate_qkv = False
        with self.assertRaisesRegex(ValueError, "incomplete"):
            with self.adapter.capture():
                pass
        self.assert_no_hooks()
        with self.assertRaisesRegex(ValueError, "nested"):
            with self.adapter.capture():
                with self.adapter.capture():
                    pass
        self.assert_no_hooks()
        rec, _, _ = self.captured(2)
        with self.assertRaises(ValueError):
            p.LastBlockAdapter(self.model, flash_backend=self.flash).replay(rec)
        with self.assertRaises(ValueError):
            self.adapter.replay(p.Captured())

    def test_contract_and_production_path_have_no_cpu_fallback(self):
        self.model.train()
        with self.assertRaisesRegex(ValueError, "eval"):
            p.LastBlockAdapter(self.model, flash_backend=self.flash)
        self.model.eval()
        block = self.model.backbone.dec.dec0.block1
        block.attn.scale = .5
        with self.assertRaisesRegex(ValueError, "scale"):
            p.LastBlockAdapter(self.model, flash_backend=self.flash)
        block.attn.scale = 1/8
        production = p.LastBlockAdapter(self.model)
        with production.capture() as rec:
            self.model(point_fixture(2))
        with self.assertRaisesRegex(ValueError, "CUDA"):
            production.replay(rec)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            production.branch(rec, neighbors_fixture(2, 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
