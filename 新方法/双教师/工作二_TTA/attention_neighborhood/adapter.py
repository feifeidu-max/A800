#!/usr/bin/env python3
"""N8 last-block intervention. No model forward, neighbor search, or FP32 fallback.

Usage: adapter = LastBlockAdapter(model)
       with adapter.capture() as rec: official = model(batch)["seg_logits"]
       feat, logits, attention = adapter.replay(rec)  # exact parity or ParityError
       logits = adapter.branch(rec, neighbors)      # shared, self-first int[N,K]
CPU tests inject a fake Flash backend; production reuses the source module's backend.
"""
import contextlib
from dataclasses import dataclass, field
import sys
import time

import numpy as np
import torch

CHANNELS, HEADS, HEAD_DIM = 256, 4, 64
PATCH_SIZE, ORDER_INDEX, QUERY_CHUNK = 1024, 1, 512
SCALE = 1.0 / 8.0
HOOKS = ("norm1", "attn", "qkv", "proj", "block", "model")


def require(ok, message):
    if not ok:
        raise ValueError(message)


class ParityError(RuntimeError):
    """An engineering failure; the fixed zero tolerance must not be relaxed."""


@dataclass
class Captured:
    shortcut: object = None
    coord: object = None
    offset: object = None
    serialized_order: object = None
    serialized_inverse: object = None
    pad: object = None
    unpad: object = None
    cu_seqlens: object = None
    order: object = None
    inverse: object = None
    qkv: object = None
    attention: object = None
    feat: object = None
    logits: object = None
    order_index: int = ORDER_INDEX
    patch_size: int = PATCH_SIZE
    source_start_perf: float = 0.0
    prefix_s: float = 0.0
    calls: dict = field(default_factory=lambda: dict.fromkeys(HOOKS, 0))
    capture_cost: dict = field(default_factory=lambda: dict(
        hook_host_s=0.0, validation_s=0.0, clone_calls=0, cloned_bytes=0,
        timing="hook_host_s is host enqueue time; full source timing includes GPU copies"))
    _owner: object = field(default=None, repr=False)
    _complete: bool = field(default=False, repr=False)

    @property
    def record(self):
        return self

    @property
    def coords(self):
        return self.coord

    @property
    def source_attention(self):
        return self.attention

    @property
    def source_feat(self):
        return self.feat

    @property
    def source_logits(self):
        return self.logits

    @property
    def qkv_calls(self):
        return self.calls["qkv"]


def head_from_feat(model, feat):
    """Exact full-N eval head from RegisTrainSegmentor.forward; no backbone call."""
    n, c = feat.shape
    base, novel, bg = model.orthogonal_decompose(
        feat, model.base_proto, model.novel_proto)
    preds_base = model.classifier(base.reshape(n * model.num_base, c)).view(
        n, model.num_base)
    feats_n = torch.cat([bg, novel], dim=1)
    preds_novel = model.classifier_n(
        feats_n.reshape(n * (1 + model.num_novel), c)).view(n, 1 + model.num_novel)
    return torch.cat([preds_base, preds_novel[:, 1:]], dim=1)


class LastBlockAdapter:
    def __init__(self, model, *, flash_backend=None):
        self.model = model
        self.block = model.backbone.dec.dec0.block1
        self._flash_backend = flash_backend
        self._owner = object()
        self._active = False
        self.last_cost = {}
        self._contract()

    def _contract(self):
        b, a = self.block, self.block.attn
        require(not any(m.training for m in self.model.modules()), "model must be eval")
        require(b.pre_norm is True, "last block must use pre_norm")
        require((a.channels, a.num_heads, a.patch_size, a.order_index) ==
                (CHANNELS, HEADS, PATCH_SIZE, ORDER_INDEX), "unexpected last-block dimensions")
        require(a.enable_flash and not a.enable_rpe and
                not a.upcast_attention and not a.upcast_softmax, "unexpected attention mode")
        require(a.scale == SCALE and a.attn_drop == 0 and a.proj_drop.p == 0,
                "fixed attention scale/dropout changed")
        require((self.model.num_base, self.model.num_novel) == (12, 45), "head must be 12+45")
        require(tuple(self.model.base_proto.shape) == (12, CHANNELS) and
                tuple(self.model.novel_proto.shape) == (45, CHANNELS), "prototype shape changed")

    def _backend(self, rec):
        if self._flash_backend is not None:
            backend = self._flash_backend
        else:
            require(rec.qkv.device.type == "cuda", "production Flash requires CUDA")
            source_module = sys.modules.get(type(self.block.attn).__module__)
            backend = getattr(source_module, "flash_attn", None)
        require(backend is not None and
                callable(getattr(backend, "flash_attn_varlen_qkvpacked_func", None)) and
                callable(getattr(backend, "flash_attn_func", None)), "source Flash backend unavailable")
        return backend

    @staticmethod
    def _copy(rec, value):
        require(isinstance(value, torch.Tensor), "capture requires Tensor fields")
        result = value.detach().clone()
        rec.capture_cost["clone_calls"] += 1
        rec.capture_cost["cloned_bytes"] += result.numel() * result.element_size()
        return result

    @contextlib.contextmanager
    def capture(self):
        """Capture exactly one caller-owned source forward, then remove every hook."""
        require(not self._active, "nested capture is forbidden")
        self._contract()
        rec = Captured(_owner=self._owner)
        handles = []
        self._active = True

        def counted(name, callback):
            def hook(*args):
                started = time.perf_counter()
                try:
                    rec.calls[name] += 1
                    require(rec.calls[name] == 1, name + " hook called more than once")
                    callback(*args)
                finally:
                    rec.capture_cost["hook_host_s"] += time.perf_counter() - started
            return hook

        def norm_hook(module, inputs):
            # First installed hook reached by the source; no capture clone precedes it.
            sync_start = time.perf_counter()
            synced = self._clock(inputs[0].feat.device)
            rec.prefix_s = synced - rec.source_start_perf
            rec.capture_cost["prefix_timing_sync_s"] = synced - sync_start
            rec.shortcut = self._copy(rec, inputs[0].feat)

        def attn_hook(module, inputs):
            point = inputs[0]
            # Reuse the official cached padding method; never reconstruct/deduplicate it.
            pad, unpad, cu_seqlens = module.get_padding_and_inverse(point)
            for name in ("coord", "offset", "serialized_order", "serialized_inverse"):
                setattr(rec, name, self._copy(rec, getattr(point, name)))
            rec.pad = self._copy(rec, pad)
            rec.unpad = self._copy(rec, unpad)
            rec.cu_seqlens = self._copy(rec, cu_seqlens)
            rec.order = rec.serialized_order[module.order_index][rec.pad]
            rec.inverse = rec.unpad[rec.serialized_inverse[module.order_index]]

        def qkv_hook(module, inputs, output):
            rec.qkv = self._copy(rec, output)

        def proj_hook(module, inputs):
            rec.attention = self._copy(rec, inputs[0])

        def block_hook(module, inputs, output):
            rec.feat = self._copy(rec, output.feat)

        def model_hook(module, inputs, output):
            require(isinstance(output, dict) and "seg_logits" in output, "missing source seg_logits")
            rec.logits = self._copy(rec, output["seg_logits"])

        try:
            handles.append(self.block.norm1.register_forward_pre_hook(counted("norm1", norm_hook)))
            handles.append(self.block.attn.register_forward_pre_hook(counted("attn", attn_hook)))
            handles.append(self.block.attn.qkv.register_forward_hook(counted("qkv", qkv_hook)))
            handles.append(self.block.attn.proj.register_forward_pre_hook(counted("proj", proj_hook)))
            handles.append(self.block.register_forward_hook(counted("block", block_hook)))
            handles.append(self.model.register_forward_hook(counted("model", model_hook)))
            with torch.no_grad():
                rec.source_start_perf = self._clock(self.model.base_proto.device)
                yield rec
                started = time.perf_counter()
                self._validate_capture(rec)
                rec.capture_cost["validation_s"] = time.perf_counter() - started
                rec._complete = True
        finally:
            for handle in handles:
                handle.remove()
            self._active = False

    def _validate_capture(self, rec):
        require(all(rec.calls[name] == 1 for name in HOOKS), "incomplete source capture")
        n = rec.qkv.shape[0]
        require(n > 0 and tuple(rec.qkv.shape) == (n, 3 * CHANNELS), "invalid QKV shape")
        for name, shape in (("shortcut", (n, CHANNELS)), ("attention", (n, CHANNELS)),
                            ("feat", (n, CHANNELS)), ("logits", (n, 57)), ("coord", (n, 3))):
            value = getattr(rec, name)
            require(tuple(value.shape) == shape and value.device == rec.qkv.device and
                    value.is_floating_point() and bool(torch.isfinite(value).all()),
                    "invalid captured " + name)
        require(bool(torch.isfinite(rec.qkv).all()), "nonfinite captured QKV")
        require(all(getattr(rec, name).dtype == rec.qkv.dtype
                    for name in ("shortcut", "attention", "feat")), "captured feature dtype mismatch")
        require(tuple(rec.offset.shape) == (1,) and int(rec.offset[0]) == n,
                "only one nonempty fragment batch is supported")
        require(rec.serialized_order.ndim == 2 and rec.serialized_order.shape[0] > ORDER_INDEX and
                rec.serialized_order.shape[1] == n and
                rec.serialized_inverse.shape == rec.serialized_order.shape,
                "invalid serialized maps")
        p = rec.pad.numel()
        require(p >= n and rec.pad.ndim == rec.unpad.ndim == 1 and rec.unpad.numel() == n,
                "invalid padding shape")
        for name, upper in (("pad", n), ("unpad", p), ("order", n), ("inverse", p)):
            value = getattr(rec, name)
            require(value.dtype in (torch.int32, torch.int64) and int(value.min()) >= 0 and
                    int(value.max()) < upper, "invalid " + name)
        cu = rec.cu_seqlens
        require(cu.dtype == torch.int32 and cu.ndim == 1 and cu.numel() >= 2 and
                int(cu[0]) == 0 and int(cu[-1]) == p and
                bool(((cu[1:] - cu[:-1] > 0) & (cu[1:] - cu[:-1] <= PATCH_SIZE)).all()),
                "invalid cu_seqlens")
        original = torch.arange(n, device=rec.qkv.device)
        require(torch.equal(rec.order[rec.inverse], original), "order/inverse do not restore token identity")

    def _record(self, rec):
        require(isinstance(rec, Captured) and rec._owner is self._owner and rec._complete,
                "record is incomplete or belongs to another adapter")
        require(not self._active, "finish the source capture before replay/branch")
        self._contract()
        self.last_cost = {}

    @staticmethod
    def _clock(device):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    def _tail_head(self, rec, attention, started, attention_end, transfer_s):
        block = self.block
        projected = block.attn.proj_drop(block.attn.proj(attention))
        h = rec.shortcut + block.drop_path(projected)
        feat = h + block.drop_path(block.mlp(block.norm2(h)))
        tail_end = self._clock(rec.qkv.device)
        logits = head_from_feat(self.model, feat)
        head_end = self._clock(rec.qkv.device)
        self.last_cost = dict(attention_s=attention_end-started, tail_s=tail_end-attention_end,
                              head_s=head_end-tail_end, transfer_s=transfer_s, total_s=head_end-started)
        for name, value, shape in (("attention", attention, rec.attention.shape),
                                   ("feat", feat, rec.feat.shape), ("logits", logits, rec.logits.shape)):
            require(value.shape == shape and bool(torch.isfinite(value).all()), "nonfinite/invalid " + name)
        self.last_cost["validation_s"] = self._clock(rec.qkv.device) - head_end
        self.last_cost["total_s"] = self._clock(rec.qkv.device) - started
        return feat, logits, attention

    @staticmethod
    def _exact(name, actual, expected):
        if actual.dtype != expected.dtype or actual.shape != expected.shape or not torch.equal(actual, expected):
            maximum = float((actual.to(torch.float64) - expected.to(torch.float64)).abs().max())
            raise ParityError("source replay " + name + " mismatch; rtol=0 atol=0; max_abs=" + str(maximum))

    @torch.no_grad()
    def replay(self, rec):
        """Return (feat, logits, attention), enforcing exact same-path parity."""
        self._record(rec)
        backend = self._backend(rec)
        started = self._clock(rec.qkv.device)
        # Source snapshot lines 195-229: same advanced indexing, half cast, packed
        # layout, varlen kernel, dtype restoration, and original padded inverse.
        qkv = rec.qkv[rec.order]
        attention = backend.flash_attn_varlen_qkvpacked_func(
            qkv.half().reshape(-1, 3, HEADS, HEAD_DIM), rec.cu_seqlens,
            max_seqlen=rec.patch_size, dropout_p=0, softmax_scale=SCALE,
            causal=False).reshape(-1, CHANNELS)
        attention = attention.to(qkv.dtype)
        attention = attention[rec.inverse]
        attention_end = self._clock(rec.qkv.device)
        feat, logits, attention = self._tail_head(rec, attention, started, attention_end, 0.0)
        parity_start = self._clock(rec.qkv.device)
        try:
            for name, actual in (("attention", attention), ("feat", feat), ("logits", logits)):
                self._exact(name, actual, getattr(rec, name))
            require(torch.equal(logits.argmax(1), rec.logits.argmax(1)), "source replay argmax mismatch")
        finally:
            finished = self._clock(rec.qkv.device)
            self.last_cost["parity_s"] = finished - parity_start
            self.last_cost["total_s"] = finished - started
        return feat, logits, attention

    @torch.no_grad()
    def branch(self, rec, neighbors):
        """Return full-N learned logits; neighbors must be distinct and self-first.

        Neighbor selection/common K belongs to neighbors.py. All three scientific
        branches use this identical Flash path and fixed 512-query chunks.
        """
        self._record(rec)
        backend = self._backend(rec)
        started = self._clock(rec.qkv.device)
        n = rec.qkv.shape[0]
        require(isinstance(neighbors, np.ndarray) and neighbors.ndim == 2 and
                neighbors.shape[0] == n and neighbors.dtype.kind in "iu", "neighbors must be integer ndarray[N,K]")
        k = neighbors.shape[1]
        require(1 <= k <= min(64, n), "invalid common K")
        require(int(neighbors.min()) >= 0 and int(neighbors.max()) < n, "neighbor index out of range")
        require(np.array_equal(neighbors[:, 0], np.arange(n)), "neighbors must be self-first")
        require(k == 1 or bool((np.diff(np.sort(neighbors, axis=1), axis=1) > 0).all()),
                "duplicate neighbors")
        transfer_start = self._clock(rec.qkv.device)
        indices = torch.tensor(neighbors, dtype=torch.long, device=rec.qkv.device)
        transfer_s = self._clock(rec.qkv.device) - transfer_start
        qkv = rec.qkv.reshape(n, 3, HEADS, HEAD_DIM)
        attention = torch.empty((n, CHANNELS), device=rec.qkv.device, dtype=rec.qkv.dtype)
        for start in range(0, n, QUERY_CHUNK):
            stop = min(start + QUERY_CHUNK, n)
            ids = indices[start:stop]
            q = qkv[start:stop, 0].unsqueeze(1).half()
            key = qkv[:, 1][ids].half()
            value = qkv[:, 2][ids].half()
            out = backend.flash_attn_func(q, key, value, dropout_p=0,
                                         softmax_scale=SCALE, causal=False)
            attention[start:stop] = out.reshape(stop-start, CHANNELS).to(rec.qkv.dtype)
        attention_end = self._clock(rec.qkv.device)
        _, logits, _ = self._tail_head(rec, attention, started, attention_end, transfer_s)
        return logits
