#!/usr/bin/env python3
"""Selected actual last-linear inputs from one caller-owned complete source pass.

No model forward, labels, storage, prototype reconstruction, or parameter edits.
The runner owns scene RNG/state checks and all-fragment/original-point coverage.
"""
import contextlib
from dataclasses import dataclass, field
from numbers import Integral
import numpy as np
import torch

ATOL, RTOL = 1e-5, 1e-5


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


class ParityError(RuntimeError):
    pass


@dataclass
class Captured:
    local_rows: object
    token_count: int
    selected_count: int
    base_hidden: object = None
    novel_hidden: object = None
    source_logits: object = None
    calls: dict = field(default_factory=lambda: dict(base=0, novel=0, model=0))
    _owner: object = field(default=None, repr=False)
    _complete: bool = field(default=False, repr=False)

    @property
    def N(self):
        return self.token_count

    @property
    def M(self):
        return self.selected_count

    @property
    def rowids(self):
        return self.local_rows


class LastLayerCapture:
    def __init__(self, model):
        self.model = model
        self._owner = object()
        self._active = False
        self.last_parity = None
        self._contract()

    def _contract(self):
        require(not any(m.training for m in self.model.modules()), 'model must be eval')
        require(not any(p.requires_grad for p in self.model.parameters()), 'model parameters must be frozen')
        for name in ('classifier', 'classifier_n'):
            head = getattr(self.model, name)
            require(len(head) == 5 and isinstance(head[4], torch.nn.Linear)
                    and head[4].in_features == 256 and head[4].out_features == 1
                    and head[4].bias is None and head[4].weight.dtype == torch.float32,
                    'expected frozen float32 head[4] Linear(256,1,bias=False)')

    @staticmethod
    def _selected(value, record, shape):
        require(isinstance(value, torch.Tensor) and value.dtype == torch.float32
                and tuple(value.shape) == shape, 'actual hidden/logit shape or dtype mismatch')
        ids = torch.as_tensor(record.local_rows.copy(), dtype=torch.long, device=value.device)
        selected = value.index_select(0, ids).detach().clone()
        require(bool(torch.isfinite(selected).all()), 'nonfinite selected hidden/logits')
        return selected

    @contextlib.contextmanager
    def capture(self, local_rows, *, token_count):
        """Hook selected rows only; even an empty selection requires all three calls."""
        require(not self._active, 'nested capture forbidden')
        self._contract()
        require(isinstance(token_count, Integral) and not isinstance(token_count, (bool, np.bool_))
                and token_count > 0, 'positive integer token_count required')
        rows = np.asarray(local_rows)
        require(rows.dtype == np.int64 and rows.ndim == 1 and len(np.unique(rows)) == len(rows)
                and np.all((rows >= 0) & (rows < token_count)), 'unique in-range int64 local_rows required')
        rows = rows.copy()
        rows.setflags(write=False)
        rec = Captured(rows, int(token_count), len(rows), _owner=self._owner)
        handles = []
        self._active = True
        def counted(name, callback):
            def hook(*args):
                rec.calls[name] += 1
                require(rec.calls[name] == 1, name + ' hook called more than once')
                callback(*args)
            return hook
        def base_hook(module, inputs):
            require(len(inputs) == 1 and isinstance(inputs[0], torch.Tensor)
                    and tuple(inputs[0].shape) == (rec.N * 12, 256), 'base full-fragment input shape')
            viewed = inputs[0].view(rec.N, 12, 256)
            rec.base_hidden = self._selected(viewed, rec, (rec.N, 12, 256))
        def novel_hook(module, inputs):
            require(len(inputs) == 1 and isinstance(inputs[0], torch.Tensor)
                    and tuple(inputs[0].shape) == (rec.N * 46, 256), 'novel full-fragment input shape')
            viewed = inputs[0].view(rec.N, 46, 256)[:, 1:, :]  # Drop background before selecting/cloning.
            rec.novel_hidden = self._selected(viewed, rec, (rec.N, 45, 256))
        def model_hook(module, inputs, output):
            require(isinstance(output, dict) and 'seg_logits' in output, 'source seg_logits missing')
            rec.source_logits = self._selected(output['seg_logits'], rec, (rec.N, 57))
        try:
            handles.append(self.model.classifier[4].register_forward_pre_hook(counted('base', base_hook)))
            handles.append(self.model.classifier_n[4].register_forward_pre_hook(counted('novel', novel_hook)))
            handles.append(self.model.register_forward_hook(counted('model', model_hook)))
            with torch.no_grad():
                yield rec
            require(all(v == 1 for v in rec.calls.values()), 'source capture incomplete')
            require(rec.base_hidden.shape == (rec.M, 12, 256) and rec.novel_hidden.shape == (rec.M, 45, 256)
                    and rec.source_logits.shape == (rec.M, 57), 'selected capture incomplete')
            rec._complete = True
        finally:
            for handle in handles:
                handle.remove()
            self._active = False

    @torch.no_grad()
    def replay(self, rec):
        """Return selected logits and hard-gated parity; never call the full model."""
        require(isinstance(rec, Captured) and rec._owner is self._owner and rec._complete
                and not self._active and all(v == 1 for v in rec.calls.values()), 'record not complete/owned')
        self._contract()
        base = self.model.classifier[4](rec.base_hidden.reshape(rec.M * 12, 256)).reshape(rec.M, 12)
        novel = self.model.classifier_n[4](rec.novel_hidden.reshape(rec.M * 45, 256)).reshape(rec.M, 45)
        logits = torch.cat((base, novel), dim=1)
        expected = rec.source_logits
        require(logits.dtype == expected.dtype == torch.float32 and logits.shape == expected.shape == (rec.M, 57)
                and bool(torch.isfinite(logits).all()) and bool(torch.isfinite(expected).all()), 'replay finite/layout')
        error = (logits - expected).abs()
        close = bool((error <= ATOL + RTOL * expected.abs()).all())
        argmax_diff = int((logits.argmax(1) != expected.argmax(1)).sum()) if rec.M else 0
        softmax_error = (torch.softmax(logits, -1) - torch.softmax(expected, -1)).abs()
        softmax_maxabs = float(softmax_error.max()) if rec.M else 0.0
        parity = dict(maxabs=float(error.max()) if rec.M else 0.0,
                      argmaxdiff=argmax_diff, softmaxmaxabs=softmax_maxabs,
                      elementwise_close=close, atol=ATOL, rtol=RTOL, softmax_atol=ATOL, selected_rows=rec.M,
                      finite=True, calls=dict(rec.calls), passed=close and argmax_diff == 0 and softmax_maxabs <= ATOL)
        self.last_parity = parity
        if not parity['passed']:
            raise ParityError('selected last-linear replay failed: ' + str(parity))
        return dict(logits=logits, parity=parity)
