#!/usr/bin/env python3
"""Opt-in FP64 grouped readout for the locked V2 worker; CPU remains default."""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


V2_SHA = 'c14d0871de91efaa516d785a77f5b0012d2e881351f3df61f8d4f2562a48ad08'
ENTRY = Path(__file__).resolve()
GROUP_HEADS = 8


def load_v2():
    path = ENTRY.with_name('query_multihead_aligned_fedavg.py')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != V2_SHA:
        raise RuntimeError('unexpected frozen V2 worker')
    spec = importlib.util.spec_from_file_location('hcis_fedavg_accel_v2', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    exec(compile(raw, str(path), 'exec'), mod.__dict__)
    return mod


V2 = load_v2()
A, M, C, B, need = V2.A, V2.M, V2.C, V2.B, V2.need


@dataclass(frozen=True)
class Arm:
    index: int
    name: str
    w: np.ndarray
    mix: object = None


def arms_for(readouts):
    axes = {name: i for i, name in enumerate(readouts.branches)}
    pure = {'e4__' + name: w for name, w in readouts.e4.items()}
    mixed = {'e2__' + name: spec for name, spec in readouts.e2.items()}
    for name, spec in readouts.extra.items():
        if name.startswith(A.SPECTRAL):
            pure[name] = spec[0]
        else:
            mixed[name] = spec
    need(readouts.branches[0] == 'source_p0' and len(axes) == len(readouts.branches)
         and set(pure).isdisjoint(mixed) and set(axes) == {'source_p0', *pure, *mixed}, 'changed V2 branch axis')
    return ([Arm(axes[k], k, w) for k, w in pure.items()],
            [Arm(axes[k], k, spec[0], spec) for k, spec in mixed.items() if spec[-1] != 0.])


def reference_head(base, raw, p0, arm, block):
    # Keep the matrix worker on the generic aligned path even for one SC200 pure head.
    if arm.mix is None:
        k = arm.w.shape[1]
        noop = (arm.w, np.zeros(k), np.ones(k, dtype=bool), 1., 0.)
        view = M.ExtendedReadouts({}, {'selected': arm.w}, {}, {'unused_zero_alpha': noop})
    else:
        view = M.ExtendedReadouts({}, {}, {}, {'selected': arm.mix})
    return base(raw, p0, view, block=block)[1]


class GroupedFP64:
    def __init__(self, torch, device, readouts):
        self.t, self.device, self.readouts = torch, device, readouts
        pure, mixed = arms_for(readouts)
        self.has_pure = bool(pure)
        self.groups = []
        k = next(a.w.shape[1] for a in pure + mixed)
        self.k = k
        for kind in (pure, mixed):
            for start in range(0, len(kind), GROUP_HEADS):
                heads = kind[start:start + GROUP_HEADS]
                need(all(a.w.shape == (C.D, k) and a.w.dtype == np.dtype('<f8') for a in heads), 'FP64 W required')
                matrix = self.tensor(np.ascontiguousarray(np.concatenate([a.w for a in heads], axis=1)))
                bounds = self.tensor(np.asarray([np.abs(a.w).sum(axis=0).max() for a in heads], dtype=np.float64))
                if heads[0].mix is not None:
                    bias, mask, temp, alpha = (np.asarray(v) for v in zip(*(a.mix[1:] for a in heads)))
                    params = (self.tensor(bias), self.tensor(mask), self.tensor(temp).reshape(1, -1, 1),
                              self.tensor(alpha).reshape(1, -1, 1), self.tensor(np.abs(bias).max(axis=1)))
                else:
                    params = None
                self.groups.append((heads, matrix, bounds, params))

    def tensor(self, value):
        return self.t.from_numpy(value).to(self.device)

    def block(self, raw, source, base, original_block):
        t = self.t
        x, p = raw.astype(np.float64), source.astype(np.float64)
        mass = p.sum(axis=1, keepdims=True)
        need(np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all() and np.allclose(mass, 1., atol=1e-5, rtol=0),
             'invalid source probabilities')
        src = p.argmax(1).astype(np.uint8)
        p /= mass
        finite = np.isfinite(x).all(1)
        need(not self.has_pure or finite.all(), 'pure E4 cannot score a nonfinite point')
        good = finite & np.any(x != 0., axis=1)
        if not finite.all():
            x[~finite] = 0.
        x_dev, p_dev = self.tensor(x), self.tensor(p)
        max_x = x_dev.abs().amax(dim=1, keepdim=True)
        labels = np.broadcast_to(src, (len(self.readouts.branches), len(src))).copy()
        ambiguous_heads = ambiguous_rows = 0
        for heads, matrix, weights_bound, params in self.groups:
            z = (x_dev @ matrix).view(len(x), len(heads), self.k)
            scale = max_x * weights_bound
            if params is not None:
                bias, mask, temp, alpha, bias_bound = params
                z.add_(bias)
                scale += bias_bound
            need(bool(t.isfinite(z).all().item()), 'nonfinite accelerated FP64 affine scores')
            # Conservative roundoff heuristic. The independent room gate still checks labels.
            tol = scale.clamp_min_(1.) * (64 * C.D * np.finfo(np.float64).eps)
            if params is not None:
                z.masked_fill_(~mask, -float('inf'))
                z.sub_(z.amax(dim=-1, keepdim=True)).div_(temp).exp_()
                z.div_(z.sum(dim=-1, keepdim=True))
                z.mul_(alpha).add_(p_dev[:, None, :] * (1. - alpha))
                tol = 1e-12 + tol * (4. * alpha.squeeze(-1) / temp.squeeze(-1))
            pair, indices = t.topk(z, 2, dim=-1)
            margin = pair[:, :, 0] - pair[:, :, 1]
            close = ((margin <= tol) | ~t.isfinite(margin) | ~t.isfinite(tol)).cpu().numpy()
            guess = indices[:, :, 0].to(dtype=t.uint8).cpu().numpy()
            close[~good, :] = False
            guess[~good, :] = 0 if params is None else src[~good, None]
            for j, h in enumerate(heads):
                mask_rows = close[:, j]
                if mask_rows.any():
                    # Score the same whole input block to preserve the old BLAS matrix shape.
                    ref = reference_head(base, raw, source, h, original_block)
                    guess[mask_rows, j] = ref[mask_rows]
                    ambiguous_heads += 1
                    ambiguous_rows += int(mask_rows.sum())
                labels[h.index] = guess[:, j]
            del z, scale, tol, pair, indices, margin, close, guess
        return labels, (len(self.groups), ambiguous_heads, ambiguous_rows)

    def score(self, raw, p0, base, block=C.BLOCK, gate=None):
        n = len(raw)
        need(raw.shape == (n, C.D) and p0.shape == (n, self.k) and n > 0 and 0 < block <= C.BLOCK
             and raw.dtype == p0.dtype == np.dtype('<f4'), 'wrong aligned block inputs')
        out = np.empty((len(self.readouts.branches), n), np.uint8)
        groups = heads = rows = 0
        for start in range(0, n, block):
            span = slice(start, start + block)
            got, (g, h, r) = self.block(raw[span], p0[span], base, block)
            if gate is not None:
                want = gate(raw[span], p0[span])
                mismatches = int(np.count_nonzero(got != want))
                need(mismatches == 0, f'same-input CPU room gate failed: {mismatches} differing labels in one block')
            out[:, span] = got
            groups += g; heads += h; rows += r
        return out, dict(grouped_gemms=groups, cpu_reference_head_blocks=heads, cpu_replaced_labels=rows)


def gate_rooms(rows, ds):
    picked = {}
    for row in rows:
        scene = row['scene']
        parent = scene[:9] if ds == 'sc200' else scene
        picked.setdefault(parent, scene)
        if len(picked) == 3:
            break
    need(len(picked) == 3, 'need three distinct physical rooms for the same-input gate')
    return tuple(picked.values())


@contextmanager
def accel_hooks():
    old_score, old_write, old_prepare = A.score_aligned, M.write_set, B.prepare
    engine = active = stats = None
    gates = ()
    checked, totals = {}, {}

    def prepare(args, name, row):
        scope, *rest = old_prepare(args, name, row)
        if args.out is not None:
            scope.assets[ENTRY] = digest = C.file_sha(ENTRY)
            scope.readouts.asset_sha256[str(ENTRY)] = digest
        return scope, *rest

    def score(base, raw, p0, readouts, block=C.BLOCK):
        nonlocal engine, stats
        need(active is not None and stats is None and isinstance(readouts, A.AlignedReadouts)
             and readouts.branches[-len(V2.BRANCHES):] == V2.BRANCHES, 'accelerator only accepts one complete V2 scene')
        import torch
        if engine is None:
            need(torch.cuda.device_count() == 1 and torch.cuda.current_device() == 0, 'one launcher CUDA device required')
            engine = GroupedFP64(torch, 'cuda:0', readouts)
        need(engine.readouts is readouts and block == C.BLOCK, 'acceleration input scope or reference block changed')
        same_input = active in gates
        compare = (lambda x, p: old_score(base, x, p, readouts, block)) if same_input else None
        with torch.no_grad():
            out, stats = engine.score(raw, p0, base, block, compare)
        if same_input:
            checked[active] = dict(points=len(raw), labels=int(out.size), disagreements=0)
            print(f'FP64 gate passed: {active}, {out.size} labels match CPU', flush=True)
        return out

    def write(out, scope, rows, infer, final_meta):
        nonlocal gates
        gates = gate_rooms(rows, scope.ds)

        def tracked(row):
            nonlocal active, stats
            active = row['scene']
            stats = None
            result, report = infer(row)
            need(stats is not None, 'accelerated scorer was not used')
            for k, v in stats.items():
                totals[k] = totals.get(k, 0) + v
            report['readout_accel'] = dict(stats, cpu_gate=active in checked)
            active = None
            return result, report

        def sealed_meta():
            need(tuple(checked) == gates, 'no seal without three exact same-input CPU room checks')
            meta = final_meta()
            meta['runtime'] = dict(meta['runtime'], readout_device='CUDA FP64 grouped; CPU reference fallback')
            return dict(meta, readout_acceleration=dict(
                backend='cuda-fp64', v2_core_sha256=V2_SHA, entry_sha256=C.file_sha(ENTRY),
                original_block=C.BLOCK, heads_per_group=GROUP_HEADS, same_input_cpu_room_gate=checked,
                near_tie_policy='conservative margin heuristic; legacy whole-block per-head recompute',
                arbitrary_bitwise_equivalence_claimed=False, **totals))

        return old_write(out, scope, rows, tracked, sealed_meta)

    try:
        A.score_aligned, M.write_set, B.prepare = score, write, prepare
        yield
    finally:
        A.score_aligned, M.write_set, B.prepare = old_score, old_write, old_prepare


def self_test():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    torch.set_num_threads(1)
    rng = np.random.default_rng(702)
    base = M.representative_predictions
    reports = []
    with B.blueprint_names(), torch.no_grad():
        for k, n in ((57, 613), (30, 521)):
            def weight():
                return rng.normal(0., .1, (C.D, k)).astype(np.float64)
            def mixed(i):
                return weight(), rng.normal(0., .1, k), np.arange(k) % (i % 4 + 2) != 0, .3 + i / 100., (i % 5) / 4.

            e2 = {str(i): mixed(i) for i in range(23 if k == 57 else 22)}
            e4 = {str(i): weight() for i in range(12)}
            e4['tied'] = e4.pop('0')
            e4['tied'].fill(0.)
            e4['tied'][0, :2] = 1.
            extra = {name: (weight(), np.zeros(k), np.ones(k, dtype=bool), 1., 1.) if name.startswith(A.SPECTRAL)
                     else mixed(i + 1) for i, name in enumerate((*B.EXTRAS, *V2.BRANCHES))}
            pack = A.AlignedReadouts(e2, e4, {}, extra, A.ordered_branch_sha256(extra), None)
            engine = GroupedFP64(torch, 'cpu', pack)
            raw = rng.standard_normal((n, C.D)).astype(np.float32)
            raw[0] = 0
            raw[1, 0] = 1
            p0 = rng.dirichlet(np.ones(k), n).astype(np.float32)
            reference = lambda x, p: A.score_aligned(base, x, p, pack, 257)
            start = time.perf_counter()
            want = reference(raw, p0)
            reference_seconds = time.perf_counter() - start
            start = time.perf_counter()
            got, stats = engine.score(raw, p0, base, block=257)
            candidate_seconds = time.perf_counter() - start
            # Same-input comparisons exercise three differently sized, fabricated rooms.
            for stop in (71, 268, n):
                engine.score(raw[:stop], p0[:stop], base, block=257, gate=reference)
            need(np.array_equal(want, got) and got.dtype == np.uint8 and got.flags.c_contiguous
                 and stats['cpu_reference_head_blocks'] > 0, 'synthetic parity or near-tie fallback failed')
            for invalid in ('feature', 'p0', 'gate'):
                x, p = raw.copy(), p0.copy()
                if invalid == 'feature':
                    x[0, 0] = np.nan
                if invalid == 'p0':
                    p[0] = .25
                bad_gate = (lambda a, b: (reference(a, b) + 1) % k) if invalid == 'gate' else None
                try:
                    engine.score(x, p, base, block=257, gate=bad_gate)
                except RuntimeError as err:
                    need({'feature': 'nonfinite point', 'p0': 'invalid source', 'gate': 'gate failed'}[invalid]
                         in str(err), 'unexpected synthetic failure')
                else:
                    raise RuntimeError('invalid synthetic case was accepted: ' + invalid)
            reports.append(dict(classes=k, arms=len(pack.branches), points=n, exact_labels=int(got.size),
                                synthetic_same_input_rooms=3, reference_seconds=reference_seconds,
                                candidate_seconds=candidate_seconds, **stats))
    need(gate_rooms([{'scene': s} for s in ('scene0011_00', 'scene0011_01', 'scene0012_00', 'scene0013_00')],
                    'sc200') == ('scene0011_00', 'scene0012_00', 'scene0013_00'), 'physical room gate did not deduplicate')
    print(json.dumps(dict(mode='synthetic Torch CPU only', gpu_tested=False, query_accessed=False, cases=reports)))


def main(argv=None):
    need(sys.flags.isolated and sys.dont_write_bytecode, 'invoke with Python -I -B')
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--readout-backend', choices=('reference', 'cuda-fp64'), default='reference')
    parser.add_argument('--self-test', action='store_true')
    args, rest = parser.parse_known_args(argv)
    if args.self_test:
        if rest or args.readout_backend != 'reference':
            parser.error('--self-test is an independent CPU-only mode')
        return self_test()
    if '--help' in rest or '-h' in rest:
        print('Additional options: --readout-backend {reference,cuda-fp64}; --self-test (CPU only).')
    if args.readout_backend == 'reference':
        return V2.main(rest)
    with accel_hooks():
        V2.main(rest)


if __name__ == '__main__':
    main()
