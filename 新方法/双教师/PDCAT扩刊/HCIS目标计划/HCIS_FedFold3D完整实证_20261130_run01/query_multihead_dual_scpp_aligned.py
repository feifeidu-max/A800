#!/usr/bin/env python3
"""Aligned query entry for the five not-yet-run dual-teacher ScanNet++ scopes.

The CLI and launcher checks are those of query_multihead_dual_scpp.py. The
merged extra pack keeps the existing NPZ schema and adds a metadata
branch_order_sha256: SHA-256 of the compact ASCII JSON ordered name list,
without a trailing newline. The externally pinned NPZ SHA-256 is still required.
"""
from argparse import Namespace
from contextlib import contextmanager
from dataclasses import dataclass
import importlib.util
import io
import json
from pathlib import Path
import re
import sys
from typing import Optional
import zipfile

import numpy as np


DUAL_SHA = 'f88b4d59e5b53586f6459f3b1ed697465d2ef5089f53583329e215a75e657855'


def load_dual_worker():
    from hashlib import sha256

    path = Path(__file__).resolve().with_name('query_multihead_dual_scpp.py')
    data = path.read_bytes()
    if sha256(data).hexdigest() != DUAL_SHA:
        raise RuntimeError('unexpected frozen dual ScanNet++ worker')
    spec = importlib.util.spec_from_file_location('hcis_aligned_dual_scpp_base', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    exec(compile(data, str(path), 'exec'), mod.__dict__)
    return mod


DUAL = load_dual_worker()
M, C = DUAL.M, DUAL.C
need = C.need
SCHEMA = 'hcis_fedfold_extra_readouts_v1'
MEMBERS = {'schema', 'metadata', 'name', 'W', 'bias', 'class_valid', 'temperature', 'alpha'}
MAX_BYTES, MAX_BRANCHES = 32 * 1024**2, 128
SPECTRAL, LOSO = 'e4__spectral__', 'e2__loso__'
E3 = tuple(f'e3__batch_{b:02d}' for b in range(1, 11)) + tuple(
    f'e3__{phase}_{pct}' for pct in (10, 20, 40) for phase in ('withdraw', 'rejoin'))
SITE_E5 = tuple(f'e5__site__{case}__{method}' for case in (
    'clean', *(f'{mode}__p{pct}' for mode in ('semantic_near', 'uniform_label') for pct in (10, 20, 30, 40)))
    for method in ('raw_sgca', 'median_psd', 'trimmed_psd', 'loso_ce_mad'))
NAMED_EXTRA = re.compile(r'(?:e3__|e5__site__|e4__spectral__|e2__loso__)[A-Za-z0-9_.-]{1,144}')
BRANCH_DIGEST_FIELDS = ('branch_order_sha256', 'branches_sha256', 'branch_names_sha256')


@dataclass
class AlignedReadouts(M.ExtendedReadouts):
    extra_branch_order_sha256: str
    parent_fit_seal_sha256: Optional[str]


def ordered_branch_sha256(branches):
    return C.sha(json.dumps(list(branches), ensure_ascii=True, separators=(',', ':')).encode('ascii'))


def validate_order(branches, base, meta):
    need(len(base) + len(branches) <= MAX_BRANCHES and all(
        isinstance(name, str) and NAMED_EXTRA.fullmatch(name) for name in branches),
        'extra branch outside the aligned whitelist or combined branch limit exceeds 128')
    need(len(set(branches)) == len(branches) and not set(base).intersection(branches)
         and isinstance(meta.get('branches'), list) and tuple(meta['branches']) == branches,
         'duplicate, conflicting or reordered extra branches')
    need(tuple(b for b in branches if b.startswith('e3__')) == E3
         and tuple(b for b in branches if b.startswith('e5__site__')) == SITE_E5
         and sum(b.startswith(SPECTRAL) for b in branches) == 6,
         'expected the fixed 16 E3, 36 site-E5 and six spectral branches')
    digest = ordered_branch_sha256(branches)
    declared = [meta[k] for k in BRANCH_DIGEST_FIELDS if k in meta]
    need(bool(declared) and all(v == digest for v in declared), 'extra branch order SHA-256 mismatch')
    return digest


def add_aligned_extra_heads(scope, path, digest):
    """Attach a single hash-bound support-only pack to an already verified scope."""
    old = scope.readouts
    need(not getattr(old, 'extra', {}) and path not in scope.assets,
         'aligned pack cannot replace a previously bound asset or extra branches')
    need(path.suffix == '.npz' and C.DIGEST.fullmatch(digest) and C.regular(path).stat().st_size <= MAX_BYTES,
         'unexpected merged extra pack path, size or SHA-256')
    payload = C.bound_bytes(path, digest)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        entries = archive.infolist()
        need(len(entries) == len(MEMBERS) and {v.filename for v in entries} == {n + '.npy' for n in MEMBERS}
             and sum(v.file_size for v in entries) <= MAX_BYTES, 'merged extra archive layout differs')
    with np.load(io.BytesIO(payload), allow_pickle=False, max_header_size=4096) as z:
        need(z['schema'].shape == z['metadata'].shape == () and z['schema'].item() == SCHEMA
             and z['name'].ndim == 1, 'unexpected merged extra schema')
        branches = tuple(z['name'].tolist())
        meta = json.loads(z['metadata'].item())
        need(isinstance(meta, dict), 'merged extra metadata must be an object')
        branch_sha = validate_order(branches, old.branches, meta)
        fields = ('dataset', 'shot', 'registration', 'scope', 'encoder_sha256', 'model_state_sha256', 'support_seal_sha256')
        need(tuple(meta.get(key) for key in fields) == (M.DATASETS[scope.ds][0], 5, scope.registration, scope.name,
             scope.checkpoint_sha, scope.state_sha, scope.support_seal_sha)
             and meta.get('class_order') == 'frozen checkpoint native local indices [0,K)'
             and meta.get('support_only') is True and meta.get('query_accessed') is False,
             'merged extra support, parent seal, checkpoint or scope differs')
        fit_sha = meta.get('parent_fit_seal_sha256')
        need(fit_sha is None or (isinstance(fit_sha, str) and C.DIGEST.fullmatch(fit_sha)),
             'malformed optional parent fit seal SHA-256')
        w, bias, valid, t, alpha = (z[k] for k in ('W', 'bias', 'class_valid', 'temperature', 'alpha'))
    m, k = len(branches), scope.classes
    need(w.shape == (m, C.D, k) and bias.shape == valid.shape == (m, k) and t.shape == alpha.shape == (m,)
         and valid.dtype == np.dtype('bool') and valid.any(1).all()
         and all(v.dtype == np.dtype('<f8') and np.isfinite(v).all() for v in (w, bias, t, alpha))
         and (t > 0).all() and ((0 <= alpha) & (alpha <= 1)).all(), 'merged extra array or calibration layout differs')
    spectral_rows = [i for i, name in enumerate(branches) if name.startswith(SPECTRAL)]
    need(not bias[spectral_rows].any() and valid[spectral_rows].all()
         and (t[spectral_rows] == 1.).all() and (alpha[spectral_rows] == 1.).all(),
         'spectral heads must be pure unmasked X @ W with no bias or source fusion')
    heads = {name: (w[i], bias[i], valid[i], float(t[i]), float(alpha[i])) for i, name in enumerate(branches)}
    scope.readouts = AlignedReadouts(old.e2, old.e4, {**old.asset_sha256, str(path): digest}, heads, branch_sha, fit_sha)
    scope.assets[path] = digest


def score_aligned(base_score, raw, p0, readouts, block=C.BLOCK):
    """Use the audited pure E4 score for spectral rows while preserving the output axis."""
    if not isinstance(readouts, AlignedReadouts):
        return base_score(raw, p0, readouts, block=block)
    spectral = {b[len('e4__'):]: head[0] for b, head in readouts.extra.items() if b.startswith(SPECTRAL)}
    mixed = {b: head for b, head in readouts.extra.items() if not b.startswith(SPECTRAL)}
    score_view = M.ExtendedReadouts(readouts.e2, {**readouts.e4, **spectral}, readouts.asset_sha256, mixed)
    indexed = {name: i for i, name in enumerate(score_view.branches)}
    order = [indexed[b] for b in readouts.branches]
    need(len(order) == len(indexed) and len(raw) == len(p0) > 0 and block > 0, 'aligned score axes differ')
    out = np.empty((len(order), len(raw)), dtype=np.uint8)
    for start in range(0, len(raw), block):
        span = slice(start, start + block)
        native_order = base_score(raw[span], p0[span], score_view, block=block)
        out[:, span] = native_order[order]
    return out


@contextmanager
def aligned_matrix_hooks(matrix=M):
    """Install the scoring and seal annotations only for a caller's aligned run."""
    base_score, base_write = matrix.representative_predictions, matrix.write_set

    def score(raw, p0, readouts, block=C.BLOCK):
        return score_aligned(base_score, raw, p0, readouts, block)

    def write(out, scope, rows, infer, final_meta):
        if not isinstance(scope.readouts, AlignedReadouts):
            return base_write(out, scope, rows, infer, final_meta)

        def aligned_meta():
            out_meta = dict(final_meta(), branch_order_sha256=ordered_branch_sha256(scope.readouts.branches),
                            extra_branch_order_sha256=scope.readouts.extra_branch_order_sha256,
                            spectral_rule='pure FP64 raw feature @ W argmax; no intercept or fusion')
            if scope.readouts.parent_fit_seal_sha256 is not None:
                out_meta['parent_fit_seal_sha256'] = scope.readouts.parent_fit_seal_sha256
            return out_meta

        return base_write(out, scope, rows, infer, aligned_meta)

    try:
        matrix.representative_predictions, matrix.write_set = score, write
        yield
    finally:
        matrix.representative_predictions, matrix.write_set = base_score, base_write


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode, 'invoke with Python -I -B')
    base_preflight = DUAL.preflight

    def preflight(args):
        # Validate the original E2/E4/parent first. Only their extra loader is replaced.
        scope = base_preflight(Namespace(**{**vars(args), 'extra_heads': None, 'extra_heads_sha256': None}))
        if args.extra_heads is not None:
            add_aligned_extra_heads(scope, args.extra_heads, args.extra_heads_sha256)
        script = Path(__file__).resolve()
        scope.assets[script] = digest = C.file_sha(script)
        scope.readouts.asset_sha256[str(script)] = digest
        return scope

    with aligned_matrix_hooks():
        try:
            DUAL.preflight = preflight
            DUAL.main()
        finally:
            DUAL.preflight = base_preflight


if __name__ == '__main__':
    main()
