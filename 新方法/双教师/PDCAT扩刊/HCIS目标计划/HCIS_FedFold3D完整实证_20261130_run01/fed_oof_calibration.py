"""CPU-only support-side distributed LOSO-OOF and byte-accounted simulation."""

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import struct
import sys
import time

if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                     'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[variable] = '2'

import numpy as np


GAMMA = (.01, .1, 1.)
ALPHA = (0., .05, .1, .2, .4)
LO, HI, BISECTIONS, TIE = 1e-4, 1e4, 80, 1e-12
BLUEPRINT_SHA = 'c297660222211ead0b165a087cdf950294ed4e90aa63469c205114ceda3fd7b7'
BASELINES_SHA = '32311d7306c7e979f17eb64b84e397eddbd394f930385c30e9da9809b1fc4dc4'
OPERATORS_SHA = 'c7b34aafe9052b95abc27827980380b3a6541284efbc8ecccd3012b233020c44'
RIDGE_CORE_SHA = '6ee81b589a8abd71f1f407694c5f8a6b6081777dbbc450ad2cd24df7df3d1336'
TOPOLOGIES = ('one_room', 'iid', 'dirichlet_b01', 'dirichlet_b05')
CLASS_HEADER = struct.Struct('<HI')
COUNT_HEADER = struct.Struct('<4sH')
REQUEST_ITEM = struct.Struct('<Bd')


def need(ok, why):
    if not ok:
        raise ValueError(why)


def read_bound(path, sha):
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == sha, 'unbound artifact: ' + str(path))
    return raw


def load_baselines():
    p = Path(__file__).resolve().with_name('fed_baselines.py')
    read_bound(p, BASELINES_SHA)
    spec = importlib.util.spec_from_file_location('sealed_e2_support_loader', p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    read_bound(p, BASELINES_SHA)
    return m


def calibration_reference(score_file, core_file, k):
    """Run the original pure-NumPy functions unchanged; do not import Torch.

    For 30 classes only the dimension constant is substituted in the namespace.
    Function bodies and all numeric candidate constants remain unchanged.
    """
    ns = {'np': np, 'math': math, 'time': time, '_CLASSES': k}
    for p, sha, names in (
            (core_file, RIDGE_CORE_SHA, {'_labels', '_rooms', 'training_weights', '_probabilities', 'nll'}),
            (score_file, OPERATORS_SHA, {'_scores', '_labels_weights', '_objective_derivative',
                                        'fit_temperature', 'newmix', 'calibrate_select'})):
        tree = ast.parse(read_bound(p, sha), filename=str(p))
        nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        need(len(nodes) == len(names), 'reference function inventory changed')
        if p == score_file:
            constants = dict(_LAMBDAS=GAMMA, _ALPHAS=ALPHA, _LOWER=LO, _UPPER=HI, _ITERATIONS=BISECTIONS)
            for node in tree.body:
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    key = node.targets[0].id
                    if key in constants:
                        need(ast.literal_eval(node.value) == constants[key], 'reference constant changed: ' + key)
                        ns[key] = constants[key]
            need(constants.keys() <= ns.keys(), 'reference constants missing')
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(p), 'exec'), ns)
    return ns


def le(a, dtype='<f8'):
    return np.asarray(a, dtype=dtype, order='C').tobytes()


def floats(payload, tag, n):
    need(payload[:4] == tag and len(payload) == 4 + n * 8, 'malformed floating message')
    a = np.frombuffer(payload, dtype='<f8', offset=4)
    need(np.isfinite(a).all(), 'nonfinite floating message')
    return a


def counted(payload, tag, stride):
    need(len(payload) >= COUNT_HEADER.size, 'short counted message')
    magic, count = COUNT_HEADER.unpack_from(payload)
    need(magic == tag and len(payload) == COUNT_HEADER.size + count * stride, 'bad counted message')
    return count


class Traffic:
    def __init__(self, nsites):
        self.sites, self.rounds, self.message = nsites, {}, {}

    def round(self, stage):
        self.rounds[stage] = self.rounds.get(stage, 0) + 1

    def record(self, stage, direction, payload, shared=False):
        need(stage in self.rounds and (not shared or direction == 'downlink'), 'wire stage not started')
        stat = self.message.setdefault((stage, direction),
                                       [0, 0, 0, len(payload), 0, hashlib.sha256()])
        stat[0] += 1
        stat[1] += len(payload)
        stat[2] += len(payload) * (self.sites if shared else 1)
        stat[3] = min(stat[3], len(payload))
        stat[4] = max(stat[4], len(payload))
        stat[5].update(struct.pack('<Q', len(payload)))
        stat[5].update(payload)
        return payload

    def summary(self):
        stages = {stage: {'sync_phases': n} for stage, n in self.rounds.items()}
        for (stage, direction), (n, logical, uni, lo, hi, sha) in self.message.items():
            stages[stage][direction] = dict(messages=n, bytes_logical=logical, bytes_unicast=uni,
                                            min_message_bytes=lo, max_message_bytes=hi,
                                            sha256_of_u64le_length_framed_messages=sha.hexdigest())
        active = ['class_room_statistics', 'fold_model_delivery', 'temperature_endpoints',
                  'temperature_bisection', 'temperature_final', 'fusion_grid']
        sums = [sum(v[i] for (f, d), v in self.message.items() if f in active and d == direction)
                for direction, i in (('uplink', 1), ('downlink', 1), ('downlink', 2))]
        optional = stages.get('optional_final_calibrated_head', {}).get('downlink', {})
        return {'stages': stages, 'sync_phases_through_selection': sum(self.rounds.get(f, 0) for f in active),
                'scalar_request_reply_rounds': sum(self.rounds.get(f, 0) for f in active[2:]),
                'through_selection_uplink_bytes': sums[0], 'through_selection_downlink_logical_bytes': sums[1],
                'through_selection_downlink_unicast_bytes': sums[2],
                'through_selection_total_logical_bytes': sums[0] + sums[1],
                'through_selection_total_unicast_bytes': sums[0] + sums[2],
                'optional_final_downlink_logical_bytes': optional.get('bytes_logical', 0),
                'optional_final_downlink_unicast_bytes': optional.get('bytes_unicast', 0)}


class Site:
    def __init__(self, x, y, rooms, p0, k, tri):
        self.x, self.y, self.p, self.k, self.tri = x, y, p0, k, tri
        _, self.room_index = np.unique(rooms, return_inverse=True)
        self.counts = np.zeros((int(self.room_index.max()) + 1, k), dtype=np.int64)
        np.add.at(self.counts, (self.room_index, y), 1)
        self.ptarget = self.p[np.arange(len(y)), y].astype(np.float64)

    def stats(self):
        present = np.flatnonzero(np.any(self.counts > 0, axis=0))
        parts = [COUNT_HEADER.pack(b'GR01', len(present))]
        for c in present:
            grams = np.zeros(len(self.tri[0]))
            sums = np.zeros(self.x.shape[1])
            active = np.flatnonzero(self.counts[:, c])
            for r in active:
                v = self.x[(self.room_index == r) & (self.y == c)]
                grams += (v.T @ v)[self.tri] / len(v)
                sums += v.mean(axis=0, dtype=np.float64)
            parts.extend((CLASS_HEADER.pack(int(c), len(active)), le(grams), le(sums)))
        return b''.join(parts)

    def receive_fold(self, counts_blob, model_blob):
        counted(counts_blob, b'RC01', 4)
        rc = np.frombuffer(counts_blob, '<u4', offset=COUNT_HEADER.size)
        need(len(rc) == self.k and (rc > 0).all(), 'invalid validation room counts')
        d = self.x.shape[1]
        w = floats(model_blob, b'FW01', len(GAMMA) * d * self.k).reshape(len(GAMMA), d, self.k)
        self.val_w = 1. / (self.k * rc[self.y] * self.counts[self.room_index, self.y])
        self.centered, self.true_scores = [], []
        for m in w:
            score = self.x @ m
            z = score - score.max(axis=1, keepdims=True)
            self.centered.append(z)
            self.true_scores.append(z[np.arange(len(z)), self.y])

    def temp_response(self, request):
        count = counted(request, b'TQ01', REQUEST_ITEM.size)
        result = np.empty((count, 2))
        for i in range(count):
            g, inverse = REQUEST_ITEM.unpack_from(request, COUNT_HEADER.size + i * REQUEST_ITEM.size)
            need(g < len(GAMMA) and LO <= inverse <= HI, 'invalid inverse-temperature request')
            z, z_true = self.centered[g], self.true_scores[g]
            ez = np.exp(z * inverse)
            normalizer = ez.sum(axis=1, dtype=np.float64)
            expected = (ez * z).sum(axis=1, dtype=np.float64) / normalizer
            result[i] = (np.sum(self.val_w * (np.log(normalizer) - inverse * z_true), dtype=np.float64),
                         np.sum(self.val_w * (expected - z_true), dtype=np.float64))
        return b'TR01' + le(result)

    def fusion_response(self, request):
        a = floats(request, b'MQ01', len(GAMMA) + len(ALPHA) - 1)
        temperatures, alphas = a[:len(GAMMA)], a[len(GAMMA):]
        need(np.array_equal(alphas, ALPHA[1:]) and (temperatures > 0).all(), 'bad fusion grid')
        # Do not normalize p0 before the alpha-zero arm; this is the original convention.
        values = [self.nll_contribution(self.ptarget)]
        p64 = self.p.astype(np.float64, copy=False)
        for z, t in zip(self.centered, temperatures):
            exponent = np.exp(z / t)
            q = exponent / exponent.sum(axis=1, keepdims=True, dtype=np.float64)
            for alpha in alphas:
                mixed = (1. - alpha) * p64 + alpha * q
                mass = mixed.sum(axis=1, dtype=np.float64)
                values.append(self.nll_contribution(mixed[np.arange(len(z)), self.y] / mass))
        return b'MR01' + le(values)

    def nll_contribution(self, p):
        need(np.isfinite(p).all() and (p > 0).all(), 'original NLL forbids a zero support target probability')
        return float(np.sum(-np.log(p) * self.val_w, dtype=np.float64))


def decode_stats(payload, d, k, upper_count):
    stride = CLASS_HEADER.size + 8 * (upper_count + d)
    n = counted(payload, b'GR01', stride)
    ids, rooms = [], []
    raw = np.empty((n, upper_count + d))
    for j in range(n):
        off = COUNT_HEADER.size + j * stride
        c, nrooms = CLASS_HEADER.unpack_from(payload, off)
        need(c < k and (not ids or c > ids[-1]) and nrooms > 0, 'bad class-room stats record')
        ids.append(c)
        rooms.append(nrooms)
        raw[j] = np.frombuffer(payload, dtype='<f8', count=upper_count + d, offset=off + CLASS_HEADER.size)
    need(n > 0 and np.isfinite(raw).all(), 'empty or nonfinite stats')
    return np.asarray(ids), np.asarray(rooms), raw


def weighted_system(total, rc, tri, d, k, own=None):
    # A fold must see its own R_c and its own normalization mass. Subtracting a
    # block already weighted with the full R_c is not a valid LOSO system.
    r = rc.copy()
    if own is not None:
        ids, rooms, raw = own
        r[ids] -= rooms
    need((r >= 0).all() and (r > 0).any(), 'empty or inconsistent training fold')
    positive = r > 0
    weights = np.zeros(k)
    weights[positive] = 1. / (k * r[positive])
    mass = float(weights @ r)
    weights /= mass
    g = weights @ total[:, :len(tri[0])]
    h = weights[:, None] * total[:, len(tri[0]):]
    if own is not None:
        g -= weights[ids] @ raw[:, :len(tri[0])]
        h[ids] -= weights[ids, None] * raw[:, len(tri[0]):]
    gram = np.empty((d, d))
    gram[tri] = g
    gram[(tri[1], tri[0])] = g
    return gram, h.T.copy(), r, mass, float(weights @ r)


def reference_system(x, y, room, k, op):
    # Independently recount raw rows; no client G/H or coordinator R_c reused.
    r = np.empty(k, dtype=np.int64)
    weight = np.empty(len(y))
    for c in range(k):
        ix = np.flatnonzero(y == c)
        _, inv, counts = np.unique(room[ix], return_inverse=True, return_counts=True)
        r[c] = len(counts)
        if len(counts):
            weight[ix] = 1. / (k * len(counts) * counts[inv])
    mass = float(weight.sum(dtype=np.float64))
    w = op['training_weights'](y, room) if np.all(r) else weight / mass
    need(abs(float(w.sum(dtype=np.float64)) - 1.) <= 1e-12, 'central mass not normalized')
    return x.T @ (x * w[:, None]), x.T @ (np.eye(k)[y] * w[:, None]), r, mass, float(w.sum())


def solve(g, h, gamma):
    trace = float(np.trace(g))
    ridge = gamma * trace / g.shape[0]
    need(ridge > 0 and math.isfinite(ridge), 'nonpositive trace ridge')
    system = g.copy()
    system.flat[::len(g) + 1] += ridge
    w = np.linalg.solve(system, h)
    res = float(np.linalg.norm(system @ w - h) / max(np.linalg.norm(h), 1e-30))
    need(np.isfinite(w).all() and res <= 1e-8, 'invalid FP64 ridge solve')
    return w, ridge, res


def diff(a, b):
    error = a - b
    return {'max_abs': float(np.max(np.abs(error))),
            'fro_relative': float(np.linalg.norm(error) / max(np.linalg.norm(a), 1e-30))}


def accumulate(dst, result):
    for key, value in result.items():
        dst[key] = max(dst.get(key, 0.), value)


def sum_replies(blocks):
    return np.asarray([math.fsum(float(v) for v in col) for col in zip(*blocks)])


def distributed_temperatures(sites, tape):
    def request(stage, items):
        tape.round(stage)
        down = COUNT_HEADER.pack(b'TQ01', len(items)) + b''.join(REQUEST_ITEM.pack(g, u) for g, u in items)
        down = tape.record(stage, 'downlink', down, shared=True)
        replies = []
        for s in sites:
            answer = tape.record(stage, 'uplink', s.temp_response(down))
            replies.append(floats(answer, b'TR01', 2 * len(items)))
        return sum_replies(replies).reshape(len(items), 2)

    keys = range(len(GAMMA))
    endpoints = request('temperature_endpoints', [(g, u) for g in keys for u in (1., LO, HI)])
    endpoints = endpoints.reshape(len(GAMMA), 3, 2)
    bounds = {g: [LO, HI] for g in keys}
    boundary = {g: ('lower' if endpoints[g, 1, 1] >= 0 else
                    'upper' if endpoints[g, 2, 1] <= 0 else 'interior') for g in keys}
    active = [g for g in keys if boundary[g] == 'interior']
    if active:
        for _ in range(BISECTIONS):
            mid = [(g, bounds[g][0] + (bounds[g][1] - bounds[g][0]) / 2.) for g in active]
            for (g, u), (_, derivative) in zip(mid, request('temperature_bisection', mid)):
                bounds[g][int(derivative > 0.)] = u
    inv = [LO if boundary[g] == 'lower' else HI if boundary[g] == 'upper' else
           bounds[g][0] + (bounds[g][1] - bounds[g][0]) / 2. for g in keys]
    final = request('temperature_final', list(enumerate(inv)))
    return {gamma: {'temperature': 1. / inv[g], 'inverse_temperature': inv[g],
                    'nll_before_T1': float(endpoints[g, 0, 0]), 'nll_after': float(final[g, 0]),
                    'derivative_lower': float(endpoints[g, 1, 1]), 'derivative_upper': float(endpoints[g, 2, 1]),
                    'derivative_final': float(final[g, 1]), 'boundary': boundary[g],
                    'bracket': {'initial': [LO, HI], 'final': bounds[g]},
                    'iterations': BISECTIONS if g in active else 0} for g, gamma in enumerate(GAMMA)}


def distributed_selection(clients, temp, tape):
    tape.round('fusion_grid')
    down = tape.record('fusion_grid', 'downlink', b'MQ01' + le([temp[g]['temperature'] for g in GAMMA] +
                                                               list(ALPHA[1:])), shared=True)
    n = 1 + len(GAMMA) * (len(ALPHA) - 1)
    values = sum_replies([floats(tape.record('fusion_grid', 'uplink', s.fusion_response(down)), b'MR01', n)
                          for s in clients])
    grid = [{'lambda_rel': None, 'temperature': None, 'alpha': 0., 'nll': float(values[0])}]
    grid.extend({'lambda_rel': g, 'temperature': temp[g]['temperature'], 'alpha': a, 'nll': float(v)}
                for (g, a), v in zip(((g, a) for g in GAMMA for a in ALPHA[1:]), values[1:]))
    minimum = min(row['nll'] for row in grid)
    winner = min((row for row in grid if row['nll'] <= minimum + TIE),
                 key=lambda row: (row['alpha'], -(row['lambda_rel'] or 0.)))
    if grid[0]['nll'] - winner['nll'] <= TIE:
        winner = grid[0]
    return {k: winner[k] for k in ('lambda_rel', 'temperature', 'alpha')} | {
        'baseline_nll': grid[0]['nll'], 'selected_nll': winner['nll'], 'improvement': grid[0]['nll'] - winner['nll'],
        'grid': grid, 'temp_by_lambda': temp}


def calibrated_head(full_models, selection, tape):
    g, t, a = (selection[k] for k in ('lambda_rel', 'temperature', 'alpha'))
    if g is None:
        return False
    tape.round('optional_final_calibrated_head')
    blob = tape.record('optional_final_calibrated_head', 'downlink', b'WH01' + le([g, t, a]) + le(full_models[g]),
                       shared=True)
    got = floats(blob, b'WH01', 3 + full_models[g].size)
    need(np.array_equal(got[:3], [g, t, a]) and np.array_equal(got[3:], full_models[g].ravel()), 'readout bytes changed')
    return True


def parity_selection(fed, central):
    metrics = ('temperature', 'inverse_temperature', 'nll_before_T1', 'nll_after',
               'derivative_lower', 'derivative_upper', 'derivative_final')
    temp_error = {m: max(abs(fed['temp_by_lambda'][g][m] - central['temp_by_lambda'][g][m]) for g in GAMMA)
                  for m in metrics}
    need(all(fed['temp_by_lambda'][g][key] == central['temp_by_lambda'][g][key]
             for g in GAMMA for key in ('boundary', 'iterations')), 'temperature search decisions differ')
    need((fed['lambda_rel'], fed['alpha']) == (central['lambda_rel'], central['alpha']), 'selected hyperparameters differ')
    need(len(fed['grid']) == len(central['grid']) == 13, 'unexpected candidate inventory')
    for f, c in zip(fed['grid'], central['grid']):
        need((f['lambda_rel'], f['alpha']) == (c['lambda_rel'], c['alpha']), 'candidate inventory differs')
    grid_error = float(max(abs(f['nll'] - c['nll']) for f, c in zip(fed['grid'], central['grid'])))
    need(grid_error <= 1e-12 and temp_error['nll_after'] <= 1e-12 and
         all(math.isclose(fed['temp_by_lambda'][g]['temperature'], central['temp_by_lambda'][g]['temperature'],
                          rel_tol=1e-10, abs_tol=1e-13) for g in GAMMA), 'NLL or temperature equivalence failed')
    return {'grid_nll_max_abs': grid_error, 'temperature_objective_and_derivative_max_abs': temp_error,
            'selected_nll_abs': abs(fed['selected_nll'] - central['selected_nll']),
            'source_nll_abs': abs(fed['baseline_nll'] - central['baseline_nll']),
            'same_lambda_alpha': True, 'same_temperature_within_tolerance': True}


def without_predictions(selected):
    return {k: v for k, v in selected.items() if k not in ('oof_prob', 'timings')}


def run_topology(x, y, rooms, p0, k, topology, m, op, archive=None):
    began = time.perf_counter()
    d, n = x.shape[1], len(x)
    tri = np.triu_indices(d)
    site_rows, placement = m.partition(y, rooms, k, topology, 10)
    need(np.array_equal(np.sort(np.concatenate(site_rows)), np.arange(n)), 'site partition is not exhaustive and disjoint')
    sites = [Site(x[s], y[s], rooms[s], p0[s], k, tri) for s in site_rows]
    need(sum(len(s.counts) for s in sites) == len(np.unique(rooms)), 'physical room is split across sites')
    tape = Traffic(len(sites))
    tape.round('class_room_statistics')
    r, total = np.zeros(k, dtype=np.int64), np.zeros((k, len(tri[0]) + d))
    decoded = []
    for site in sites:
        payload = tape.record('class_room_statistics', 'uplink', site.stats())
        ids, rc, values = decode_stats(payload, d, k, len(tri[0]))
        r[ids] += rc
        total[ids] += values
        decoded.append((ids, rc, values))
    full = weighted_system(total, r, tri, d, k)
    full_ref = reference_system(x, y, rooms, k, op)
    need(np.array_equal(full[2], full_ref[2]) and (r > 0).all(), 'full class/room counts differ from reference')
    full_parity = {'G': diff(full_ref[0], full[0]), 'H': diff(full_ref[1], full[1]), 'W_by_gamma': {}}
    full_models = {}
    for g in GAMMA:
        w, lam, res = solve(*full[:2], g)
        wr, lr, rr = solve(*full_ref[:2], g)
        full_models[g] = w
        full_parity['W_by_gamma'][g] = {'delta': diff(wr, w), 'ridge': lam, 'central_ridge': lr,
                                       'fed_residual': res, 'central_residual': rr}
    tape.round('fold_model_delivery')
    all_r = tape.record('fold_model_delivery', 'downlink', COUNT_HEADER.pack(b'RC01', k) + le(r, '<u4'), shared=True)
    central_scores = {g: np.empty((n, k)) for g in GAMMA}
    parity = {'G': {}, 'H': {}, 'W_by_gamma': {g: {} for g in GAMMA}, 'trace_max_abs': 0.,
              'ridge_max_abs_by_gamma': {g: 0. for g in GAMMA}, 'fed_residual_max': 0., 'central_residual_max': 0.}
    missing_class_count, renorm_mass, normalized_error, had_rc_change = [], [], 0., 0
    traces = []
    for rows, site, local in zip(site_rows, sites, decoded):
        gf, hf, remaining, mass, normalized = weighted_system(total, r, tri, d, k, local)
        keep = np.ones(n, dtype=bool)
        keep[rows] = False
        gr, hr, rref, mr, nr = reference_system(x[keep], y[keep], rooms[keep], k, op)
        need(np.array_equal(remaining, rref) and abs(mass - mr) <= 1e-12 and abs(normalized - nr) <= 1e-12,
             'fold weights or mass differ from raw-row reference')
        missing_class_count.append(int(np.count_nonzero(remaining == 0)))
        renorm_mass.append(mass)
        normalized_error = max(normalized_error, abs(normalized - 1.))
        had_rc_change += int(np.any(remaining != r))
        traces.append(float(np.trace(gf)))
        accumulate(parity['G'], diff(gr, gf))
        accumulate(parity['H'], diff(hr, hf))
        parity['trace_max_abs'] = max(parity['trace_max_abs'], abs(float(np.trace(gr) - np.trace(gf))))
        models = []
        for g in GAMMA:
            w, lam, res = solve(gf, hf, g)
            wr, lr, rr = solve(gr, hr, g)
            accumulate(parity['W_by_gamma'][g], diff(wr, w))
            parity['ridge_max_abs_by_gamma'][g] = max(parity['ridge_max_abs_by_gamma'][g], abs(lr - lam))
            parity['fed_residual_max'] = max(parity['fed_residual_max'], res)
            parity['central_residual_max'] = max(parity['central_residual_max'], rr)
            central_scores[g][rows] = x[rows] @ wr
            models.append(w)
        down = tape.record('fold_model_delivery', 'downlink', b'FW01' + le(models))
        site.receive_fold(all_r, down)
    fold_rel = max(z['fro_relative'] for z in [parity['G'], parity['H'], *parity['W_by_gamma'].values()])
    full_rel = max(z['fro_relative'] for z in [full_parity['G'], full_parity['H'],
                                               *(v['delta'] for v in full_parity['W_by_gamma'].values())])
    need(max(fold_rel, full_rel) <= 1e-10, 'fitted G/H/W equivalence tolerance exceeded')
    fed_selection = distributed_selection(sites, distributed_temperatures(sites, tape), tape)
    oracle_selection = op['calibrate_select'](p0, central_scores, y, rooms)
    calibration_check = parity_selection(fed_selection, oracle_selection)
    delivered = calibrated_head(full_models, fed_selection, tape)
    result = {'topology': topology, 'rooms': len(np.unique(rooms)), 'simulated_sites': len(sites),
              'assignment_sha256': placement['room_to_site_sha256_sorted_physical_room_order'],
              'exact_fold_scope': 'whole physical room' if topology == 'one_room' else 'whole simulated site containing intact physical rooms',
              'counts_changed_folds': had_rc_change, 'folds_with_any_missing_training_class': sum(v > 0 for v in missing_class_count),
              'max_missing_training_classes_in_a_fold': max(missing_class_count),
              'missing_class_fold_policy': 'fixed K score columns, absent class RHS zero, normalize surviving training class-room mass; original single-room fit if all classes remain',
              'normalization_mass_before_normalizing_min_max': [min(renorm_mass), max(renorm_mass)],
              'normalized_mass_max_abs_error_from_one': normalized_error,
              'recomputed_fold_gram_trace_min_max': [min(traces), max(traces)],
              'full_class_rooms_min_max': [int(r.min()), int(r.max())], 'full_fit_vs_central': full_parity,
              'fold_fit_vs_central_worst': parity, 'federated_selection': fed_selection,
              'same_objective_central_selection': without_predictions(oracle_selection),
              'calibration_parity': calibration_check, 'optional_final_calibrated_head_serialized': delivered,
              'wire': tape.summary()}
    if archive is not None and topology == 'one_room':
        archived_w, archived_weights, archived_oof, archived_sel = archive
        archives = {g: diff(archived_oof[g], central_scores[g]) for g in GAMMA}
        w_compare = diff(archived_w, full_models[.01])
        need(w_compare['fro_relative'] < 1e-10 and max(v['max_abs'] for v in archives.values()) <= 1e-10,
             'central refit does not reproduce sealed 191-room OOF scores')
        need(np.allclose(op['training_weights'](y, rooms), archived_weights, rtol=1e-12, atol=0), 'archived weights differ')
        archived_sel = dict(archived_sel, temp_by_lambda={float(g): t for g, t in archived_sel['temp_by_lambda'].items()})
        result['sealed_archive_crosscheck'] = {'row_weights_match': True, 'full_W_gamma_0p01': w_compare,
                                               'central_OOF_score_delta_by_gamma': archives,
                                               'federated_vs_sealed_selection': parity_selection(fed_selection, archived_sel)}
    result['wall_audit_and_protocol_seconds'] = time.perf_counter() - began
    return result


def archive_scores(m, history, reference):
    selection = m.bound_json(history, m.SELECT + 'selection_seal.json', m.ARCHIVE['select'])
    names = ('row_index', 'scene', 'point_id', 'room', 'label', 'weight', 'source_prob') + tuple(
        f'{a}_{key}' for a in ('linear', 'random_linear', 'random_relu')
        for key in ('score_l0p01', 'score_l0p1', 'score_l1', 'prob'))
    columns = ('linear_score_l0p01', 'linear_score_l0p1', 'linear_score_l1')
    a, records = m.support_arrays(m.member(history, m.SELECT + 'support_oof.npz'),
                                  selection['files']['support_oof.npz'], names, columns)
    s = m.bound_json(history, m.SELECT + 'selection.json', selection['files']['selection.json'])
    return (*reference[:2], {g: a[c] for g, c in zip(GAMMA, columns)}, s['variants']['linear']), records


def validate_scope(bank, m):
    x, y, rooms, _, k = m.validate(bank)
    p0 = bank['source_prob']
    # Preserve the frozen probabilities, including their original FP32 row sums.
    need(k in (30, 57) and x.shape[1] == 256, 'unsupported audited support dimensions')
    return x, y, rooms, p0, k


def run_bank(loaded, m, args, topologies, archive=None, archive_metadata=None):
    bank, ident, _ = loaded
    x, y, rooms, p0, k = validate_scope(bank, m)
    op = calibration_reference(args.score_operators, args.ridge_operators, k)
    op['_probabilities'](p0)
    need((p0[np.arange(len(y)), y] > 0).all(), 'support has a zero source target probability; do not smooth')
    report = {'input': ident, 'support_rows': len(y), 'physical_rooms': len(np.unique(rooms)), 'class_count': k,
              'feature_dim': x.shape[1], 'raw_p0_dtype': str(p0.dtype), 'original_support_scope': True,
              'topologies': {}}
    if archive_metadata:
        report['extra_sealed_OOF_reference'] = archive_metadata
    for tag in topologies:
        report['topologies'][tag] = run_topology(x, y, rooms, p0, k, tag, m, op, archive)
        v = report['topologies'][tag]
        print(f"{ident['dataset']} r{ident['registration']} {tag}: {v['simulated_sites']} sites; "
              f"NLL {v['federated_selection']['selected_nll']:.9f}; "
              f"audit+simulation {v['wall_audit_and_protocol_seconds']:.2f}s", flush=True)
    return report


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode, 'run with -I -B')
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--history', type=Path)
    inputs.add_argument('--hop3d-root', type=Path)
    p.add_argument('--dual-regis', choices=('1', '2', '3', '4', '5', 'all', 'other_four'), default='1')
    p.add_argument('--hop3d-key', default='all')
    p.add_argument('--topology', choices=(*TOPOLOGIES, 'all'), default='one_room')
    p.add_argument('--score-operators', required=True, type=Path)
    p.add_argument('--ridge-operators', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    out = args.out.resolve()
    need(out.parent == Path(__file__).resolve().parent and out.name.startswith('e2_oof_') and out.suffix == '.json'
         and not out.exists(), 'use new e2_oof_*.json next to this script')
    m = load_baselines()
    began = time.perf_counter()
    tags = TOPOLOGIES if args.topology == 'all' else (args.topology,)
    runs = []
    if args.history is not None:
        root = args.history.resolve(strict=True)
        registrations = tuple(range(1, 6)) if args.dual_regis == 'all' else tuple(range(2, 6)) if args.dual_regis == 'other_four' else (int(args.dual_regis),)
        for r in registrations:
            if r == 1:
                loaded = m.sealed_snapshot(root)
                archive, metadata = archive_scores(m, root, loaded[2])
                runs.append(run_bank(loaded, m, args, tags, archive, metadata))
            else:
                runs.append(run_bank(m.dual_teacher_snapshot(root, r), m, args, tags))
    else:
        root = args.hop3d_root.resolve(strict=True)
        verified = m.hop3d_report(root)
        keys = m.HOP_KEYS if args.hop3d_key == 'all' else (args.hop3d_key,)
        need(set(keys) <= set(m.HOP_KEYS), 'unknown HOP3D 5-shot key')
        for key in keys:
            runs.append(run_bank(m.hop3d_snapshot(root, key, verified[key]), m, args, tags))
    result = {'schema': 'fedsgca_distributed_loso_oof_v1', 'status': 'completed',
              'blueprint_sha256': BLUEPRINT_SHA,
              'software': {'script_sha256': m.file_sha(Path(__file__)), 'baseline_loader_sha256': BASELINES_SHA,
                           'score_calibration_operators_sha256': OPERATORS_SHA, 'ridge_core_sha256': RIDGE_CORE_SHA,
                           'python': platform.python_version(), 'numpy': np.__version__, 'blas_threads_requested': 2,
                           'isolated': sys.flags.isolated, 'no_bytecode': sys.dont_write_bytecode,
                           'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES']},
              'scope': {'cpu_only': True, 'query_or_query_labels_read': False, 'formal_query_status': 'not_run_independent_calibration_branch',
                        'formal_query_HM': None, 'support_rows_may_have_been_seen_by_frozen_encoder': True,
                        'original_E2_matrix_modified': False, 'no_raw_rows_scores_or_models_persisted': True,
                        'data_roles': 'training support only; bank metadata may identify split parents, not query features or labels',
                        'simulated_in_process': True, 'transport_measured': False, 'deployment_DP_or_secure_aggregation_claim': False},
              'recipe': {'gamma': list(GAMMA), 'alpha': list(ALPHA), 'unique_candidates': 13,
                         'inverse_temperature_bounds': [LO, HI], 'interior_bisections': BISECTIONS,
                         'tie_nll_tol': TIE, 'tie_rule': 'smaller alpha then larger gamma; source if improvement <= 1e-12',
                         'fit_weight': '1/(K*R_c_train*n_cr), renormalized over surviving class-room support before trace ridge',
                         'oof_weight': '1/(K*R_c_full*n_cr), local weighted contributions summed without local renormalization',
                         'ridge': 'gamma * trace(G_train_normalized) / feature_dim', 'reference':
                         'independent raw-row recount and fit on each complement; original pure NumPy calibrate_select/newmix/nll functions (K substituted to 30 for ScanNet++)'},
              'wire_scope': {'payload': 'actual encoded/decoded little-endian application messages in the CPU simulator',
                             'public_metadata': 'fixed dimensions/candidate order; peer and request identities out of band',
                             'stats': 'sparse per-site class blocks, distinct room count, sum of room-mean upper Grams and feature means (FP64)',
                             'stats_number_of_upload_phases': 1,
                             'calibration_uplink': 'only weighted scalar NLL/derivative contributions after setup; no rows, scores or probabilities serialized',
                             'shared_vs_unicast': 'logical shared payload counted once; per-site heads counted separately in both; unicast duplicates broadcasts',
                             'exclusions': ['network/framing/authentication overhead', 'retry/latency', 'frozen encoder provisioning', 'centralized audit-only buffers'],
                             'security_caveat': 'class-room statistics and individual loss scalars can leak information; no DP or secure aggregation',
                             'optional_final_model_download_excluded_from_through_selection': True},
              'registration_runs': runs, 'wall_seconds': time.perf_counter() - began}
    with out.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
