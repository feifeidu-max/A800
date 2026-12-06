"""Fixed RGB attenuation on an existing sparse graph; no graph construction or fitting."""
import hashlib

import numpy as np
from scipy.sparse import csr_matrix

CLASSES = 57
SIGMA = 0.1
LAMBDA = 2.0
STEPS = 10


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def probabilities(value, name):
    q = np.asarray(value)
    need(q.ndim == 2 and q.shape[1] == CLASSES and len(q) and q.dtype.kind == 'f',
         name + ' must be floating [N,57]')
    need(np.isfinite(q).all() and (q >= 0).all()
         and (np.abs(q.sum(1, dtype=np.float64) - 1) <= 1e-5).all(),
         name + ' invalid probabilities')
    return q


def inverse_counts(inverse, node_count, n):
    inv, count = np.asarray(inverse), np.asarray(node_count)
    need(inv.dtype == np.int64 and inv.shape == (n,) and count.dtype == np.int64
         and count.ndim == 1 and len(count), 'node inverse/count schema')
    need((count > 0).all() and (inv >= 0).all() and (inv < len(count)).all(),
         'node inverse/count range')
    need(np.array_equal(np.bincount(inv, minlength=len(count)), count), 'node counts do not match inverse')
    return inv, count


def matrix_from_graph(graph, original=False):
    indptr, indices, weight = (np.asarray(graph[k]) for k in ('csr_indptr', 'csr_indices', 'csr_weight'))
    need(indptr.dtype == indices.dtype == np.int64 and weight.dtype == np.float64
         and indptr.ndim == indices.ndim == weight.ndim == 1, 'CSR dtype/schema')
    nodes = len(indptr) - 1
    need(nodes > 0 and indptr[0] == 0 and indptr[-1] == len(indices) == len(weight)
         and (np.diff(indptr) >= 0).all(), 'CSR pointers')
    need((indices >= 0).all() and (indices < nodes).all() and np.isfinite(weight).all()
         and ((weight > 0).all() if original else (weight >= 0).all()), 'CSR entries')
    mat = csr_matrix((weight.copy(), indices.copy(), indptr.copy()), shape=(nodes, nodes))
    need(mat.has_canonical_format and not np.any(mat.diagonal()), 'CSR duplicate/unsorted/self edge')
    rows = np.asarray(mat.sum(axis=1)).reshape(-1)
    need(np.isfinite(rows).all() and (rows >= 0).all() and (rows <= 1 + 1e-12).all(),
         'CSR row mass must be substochastic')
    isolated = rows == 0
    mask = np.asarray(graph['isolated_mask'])
    need(mask.dtype == np.bool_ and mask.shape == (nodes,) and np.array_equal(mask, isolated),
         'CSR isolated mask')
    if original:
        adjacency = mat.copy()
        adjacency.data = np.ones_like(adjacency.data)
        need((adjacency - adjacency.T).nnz == 0, 'original CSR adjacency must be symmetric')
        need((np.abs(rows[~isolated] - 1) <= 1e-12).all(), 'original CSR row normalization')
    return mat, isolated, rows


def pool_rgb(rgb, inverse, node_count):
    color = np.asarray(rgb)
    need(color.dtype in (np.dtype(np.uint8), np.dtype(np.float32)) and color.ndim == 2
         and color.shape[1] == 3 and len(color), 'raw RGB must be uint8 or float32 [N,3]')
    need(np.isfinite(color).all() and (color >= 0).all() and (color <= 255).all(), 'raw RGB range/nonfinite')
    inv, count = inverse_counts(inverse, node_count, len(color))
    result = np.zeros((len(count), 3), np.float64)
    np.add.at(result, inv, color.astype(np.float64) / 255.0)
    result /= count[:, None]
    need(np.isfinite(result).all() and (result >= 0).all() and (result <= 1).all(), 'pooled RGB invalid')
    return result


def array_sha(value):
    value = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(value.dtype.str.encode('ascii'))
    h.update(str(value.shape).encode('ascii'))
    h.update(value.tobytes())
    return h.hexdigest()


def gated_graph(graph, raw_rgb):
    """Use the sealed CSR order and fixed RGB bandwidth without renormalizing."""
    old, _, old_rows = matrix_from_graph(graph, original=True)
    color = pool_rgb(raw_rgb, graph['inverse'], graph['node_count'])
    need(len(color) == old.shape[0], 'graph/node color mismatch')
    source = np.repeat(np.arange(len(color), dtype=np.int64), np.diff(old.indptr))
    diff = color[source] - color[old.indices]
    squared = np.einsum('ij,ij->i', diff, diff)
    factor = np.exp(-squared / (2.0 * SIGMA ** 2))
    weight = old.data * factor
    need(np.isfinite(factor).all() and (factor >= 0).all() and (factor <= 1).all()
         and np.isfinite(weight).all() and (weight >= 0).all(), 'invalid RGB weights')
    gated = dict(csr_indptr=np.asarray(graph['csr_indptr']).copy(),
                 csr_indices=np.asarray(graph['csr_indices']).copy(), csr_weight=weight,
                 inverse=np.asarray(graph['inverse']).copy(), node_count=np.asarray(graph['node_count']).copy())
    sums = np.asarray(csr_matrix((weight, gated['csr_indices'], gated['csr_indptr']), shape=old.shape).sum(1)).reshape(-1)
    gated['isolated_mask'] = sums == 0
    _, _, rows = matrix_from_graph(gated)
    need((rows <= old_rows + 1e-12).all(), 'RGB gate increased row mass')
    stats = dict(nodes=len(color), points=len(raw_rgb), directed_edges=len(weight),
                 original_isolated_nodes=int((old_rows == 0).sum()), gated_isolated_nodes=int((rows == 0).sum()),
                 sigma_rgb=SIGMA, feature_sigma2=float(np.asarray(graph['sigma2'])),
                 sigma_zero=False, zero_weight_edges=int((weight == 0).sum()),
                 factor_min=float(factor.min()) if len(factor) else None,
                 factor_max=float(factor.max()) if len(factor) else None,
                 row_mass_quantiles=np.quantile(rows, [0, .25, .5, .75, 1]).tolist(),
                 original_row_mass_quantiles=np.quantile(old_rows, [0, .25, .5, .75, 1]).tolist(),
                 gated_weight_sha256=array_sha(weight),
                 correct_matrix=bool(np.array_equal(weight, old.data * factor)), renormalized=False)
    need(np.isfinite(stats['feature_sigma2']) and stats['feature_sigma2'] > 0, 'invalid original feature sigma2')
    return gated, color, stats


def anchored(q, message):
    logits = np.full(q.shape, -np.inf, np.float64)
    np.log(q, out=logits, where=q > 0)
    logits += LAMBDA * message
    maximum = np.max(logits, axis=1, keepdims=True)
    need(np.isfinite(maximum).all(), 'empty probability support')
    value = np.exp(logits - maximum)
    value /= value.sum(1, keepdims=True)
    need(np.isfinite(value).all(), 'nonfinite anchored update')
    return value


def propagate(q_node, graph):
    q = probabilities(q_node, 'q_node')
    need(q.dtype == np.float64, 'q_node must be float64')
    matrix, isolated, _ = matrix_from_graph(graph)
    need(matrix.shape[0] == len(q), 'graph/probability node count mismatch')
    if isolated.all():
        return dict(node_prob=q.copy(), message=np.zeros_like(q), trace=[])
    current = q.copy()
    trace = []
    for step in range(1, STEPS + 1):
        message = np.asarray(matrix @ current, dtype=np.float64)
        updated = anchored(q, message)
        updated[isolated] = q[isolated]
        trace.append(dict(step=step, max_change=float(np.max(np.abs(updated - current))),
                          max_row_error=float(np.max(np.abs(updated.sum(1) - 1)))))
        current = updated
    return dict(node_prob=current, message=message, trace=trace)


def lift_probability(q_raw, inverse, message, isolated_mask):
    q, inv, msg, isolated = probabilities(q_raw, 'q_raw'), np.asarray(inverse), np.asarray(message), np.asarray(isolated_mask)
    need(inv.dtype == np.int64 and inv.shape == (len(q),) and msg.dtype == np.float64
         and msg.ndim == 2 and msg.shape[1] == CLASSES and len(msg), 'lift schema')
    need((inv >= 0).all() and (inv < len(msg)).all() and np.isfinite(msg).all(), 'invalid lift inputs')
    need(isolated.dtype == np.bool_ and isolated.shape == (len(msg),) and (msg[isolated] == 0).all(),
         'isolated node must have exactly zero message')
    if not np.any(msg):
        return q.copy()
    result = anchored(q.astype(np.float64), msg[inv])
    result[isolated[inv]] = q[isolated[inv]]
    return result
