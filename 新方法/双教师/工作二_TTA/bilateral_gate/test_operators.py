"""Synthetic CPU checks for the fixed sparse RGB gate."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


op = load(HERE / 'operators.py', 'rgb_operators_test')
ref = load(ROOT / 'sparse_probability' / 'operators.py', 'old_operators_test')


def graph():
    return dict(inverse=np.asarray([0, 0, 1, 2], np.int64), node_count=np.asarray([2, 1, 1], np.int64),
                csr_indptr=np.asarray([0, 1, 2, 2], np.int64), csr_indices=np.asarray([1, 0], np.int64),
                csr_weight=np.asarray([1., 1.], np.float64), isolated_mask=np.asarray([False, False, True]),
                sigma2=np.asarray(1.))


def probability(n):
    q = np.zeros((n, 57), np.float64)
    q[:, 0] = np.linspace(.15, .8, n)
    q[:, 1] = 1 - q[:, 0]
    return q


class OperatorsTest(unittest.TestCase):
    def test_rgb_pool_and_fixed_gate(self):
        g = graph()
        rgb = np.asarray([[0, 0, 0], [51, 0, 0], [51, 0, 0], [255, 255, 255]], np.uint8)
        gated, color, stats = op.gated_graph(g, rgb)
        np.testing.assert_allclose(color, [[.1, 0, 0], [.2, 0, 0], [1, 1, 1]], atol=1e-16)
        np.testing.assert_allclose(gated['csr_weight'], np.exp(-.5), atol=1e-15)
        self.assertAlmostEqual(stats['row_mass_quantiles'][-1], np.exp(-.5))
        self.assertFalse(stats['renormalized'])
        self.assertTrue(stats['correct_matrix'])
        self.assertEqual(stats['sigma_rgb'], .1)
        np.testing.assert_array_equal(g['csr_weight'], [1., 1.])
        np.testing.assert_allclose(op.pool_rgb(rgb.astype(np.float32), g['inverse'], g['node_count']), color)
        for bad in (rgb.astype(np.float64), np.full((4, 3), 256, np.float32), np.full((4, 3), np.nan, np.float32)):
            with self.assertRaises(ValueError):
                op.pool_rgb(bad, g['inverse'], g['node_count'])
        with self.assertRaises(ValueError):
            op.pool_rgb(rgb, g['inverse'], g['node_count'] + 1)

    def test_cross_color_attenuates_without_renormalizing(self):
        g = graph()
        color = np.asarray([[0, 0, 0], [0, 0, 0], [255, 255, 255], [0, 0, 0]], np.uint8)
        gated, _, _ = op.gated_graph(g, color)
        mat, _, mass = op.matrix_from_graph(gated)
        np.testing.assert_allclose(gated['csr_weight'], np.exp(-3 / (2 * .1 ** 2)), rtol=1e-14)
        self.assertLess(mass[0], 1e-60)
        self.assertLess(mass[1], 1e-60)
        node = ref.pool_probability(probability(4), g['inverse'], g['node_count'])
        result = op.propagate(node, gated)
        np.testing.assert_allclose(result['node_prob'][:2], node[:2], atol=1e-15)
        self.assertTrue(np.all(result['node_prob'][:, 2:] == 0))
        self.assertTrue(np.all(mat.data < 1))

    def test_no_edges_zero_message_and_isolated_preserve_anchor(self):
        g = graph()
        g.update(csr_indptr=np.zeros(4, np.int64), csr_indices=np.empty(0, np.int64),
                 csr_weight=np.empty(0, np.float64), isolated_mask=np.ones(3, bool))
        gated, _, stats = op.gated_graph(g, np.zeros((4, 3), np.uint8))
        raw = probability(4).astype(np.float32)
        node = ref.pool_probability(raw, g['inverse'], g['node_count'])
        result = op.propagate(node, gated)
        lifted = op.lift_probability(raw, g['inverse'], result['message'], gated['isolated_mask'])
        self.assertEqual(lifted.dtype, raw.dtype)
        self.assertEqual(lifted.tobytes(), raw.tobytes())
        self.assertEqual(stats['directed_edges'], 0)
        g = graph()
        gated, _, _ = op.gated_graph(g, np.zeros((4, 3), np.uint8))
        q = probability(4)
        q[3, 0] += 1e-7
        result = op.propagate(ref.pool_probability(q, g['inverse'], g['node_count']), gated)
        lifted = op.lift_probability(q, g['inverse'], result['message'], gated['isolated_mask'])
        self.assertEqual(lifted[3].tobytes(), q[3].tobytes())
        self.assertTrue(np.all(lifted[:, 2:] == 0))

    def test_equal_color_reproduces_reference_operator(self):
        g = graph()
        gated, _, _ = op.gated_graph(g, np.zeros((4, 3), np.uint8))
        q = probability(4)
        node = ref.pool_probability(q, g['inverse'], g['node_count'])
        old = ref.propagate(node, g, 2., 10)
        new = op.propagate(node, gated)
        np.testing.assert_array_equal(new['node_prob'], old['node_prob'])
        np.testing.assert_array_equal(new['message'], old['message'])
        np.testing.assert_array_equal(op.lift_probability(q, g['inverse'], new['message'], gated['isolated_mask']),
                                      ref.lift_probability(q, g['inverse'], old['message'], 2., g['isolated_mask']))

    def test_reject_non_substochastic_matrix(self):
        g = graph()
        gated, _, _ = op.gated_graph(g, np.zeros((4, 3), np.uint8))
        gated['csr_weight'][0] = 1.01
        with self.assertRaisesRegex(ValueError, 'substochastic'):
            op.propagate(ref.pool_probability(probability(4), g['inverse'], g['node_count']), gated)


if __name__ == '__main__':
    unittest.main(verbosity=2)
