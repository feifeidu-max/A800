#!/usr/bin/env python3
"""Six bounded synthetic CPU tests; no source model, dataset or real support fit."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '4'
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np
from scipy.special import logsumexp

SPEC = importlib.util.spec_from_file_location('n11_laplace_tested', Path(__file__).with_name('laplace.py'))
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def fixture(visits=8):
    rng = np.random.default_rng(442)
    base = rng.normal(scale=.35, size=(visits, 12, 2))
    novel = rng.normal(scale=.15, size=(visits, 45, 90))
    anchor = rng.normal(scale=.4, size=(visits, 57))
    rows = np.arange(visits, dtype=np.int64)
    labels = np.arange(visits, dtype=np.int64) % 57
    weights = np.linspace(.5, 1.5, visits)
    return base, novel, anchor, rows, labels, weights


def softmax(value):
    return np.exp(value - logsumexp(value, axis=-1, keepdims=True))


def dense_design(base, novel):
    # The tiny reference may materialize J; the production operator never does.
    result = np.zeros((len(base), 57, 92))
    result[:, :12, :2], result[:, 12:, 2:] = base, novel
    return result


class LaplaceTests(unittest.TestCase):
    def test_01_analytic_gradient_and_exact_joint_Hessian(self):
        args = fixture(5)
        eta = np.random.default_rng(51).normal(scale=.2, size=92)
        precision, step = 1.7, 2e-5
        value, gradient = M.objective_gradient(eta, *args, precision)
        numerical_gradient = np.empty(92)
        for column in range(92):
            offset = np.zeros(92); offset[column] = step
            plus = M.objective_gradient(eta + offset, *args, precision)[0]
            minus = M.objective_gradient(eta - offset, *args, precision)[0]
            numerical_gradient[column] = (plus - minus) / (2 * step)
        np.testing.assert_allclose(gradient, numerical_gradient, rtol=2e-7, atol=2e-9)
        design = dense_design(args[0], args[1])
        probability = softmax(args[2] + np.einsum('vck,k->vc', design, eta))
        expected = precision * np.eye(92)
        for j, (p, weight) in enumerate(zip(probability, args[5])):
            expected += weight * design[j].T @ (np.diag(p) - np.outer(p, p)) @ design[j]
        hessian = M.exact_hessian(eta, *args, precision)
        np.testing.assert_allclose(hessian, expected, rtol=2e-13, atol=3e-15)
        self.assertGreater(np.linalg.norm(hessian[:2, 2:]), 1e-5)
        self.assertGreaterEqual(np.linalg.eigvalsh(hessian).min(), precision - 1e-12)
        direction = np.random.default_rng(68).normal(size=92)
        gplus = M.objective_gradient(eta + step * direction, *args, precision)[1]
        gminus = M.objective_gradient(eta - step * direction, *args, precision)[1]
        np.testing.assert_allclose((gplus - gminus) / (2 * step), hessian @ direction, rtol=2e-8, atol=2e-10)
        self.assertTrue(np.isfinite(value))

    def test_02_MAP_converges_same_mean_and_strict_failures(self):
        args = fixture(10)
        initial = M.objective_gradient(np.zeros(92), *args, 1.)[0]
        fitted = M.fit_map(*args, 1.)
        self.assertTrue(fitted['converged'])
        self.assertLess(fitted['objective'], initial)
        self.assertLessEqual(fitted['maxabs_gradient'], 1e-5)
        np.testing.assert_allclose(fitted['hessian'] @ fitted['covariance'], np.eye(92), rtol=0, atol=2e-14)
        fitted_again = M.fit_map(*args, 1.)
        np.testing.assert_array_equal(fitted['eta'], fitted_again['eta'])
        prediction = M.posterior_predict(*args[:4], fitted['eta'])
        design = dense_design(args[0], args[1])
        expected = softmax(args[2] + np.einsum('vck,k->vc', design, fitted['eta']))
        np.testing.assert_allclose(prediction['prob'], expected, rtol=2e-15, atol=2e-16)
        for success, status, iterations in ((False, 1, 100), (True, 0, 1)):
            forged = SimpleNamespace(x=np.zeros(92), success=success, status=status, nit=iterations,
                                     nfev=1, message='synthetic termination')
            with mock.patch.object(M, 'minimize', return_value=forged):
                with self.assertRaises(M.FitFailure): M.fit_map(*args, 1.)
        np.testing.assert_array_equal(prediction['visits'], np.ones(10, dtype=np.int64))

    def test_03_visit_weight_division_and_source_anchor_aggregation(self):
        base, novel, z0, _, labels, weights = fixture(3)
        rows = np.array([0, 1, 0, 2, 1], np.int64)
        b, n, z = base[rows], novel[rows], z0[rows]
        eta = np.linspace(-.1, .1, 92)
        once = M.objective_gradient(eta, base, novel, z0, np.arange(3), labels, weights, 2.)
        duplicate = M.objective_gradient(eta, b, n, z, rows, labels, weights, 2.)
        np.testing.assert_allclose(once[0], duplicate[0], rtol=0, atol=1e-14)
        np.testing.assert_allclose(once[1], duplicate[1], rtol=0, atol=1e-15)
        np.testing.assert_allclose(M.exact_hessian(eta, b, n, z, rows, labels, weights, 2.),
                                   M.exact_hessian(eta, base, novel, z0, np.arange(3), labels, weights, 2.),
                                   rtol=0, atol=5e-15)
        anchor = M.posterior_predict(b, n, z, rows, np.zeros(92))
        np.testing.assert_allclose(anchor['visit_prob'], softmax(z), rtol=2e-15, atol=2e-16)
        np.testing.assert_allclose(anchor['prob'], softmax(z0), rtol=2e-15, atol=2e-16)
        np.testing.assert_array_equal(anchor['visits'], [2, 2, 1])
        # Differing visits must aggregate probabilities, not average logits.
        z = z.copy(); z[2, 0] += 4
        averaged = M.posterior_predict(b, n, z, rows, np.zeros(92))
        expected = (softmax(z)[0] + softmax(z)[2]) / 2
        np.testing.assert_allclose(averaged['prob'][0], expected, rtol=2e-15, atol=2e-16)
        self.assertGreater(np.max(np.abs(expected - softmax((z[0] + z[2]) / 2))), .01)
        # Scaling the likelihood is not silently undone by a weight normalization.
        value = M.objective_gradient(np.zeros(92), base, novel, z0, np.arange(3), labels, weights, 2.)[0]
        doubled = M.objective_gradient(np.zeros(92), base, novel, z0, np.arange(3), labels, weights * 2, 2.)[0]
        self.assertAlmostEqual(doubled, value * 2)

    def test_04_joint_Sobol_antithetic_same_mean_diagonal_basis(self):
        eta = np.linspace(-.2, .3, 92)
        covariance = np.eye(92)
        covariance[0, 2] = covariance[2, 0] = .8
        joint = M.parameter_samples(eta, covariance)
        diagonal = M.parameter_samples(eta, covariance, diagonal=True)
        self.assertEqual(joint.shape, (128, 92))
        np.testing.assert_allclose(joint[:64] + joint[64:], np.broadcast_to(2 * eta, (64, 92)), rtol=0, atol=8e-16)
        np.testing.assert_allclose(joint.mean(0), eta, rtol=0, atol=3e-16)
        np.testing.assert_array_equal(M.parameter_samples(eta, covariance), joint)
        np.testing.assert_allclose(np.cov(joint, rowvar=False)[0, 2], .8, rtol=0, atol=.2)
        self.assertLess(abs(np.cov(diagonal, rowvar=False)[0, 2]), .2)
        eps = M.sobol_normals()
        np.testing.assert_allclose(diagonal, eta + eps * np.sqrt(np.diag(covariance)), rtol=0, atol=1e-15)
        self.assertFalse(np.allclose(np.diag(covariance), 1 / np.diag(np.linalg.inv(covariance))))
        base = np.zeros((1, 12, 2)); novel = np.zeros((1, 45, 90)); z0 = np.zeros((1, 57))
        base[0, 0, 0], novel[0, 0, 0] = 3., 3.
        predicted = M.posterior_predict(base, novel, z0, np.array([0]), eta, covariance)
        design = dense_design(base, novel)
        direct = softmax(z0[None, :, :] + np.einsum('vck,sk->svc', design, joint)).mean(0)
        np.testing.assert_allclose(predicted['prob'], direct, rtol=3e-15, atol=2e-16)
        diagonal_pred = M.posterior_predict(base, novel, z0, np.array([0]), eta, covariance, diagonal=True)
        self.assertGreater(np.max(np.abs(predicted['prob'] - diagonal_pred['prob'])), .001)
        # Large independent Gaussian reference checks predictive correlation on this tiny synthetic case.
        reference_rng = np.random.default_rng(512)
        sampled = eta + reference_rng.standard_normal((20000, 92)) @ np.linalg.cholesky(covariance).T
        reference = softmax(z0 + np.einsum('vck,sk->svc', design, sampled)).mean(0)
        np.testing.assert_allclose(predicted['prob'], reference, rtol=0, atol=.035)

    def test_05_same_parameter_draws_across_visits_and_chunk_boundaries(self):
        base, novel, z0, rows, _, _ = fixture(4)
        covariance = .2 * np.eye(92); covariance[0, 4] = covariance[4, 0] = .05
        eta = np.linspace(-.1, .1, 92)
        inputs = base.copy(), novel.copy(), z0.copy(), rows.copy(), eta.copy(), covariance.copy()
        with mock.patch.object(M, 'CHUNK', 2): small = M.posterior_predict(base, novel, z0, rows, eta, covariance)
        with mock.patch.object(M, 'CHUNK', 256): large = M.posterior_predict(base, novel, z0, rows, eta, covariance)
        np.testing.assert_allclose(small['prob'], large['prob'], rtol=2e-15, atol=2e-16)
        for old, current in zip(inputs, (base, novel, z0, rows, eta, covariance)):
            np.testing.assert_array_equal(old, current)
        duplicated = M.posterior_predict(base[[0, 0]], novel[[0, 0]], z0[[0, 0]], np.array([0, 1]), eta, covariance)
        np.testing.assert_array_equal(duplicated['visit_prob'][0], duplicated['visit_prob'][1])

    def test_06_validation_deadlines_SPD_and_Python38(self):
        args = fixture(3)
        for precision in (0, -1, True, np.nan):
            with self.assertRaises(ValueError): M.fit_map(*args, precision)
        bad = list(args); bad[5] = np.zeros(3)
        with self.assertRaises(ValueError): M.fit_map(*bad, 1.)
        bad = list(args); bad[3] = np.array([0, 2, 2])
        with self.assertRaises(ValueError): M.fit_map(*bad, 1.)
        def expired(): raise TimeoutError('synthetic caller deadline')
        with self.assertRaises(TimeoutError): M.fit_map(*args, 1., deadline_check=expired)
        with self.assertRaises(TimeoutError): M.posterior_predict(*args[:4], np.zeros(92), deadline_check=expired)
        covariance = np.eye(92); covariance[0, 0] = 0
        with self.assertRaises(M.FitFailure): M.parameter_samples(np.zeros(92), covariance)
        with self.assertRaises(M.FitFailure): M.parameter_samples(np.zeros(92), covariance, diagonal=True)
        with self.assertRaises(ValueError): M.posterior_predict(*args[:4], np.zeros(92), diagonal=True)
        with mock.patch.object(M.np.linalg, 'cholesky', side_effect=np.linalg.LinAlgError('synthetic SPD failure')):
            with self.assertRaises(M.FitFailure): M.exact_hessian(np.zeros(92), *args, 1.)
        for path in (Path(M.__file__), Path(__file__)):
            text = path.read_text(encoding='utf-8'); ast.parse(text, feature_version=(3, 8))
            if path == Path(M.__file__): self.assertLessEqual(len(text.splitlines()), 300)
        self.assertNotIn('torch', M.__dict__)
        self.assertEqual(M.OPTIONS, dict(maxiter=100, gtol=1e-6, ftol=1e-12))
        self.assertEqual((M.SAMPLES, M.SEED, M.CHUNK), (128, 20261107, 256))


if __name__ == '__main__':
    unittest.main()
