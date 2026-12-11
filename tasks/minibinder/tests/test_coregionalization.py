"""Check cross-output covariance, mixed evidence derivatives and sign recovery."""

import unittest

import numpy as np

from tasks.minibinder.repro.legacy.coregionalization import Coregionalization, correlations_and_jacobian
from tasks.minibinder.repro.legacy.coregionalization_fit import EvidenceWorld, fit_coregionalization
from tasks.minibinder.bo.modeling.kernels import SequenceKernel
from tasks.minibinder.bo.modeling.observations import Datum
from tasks.minibinder.repro.legacy.models import MixedSequenceGP
from tasks.minibinder.core.schedule import AFFINITY, FAST


class ToyFamilyKernel:
    def matrix(self, left, right):
        return np.array([[1.0 if x == y else 0.9 if x.split("/")[0] == y.split("/")[0] else 0.0
                          for y in right] for x in left])


class CoregionalizationTests(unittest.TestCase):
    def test_psd_for_arbitrary_number_of_components(self):
        kernel = SequenceKernel("kmer", {})
        sequences = ["A" * 40, "A" * 38 + "KL", "V" * 25 + "H" * 15, "V" * 84 + "W" * 16]
        channels = [0, 1, 2, 0]
        base = kernel.matrix(sequences, sequences)
        for q in range(1, 5):
            profile = Coregionalization((1, 2, 4, 8)[:q], ((0.6, -0.5, 0.4),) * q)
            self.assertGreater(min(np.linalg.eigvalsh(profile.covariance(base, channels, channels))), -1e-10)
            np.testing.assert_allclose(profile.covariance(base, channels, channels).diagonal(), 1.0)

    def test_rectangular_mixed_evidence_gradient(self):
        x = ["A" * 40, "A" * 36 + "KLMN", "A" * 34 + "LKMNFF", "V" * 40, "V" * 37 + "HIF"]
        observations = [Datum(x[0], FAST, 1), Datum(x[1], AFFINITY, lower=0.1, upper=0.8),
                        Datum(x[2], AFFINITY, 0.3), Datum(x[3], AFFINITY, upper=-0.2)]

        def objective(flat):
            values, jacobians = zip(*(correlations_and_jacobian(p) for p in flat[:6].reshape(-1, 3)))
            weights = (flat[-1], 1 - flat[-1])
            world = EvidenceWorld(SequenceKernel("kmer", {}), observations, {x[1]: 0.5, x[4]: -1.2}, (1, 2))
            loss, derivative, weight_gradient = world.evaluate(values, weights)
            jac = np.concatenate([row @ jacobian for row, jacobian in zip(derivative, jacobians)])
            return loss, np.r_[jac, weight_gradient[0] - weight_gradient[1]]

        point = np.array([0.2, -0.3, 0.1, 0.3, 0.2, -0.4, 0.65])
        step = 1e-4 * np.eye(len(point))
        numerical = [(objective(point + v)[0] - objective(point - v)[0]) / 2e-4 for v in step]
        np.testing.assert_allclose(objective(point)[1], numerical, atol=2e-4)

    def test_sign_recovery_with_disjoint_assays_and_missing_compute(self):
        rng = np.random.default_rng(42)
        labels, scores = [], {}
        for i, truth in enumerate(rng.normal(size=38)):
            labels.append(Datum(f"{i}/fast", FAST, float(truth + rng.normal(0, 0.15) > 0)))
            labels.append(Datum(f"{i}/affinity", AFFINITY, truth + rng.normal(0, 0.15)))
            if i % 5:
                scores[f"{i}/affinity"] = -truth + rng.normal(0, 0.1)

        for powers in ((1,), (1, 2), (1, 2, 4)):
            with self.subTest(powers=powers):
                kernel = ToyFamilyKernel()
                world = EvidenceWorld(kernel, labels, scores, powers)
                profile, _ = fit_coregionalization([world], Coregionalization.independent(powers), 1.0)
                mean_corr = np.average(profile.matrices(), weights=profile.component_weights, axis=0)
                self.assertGreater(mean_corr[0, 1], 0.2)
                self.assertLess(mean_corr[1, 2], -0.4)
                gp = MixedSequenceGP("shared", kernel, scores, coregionalization=profile)
                gp.fit([row for row in labels if row.channel == FAST])
                mean, cov = gp.joint([("1/affinity", AFFINITY), ("2/affinity", AFFINITY)])
                self.assertTrue(np.all(np.isfinite(mean)))
                self.assertGreater(np.linalg.eigvalsh(cov).min(), 0)
