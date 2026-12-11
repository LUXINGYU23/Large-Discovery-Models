"""Exercise mixed observations and sequence-only covariances with synthetic inputs."""

import unittest
from types import SimpleNamespace

import numpy as np

from tasks.minibinder.bo.modeling.features import SequenceFeatures
from tasks.minibinder.bo.modeling.kernels import SequenceKernel
from tasks.minibinder.bo.modeling.observations import Datum, assay_datum
from tasks.minibinder.repro.legacy.models import MixedSequenceGP, interval_likelihood
from tasks.minibinder.core.schedule import AFFINITY, FAST


class SequenceModels(unittest.TestCase):
    def setUp(self):
        self.short = "A" * 40
        self.variant = self.short[:-1] + "G"
        self.long = "A" * 99 + "C"
        self.sequences = [self.short, self.variant, self.long]
        self.features = {
            self.short: SequenceFeatures(embedding=(1, 0), scaffold_id="family", alignment=self.short),
            self.variant: SequenceFeatures(embedding=(0.9, 0.1), scaffold_id="family", alignment=self.variant),
            self.long: SequenceFeatures(embedding=(0, 1)),
        }

    def test_variable_length_and_local_covariances(self):
        for name in ("kmer", "embedding_rbf", "kmer_tk", "embedding_tk", "subsequence"):
            with self.subTest(name=name):
                kernel = SequenceKernel(name, self.features)
                matrix = kernel.matrix(self.sequences, self.sequences)
                np.testing.assert_allclose(matrix, matrix.T)
                np.testing.assert_allclose(matrix.diagonal(), kernel.diagonal(self.sequences))
                self.assertGreaterEqual(np.linalg.eigvalsh(matrix).min(), -1e-9)
        global_matrix = SequenceKernel("kmer", self.features).matrix(self.sequences, self.sequences)
        local_matrix = SequenceKernel("kmer_tk", self.features).matrix(self.sequences, self.sequences)
        self.assertGreater(local_matrix[0, 1], global_matrix[0, 1])
        np.testing.assert_allclose(local_matrix[2], global_matrix[2])
        with self.assertRaisesRegex(ValueError, "requires a frozen embedding"):
            SequenceKernel("embedding_rbf", {}).matrix([self.short], [self.long])

    def test_qc_and_kd_bounds_preserve_types(self):
        def decoded(assay, **receipt):
            return assay_datum(SimpleNamespace(
                candidate=SimpleNamespace(payload={"sequence": self.short}),
                evaluation=SimpleNamespace(status="succeeded", metadata={"receipt": {"assay": assay, **receipt}}),
            ))

        self.assertIsNone(decoded(FAST, outcome="qc_failed"))
        self.assertEqual(decoded(FAST, outcome="valid", measurement={"binding_detected": False}).value, 0)
        bounds = decoded(AFFINITY, outcome="valid", measurement={
            "kd": {"lower": 1, "upper": 100, "unit": "nM", "relation": "interval"},
        })
        self.assertEqual((bounds.lower, bounds.upper), (0, 2))
        for relation, expected_bounds in [("gt", (-np.inf, 1)), ("le", (1, np.inf))]:
            datum = decoded(AFFINITY, outcome="valid", measurement={
                "kd": {"value": 10, "unit": "nM", "relation": relation},
            })
            self.assertEqual((datum.lower, datum.upper), expected_bounds)

    def test_independence_transfer_and_missing_score(self):
        kernel = SequenceKernel("kmer", {})
        fast = [Datum(self.short, FAST, 1)]
        independent = MixedSequenceGP("independent", kernel, {}).fit(fast)
        shared = MixedSequenceGP("shared", kernel, {}).fit(fast)
        self.assertEqual(independent.predict([self.variant], AFFINITY)[0][0], 0)
        self.assertGreater(shared.predict([self.variant], AFFINITY)[0][0], 0)
        score = {self.short: -2, self.long: 2}
        calibrated = MixedSequenceGP("calibrated", kernel, score).fit(fast)
        self.assertIsNone(calibrated.calibration)
        simulated_kd = [Datum(self.short, AFFINITY, -1), Datum(self.long, AFFINITY, 1)]
        calibrated.fit(fast + simulated_kd)
        self.assertEqual(calibrated.mean([self.variant], AFFINITY)[0], calibrated.calibration[0])
        means, variances = calibrated.predict(self.sequences, AFFINITY)
        self.assertTrue(np.isfinite(means).all() and (variances > 0).all())
        shared_scored = MixedSequenceGP("shared", kernel, score).fit(fast)
        self.assertFalse(np.allclose(shared_scored.predict(self.sequences, AFFINITY)[0],
                                     shared.predict(self.sequences, AFFINITY)[0]))

    def test_censored_observations_fit_and_tail_likelihood_is_stable(self):
        kernel = SequenceKernel("kmer", {})
        model = MixedSequenceGP("independent", kernel, {}).fit([Datum(self.short, AFFINITY, lower=2, upper=3)])
        self.assertGreater(model.predict([self.short], AFFINITY)[0][0], 1)
        args = (np.array([-20.0, 20.0]), np.array([1.0, -np.inf]), np.array([2.0, 1.0]), 0.5)
        logp, gradient, curvature = interval_likelihood(*args)
        self.assertTrue(np.isfinite(logp).all() and (curvature > 0).all())
        plus = interval_likelihood(args[0] + 1e-4, *args[1:])[0]
        minus = interval_likelihood(args[0] - 1e-4, *args[1:])[0]
        np.testing.assert_allclose(gradient, (plus - minus) / 2e-4, rtol=1e-6)

    def test_an_all_negative_round_with_a_failed_compute_still_fits(self):
        scores = {self.short: .3, self.variant: .6}
        observations = [Datum(sequence, FAST, 0) for sequence in scores]
        model = MixedSequenceGP("shared", SequenceKernel("kmer", {}), scores).fit(observations)
        for channel in (FAST, AFFINITY):
            means, variances = model.predict(self.sequences, channel)
            self.assertTrue(np.isfinite(means).all() and (variances > 0).all())


if __name__ == "__main__":
    unittest.main()
