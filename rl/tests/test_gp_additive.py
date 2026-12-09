import math
from types import SimpleNamespace

import numpy as np
from ldm_tts.optimization.records import BOObservation, SurrogateVector

from ldm_rl.cases.gp import AdditiveGPSurrogate, HybridGPSelector, kernel_matrix
from ldm_rl.reward.gp_joint import gp_joint


def test_kernel_formulas():
    x, y = np.array([[0., 1.], [1., 1.]]), np.array([[1., 0.]])
    np.testing.assert_allclose(kernel_matrix(x, y, {'type': 'categorical', 'lengthscale': 2}),
                               np.exp(-np.array([[1.], [.5]]) / 2))
    np.testing.assert_allclose(kernel_matrix(x, y, {'type': 'rbf', 'lengthscale': 2}),
                               np.exp(-np.array([[2.], [1.]]) / 8))
    r = np.sqrt(np.array([[2.], [1.]])) / 2
    np.testing.assert_allclose(kernel_matrix(x, y, {'type': 'matern52', 'lengthscale': 2}),
                               (1 + np.sqrt(5) * r + 5 * r * r / 3) * np.exp(-np.sqrt(5) * r))


def observations():
    return [BOObservation(str(i), (float(i),), SurrogateVector((float(i % 2), float(i)), 'v', str(i),
                                                                 {'representable': True})) for i in range(5)]


def test_gp_snapshot_and_joint_agree():
    gp = AdditiveGPSurrogate(observations(), categorical_dims=[0], continuous_dims=[1], feature_version='v')
    assert gp.ready and gp.x_mean[0] == 0 and gp.x_std[0] == 1
    x = [[0., 1.5], [1., 2.5], [0., 1.5]]
    mean, cov = gp_joint({'available': True, **gp.snapshot_fields()}, x)
    for i, row in enumerate(x):
        pred = gp.predict_record(str(i), row)
        assert abs(pred.scalar_mean - mean[i]) < 1e-10
        assert abs(pred.scalar_std ** 2 - cov[i, i]) < 1e-10
    assert cov[0, 2] == cov[0, 0]


def test_selector_sign_exclusion_and_kb_determinism():
    selector = HybridGPSelector(objective_name='score', direction='minimize', categorical_dims=[0],
                                continuous_dims=[1], feature_version='v', pool_size=10, seed=3)
    invalid = BOObservation('bad', (float('nan'),), SurrogateVector((0., 1.), 'v'))
    selector.fit([*observations(), invalid])
    assert selector.history_excluded == 1 and selector.history[3].scalar_score == -3
    candidates = [SimpleNamespace(candidate_id=str(i)) for i in range(5)]
    vectors = {o.candidate_id: o.feature for o in observations()}
    first = selector.select(candidates, vectors, count=3)
    assert first == selector.select(candidates, vectors, count=3)
    assert len(set(first.selected_candidate_ids)) == 3
    assert all(math.isfinite(p.scalar_mean) for p in first.predictions)
