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


def test_d609_joint_posterior_matches_marginals():
    import json

    from ldm_tts.contracts import RawProposal

    from ldm_rl.cases.d609.plugin import D609Domain, D609Encoder

    domain, encoder = D609Domain(), D609Encoder()
    sequences = ('SSSSSSSSSSS', 'TSSSSSSSSSS', 'NSSSSSSSSSS', 'QSSSSSSSSSS', 'GSSSSSSSSSS')
    candidates = [domain.admit(RawProposal(json.dumps({'peptide_11': seq}), 'test')) for seq in sequences]
    features = [encoder.encode(c) for c in candidates]
    history = [BOObservation(c.candidate_id, (float(i - 2),), features[i]) for i, c in enumerate(candidates[:4])]
    gp = AdditiveGPSurrogate(history, categorical_dims=range(11), continuous_dims=range(11, 236),
                             feature_version=encoder.version)
    assert gp.ready
    queries = [features[0].values, features[4].values, features[4].values]
    mean, covariance = gp_joint({'available': True, **gp.snapshot_fields()}, queries)
    for i, vector in enumerate(queries):
        prediction = gp.predict_record(str(i), vector)
        assert abs(prediction.scalar_mean - mean[i]) < 1e-10
        assert abs(prediction.scalar_std ** 2 - covariance[i, i]) < 1e-10
    assert covariance[1, 2] == covariance[1, 1]


def test_kb_hallucination_changes_second_pick_and_deduplicates():
    selector = HybridGPSelector(objective_name='score', direction='maximize', categorical_dims=[0],
                                continuous_dims=[1], feature_version='v', pool_size=10, beta=4)
    candidates = [SimpleNamespace(candidate_id=key) for key in ('a', 'a', 'b', 'c')]
    vectors = {key: SurrogateVector((0., 0.), 'v', key, {'representable': True}) for key in ('a', 'b', 'c')}
    cold = selector.select(candidates, vectors, count=4)
    assert len(cold.selected_candidate_ids) == len(set(cold.selected_candidate_ids)) == 3
    selector.fit(observations())
    grid = [(float(cat), float(value)) for cat in (0, 1) for value in np.linspace(-2, 8, 21)]
    mean, covariance = gp_joint({'available': True, **selector.gp.snapshot_fields()}, grid)
    scores = mean + selector.beta * np.sqrt(np.diag(covariance))
    noise = selector.gp.kernel['noise'] * selector.gp.y_std ** 2
    pair = None
    for i in range(len(grid)):
        for j in range(len(grid)):
            denom = covariance[i, i] + noise
            second_i = mean[i] + selector.beta * math.sqrt(max(covariance[i, i] - covariance[i, i] ** 2 / denom, 0))
            second_j = mean[j] + selector.beta * math.sqrt(max(covariance[j, j] - covariance[j, i] ** 2 / denom, 0))
            if scores[i] > scores[j] + 1e-8 and second_j > second_i + 1e-8:
                pair = grid[i], grid[j]
                break
        if pair:
            break
    assert pair is not None
    vectors = {key: SurrogateVector(pair[0] if key in ('a', 'b') else pair[1], 'v', key,
                                    {'representable': True}) for key in ('a', 'b', 'c')}
    selector.name = 'ucb_topk'
    assert selector.select(candidates, vectors, count=2).selected_candidate_ids == ('a', 'b')
    selector.name = 'ucb_kb'
    assert selector.select(candidates, vectors, count=2).selected_candidate_ids == ('a', 'c')
