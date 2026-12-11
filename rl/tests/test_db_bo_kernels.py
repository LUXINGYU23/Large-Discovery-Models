import math

import numpy as np
import pytest
from ldm_tts.contracts import Candidate
from ldm_tts.optimization.records import BOObservation, SurrogateVector

from ldm_rl.cases.gp import ModularGPSelector, ModularGPSurrogate, kernel_matrix
from ldm_rl.reward.gp_joint import gp_joint
from ldm_rl.reward.qei import qei
from ldm_rl.reward.rewards import reward_marginal, reward_single


@pytest.mark.parametrize('spec', [
    {'type': 'rbf', 'lengthscale': 1.2},
    {'type': 'matern52', 'lengthscale': 1.2},
    {'type': 'ard_matern52', 'lengthscales': [1.2, 0.7, 2.0]},
    {'type': 'categorical', 'lengthscale': 1.2},
    {'type': 'tanimoto'},
    {'type': 'additive', 'components': [
        {'type': 'tanimoto', 'dims': [0, 1], 'weight': 0.3},
        {'type': 'matern52', 'dims': [2], 'lengthscale': 1.0, 'weight': 0.7}]},
])
def test_kernel_psd(spec):
    x = np.array([[0, 0, 0], [1, 0, 2], [1, 1, 3], [0, 1, 1]], dtype=float)
    k = kernel_matrix(x, x, spec)
    np.testing.assert_allclose(k, k.T, atol=1e-14)
    assert np.linalg.eigvalsh(k).min() > -1e-12
    if spec['type'] == 'tanimoto':
        assert k[0, 0] == 1.0


def test_categorical_large_matches_small_chunks():
    x = np.arange(160 * 400).reshape(160, 400) % 7
    actual = kernel_matrix(x, x, {'type': 'categorical', 'lengthscale': 0.8})
    expected = np.exp(-np.mean(x[:20, None, :] != x[None, :, :], axis=2) / 0.8)
    np.testing.assert_allclose(actual[:20], expected, atol=1e-15)


@pytest.mark.parametrize('kind,cat,tan,cont,groups', [
    ('matern52', (), (), (0, 1, 2), ()),
    ('ard_matern52', (), (), (0, 1, 2), ()),
    ('tanimoto', (), (0, 1, 2), (), ()),
    ('categorical', (0, 1, 2), (), (), ()),
    ('additive_tanimoto_matern52', (), (0, 1), (2,), ()),
    ('additive_cat_matern52', (0, 1), (), (2,), ()),
    ('additive_tanimoto_cat_matern52', (0,), (1,), (2,), ()),
    ('grouped_ard_matern52', (), (), (0, 1, 2), ((0, 2), (1,))),
])
def test_gp_snapshot_matches_direct_posterior(kind, cat, tan, cont, groups):
    x = np.array([[0, 0, 1], [1, 0, 2], [0, 1, 3], [1, 1, 4]], dtype=float)
    obs = [BOObservation.scalar(str(i), y, row) for i, (row, y) in enumerate(zip(x, [0., 1., -1., 2.]))]
    gp = ModularGPSurrogate(obs, kernel_kind=kind, categorical_dims=cat, tanimoto_dims=tan,
                            continuous_dims=cont, continuous_groups=groups)
    assert gp.ready
    for dim in cat + tan:
        assert gp.x_mean[dim] == 0 and gp.x_std[dim] == 1
    z = (x - gp.x_mean) / gp.x_std
    cross = kernel_matrix(z, gp.Xz, gp.kernel)
    projected = np.linalg.solve(gp.L, cross.T)
    mean = gp.y_mean + cross @ gp.alpha * gp.y_std
    cov = (kernel_matrix(z, z, gp.kernel) - projected.T @ projected) * gp.y_std ** 2
    actual_mean, actual_cov = gp_joint({'available': True, **gp.snapshot_fields()}, x)
    np.testing.assert_allclose(actual_mean, mean, atol=1e-12, rtol=0)
    np.testing.assert_allclose(actual_cov, cov, atol=1e-12, rtol=0)
    assert math.isfinite(qei(actual_mean, actual_cov, 0., np.ones((10, len(x)))))
    snapshot = {'snapshot_id': 'test', 'incumbent': {'I_t': 0.},
                'gp': {'available': True, **gp.snapshot_fields()}}
    episodes = [{'episode_id': str(i), 'status': 'ok',
                 'admission': [{'canonical_id': str(i), 'reason': None}],
                 'features_by_canonical_id': {str(i): x[i].tolist()}} for i in range(2)]
    assert math.isfinite(reward_single(snapshot, episodes[0], n_mc=32, seed=4).value)
    assert all(math.isfinite(r.value) for r in reward_marginal(snapshot, episodes, n_mc=32, seed=4))
    if groups:
        scales = gp.kernel['components'][0]['lengthscales']
        assert scales[0] == scales[2]


@pytest.mark.parametrize('name', ['ucb_kb', 'ei_kb', 'ts_batch'])
def test_duplicate_candidates_deterministic(name):
    selector = ModularGPSelector(objective_name='objective', direction='maximize', kernel_kind='matern52',
                                 continuous_dims=(0,), feature_version='v1', name=name, seed=5)
    selector.fit([BOObservation.scalar('a', 0., [0.], feature_version='v1'),
                  BOObservation.scalar('b', 1., [1.], feature_version='v1')])
    candidates = [Candidate(str(i), '{}', str(i)) for i in range(40)]
    representations = {c.candidate_id: SurrogateVector((0.5,), 'v1', c.candidate_id) for c in candidates}
    result = selector.select(candidates, representations, count=32, round_idx=2)
    assert result == selector.select(candidates, representations, count=32, round_idx=2)
    assert len(set(result.selected_candidate_ids)) == 32
    assert all(math.isfinite(p.acquisition_score) for p in result.predictions)


def test_ei_predictions_report_ei_for_unselected_candidates():
    selector = ModularGPSelector(objective_name='objective', direction='maximize', kernel_kind='matern52',
                                 continuous_dims=(0,), feature_version='v1', name='ei_kb')
    selector.fit([BOObservation.scalar('a', 0., [0.], feature_version='v1'),
                  BOObservation.scalar('b', 1., [1.], feature_version='v1')])
    candidates = [Candidate(str(i), '{}', str(i)) for i in range(3)]
    representations = {c.candidate_id: SurrogateVector((float(c.candidate_id) / 2,), 'v1', c.candidate_id)
                       for c in candidates}
    result = selector.select(candidates, representations, count=1)
    for prediction in result.predictions:
        improvement = prediction.scalar_mean - 1.0
        std = prediction.scalar_std
        z = improvement / std
        expected = improvement * 0.5 * (1 + math.erf(z / math.sqrt(2)))
        expected += std * math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
        assert prediction.acquisition_score == pytest.approx(expected)


def test_additive_molecular_groups_are_distinct_and_serializable():
    x = np.array([[0, 0, 0., 1., 10.], [1, 0, 1., 0., 20.],
                  [0, 1, 2., 1., 30.], [1, 1, 0., 2., 40.]])
    obs = [BOObservation.scalar(str(i), y, row) for i, (row, y) in enumerate(zip(x, [0., 1., 2., -1.]))]
    gp = ModularGPSurrogate(obs, kernel_kind='additive_tanimoto_matern52', tanimoto_dims=(0, 1),
                            continuous_dims=(2, 3, 4), continuous_groups=((2, 3), (4,)))
    components = gp.snapshot_fields()['kernel']['components']
    assert [c['type'] for c in components] == ['tanimoto', 'matern52', 'matern52']
    assert [c['dims'] for c in components] == [[0, 1], [2, 3], [4]]
    z = (x - gp.x_mean) / gp.x_std
    cross = kernel_matrix(z, gp.Xz, gp.kernel)
    projected = np.linalg.solve(gp.L, cross.T)
    expected_mean = gp.y_mean + cross @ gp.alpha * gp.y_std
    expected_cov = (kernel_matrix(z, z, gp.kernel) - projected.T @ projected) * gp.y_std ** 2
    actual_mean, actual_cov = gp_joint({'available': True, **gp.snapshot_fields()}, x)
    np.testing.assert_allclose(actual_mean, expected_mean, rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual_cov, expected_cov, rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match='partition'):
        ModularGPSurrogate(obs, kernel_kind='additive_tanimoto_matern52', tanimoto_dims=(0, 1),
                           continuous_dims=(2, 3, 4), continuous_groups=((2, 3), (3, 4)))


@pytest.mark.parametrize('cat,groups', [
    ((0,), (tuple(range(1, 6)), tuple(range(6, 11)))),
    (tuple(range(10)), (tuple(range(10, 14)), tuple(range(14, 17)), tuple(range(17, 22)),
                        tuple(range(22, 24)), tuple(range(24, 28)))),
])
def test_additive_categorical_grouped_replay(cat, groups):
    cont = tuple(i for group in groups for i in group)
    x = np.array([[float((i + j) % 3) for j in range(len(cat) + len(cont))] for i in range(4)])
    obs = [BOObservation.scalar(str(i), float(i % 3), row) for i, row in enumerate(x)]
    gp = ModularGPSurrogate(obs, kernel_kind='additive_cat_grouped_ard_matern52',
                            categorical_dims=cat, continuous_dims=cont, continuous_groups=groups)
    assert [c['type'] for c in gp.kernel['components']] == ['categorical', 'ard_matern52']
    z = (x - gp.x_mean) / gp.x_std
    cross = kernel_matrix(z, gp.Xz, gp.kernel)
    projected = np.linalg.solve(gp.L, cross.T)
    expected_mean = gp.y_mean + cross @ gp.alpha * gp.y_std
    expected_cov = (kernel_matrix(z, z, gp.kernel) - projected.T @ projected) * gp.y_std ** 2
    mean, cov = gp_joint({'available': True, **gp.snapshot_fields()}, x)
    np.testing.assert_allclose(mean, expected_mean, rtol=0, atol=1e-12)
    np.testing.assert_allclose(cov, expected_cov, rtol=0, atol=1e-12)
    for bad in (groups[:-1], groups + ((),), groups + (groups[0],)):
        with pytest.raises(ValueError, match='partition'):
            ModularGPSurrogate(obs, kernel_kind='additive_cat_grouped_ard_matern52',
                               categorical_dims=cat, continuous_dims=cont, continuous_groups=bad)
