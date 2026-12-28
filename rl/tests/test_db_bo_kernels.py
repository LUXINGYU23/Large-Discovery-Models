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


def test_tanimoto_zero_vector_is_positive_semidefinite():
    x = np.array([[0., 0.], [1., 0.], [0., 1.]])
    k = kernel_matrix(x, x, {'type': 'tanimoto'})
    assert np.linalg.eigvalsh(k).min() >= -1e-12
    np.testing.assert_array_equal(k[0], [1., 0., 0.])
    np.testing.assert_array_equal(k[:, 0], [1., 0., 0.])


def _reference_d609_fit(x, y):
    import itertools

    mean = np.r_[np.zeros(11), x[:, 11:].mean(axis=0)]
    scale = np.r_[np.ones(11), np.maximum(x[:, 11:].std(axis=0), 0.2)]
    z = (x - mean) / scale
    y_mean, y_scale = y.mean(), y.std() + 1e-9
    yz = (y - y_mean) / y_scale
    cat, cont = z[:, :11], z[:, 11:]
    mismatch = np.mean(cat[:, None, :] != cat[None, :, :], axis=2)
    sq = np.sum(cont * cont, axis=1)
    distance = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * cont @ cont.T, 0))
    bounds = [[math.log(0.03), math.log(30)], [math.log(0.1), math.log(200)],
              [-5, 5], [math.log(1e-5), 0]]

    def objective(p):
        lc, lr, w, noise = np.exp(p[0]), np.exp(p[1]), 1 / (1 + np.exp(-p[2])), np.exp(p[3])
        r = distance / lr
        k = w * np.exp(-mismatch / lc) + (1 - w) * (1 + np.sqrt(5) * r + 5 / 3 * r * r) * np.exp(-np.sqrt(5) * r)
        for jitter in (1e-8, 1e-7, 1e-6, 1e-5):
            try:
                chol = np.linalg.cholesky(k + (noise + jitter) * np.eye(len(x)))
                alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, yz))
                return -0.5 * yz @ alpha - np.log(np.diag(chol)).sum(), chol, alpha
            except np.linalg.LinAlgError:
                continue
        return -np.inf, None, None

    best, best_value = None, -np.inf
    for lc, lr, w, noise in itertools.product((0.1, 1., 10.), (2., 15., 80.), (0.2, 0.8), (1e-4, 0.1)):
        p = np.array([np.log(lc), np.log(lr), np.log(w / (1 - w)), np.log(noise)])
        value = objective(p)[0]
        if value > best_value:
            best, best_value = p, value
    step = np.array([1., 1., 1., 1.5])
    for _ in range(5):
        for dim in range(4):
            for sign in (-1, 1):
                trial = best.copy()
                trial[dim] = np.clip(trial[dim] + sign * step[dim], *bounds[dim])
                value = objective(trial)[0]
                if value > best_value:
                    best, best_value = trial, value
        step *= 0.5
    _, chol, alpha = objective(best)
    lc, lr, w, noise = np.exp(best[0]), np.exp(best[1]), 1 / (1 + np.exp(-best[2])), np.exp(best[3])
    spec = {'type': 'additive', 'noise': noise, 'components': [
        {'type': 'categorical', 'dims': list(range(11)), 'lengthscale': lc, 'weight': w},
        {'type': 'matern52', 'dims': list(range(11, x.shape[1])), 'lengthscale': lr, 'weight': 1 - w}]}
    return mean, scale, z, y_mean, y_scale, chol, alpha, spec


def test_d609_fit_matches_original_search_and_joint_posterior():
    from ldm_rl.cases.gp import AdditiveGPSurrogate, HybridGPSelector

    rng = np.random.default_rng(142)
    x = np.hstack((rng.integers(0, 20, size=(80, 11)), rng.normal(size=(80, 225))))
    y = rng.normal(size=80)
    queries = np.hstack((rng.integers(0, 20, size=(4, 11)), rng.normal(size=(4, 225))))
    obs = [BOObservation.scalar(str(i), float(y[i]), row, feature_version='v1') for i, row in enumerate(x)]
    gp = AdditiveGPSurrogate(obs, categorical_dims=range(11), continuous_dims=range(11, 236), feature_version='v1')
    x_mean, x_scale, z, y_mean, y_scale, chol, alpha, spec = _reference_d609_fit(x, y)
    for actual, expected in zip(gp.kernel['components'], spec['components'], strict=True):
        np.testing.assert_allclose([actual['lengthscale'], actual['weight']],
                                   [expected['lengthscale'], expected['weight']], rtol=0, atol=1e-10)
    assert gp.kernel['noise'] == pytest.approx(spec['noise'], abs=1e-10, rel=0)
    cross = kernel_matrix((queries - x_mean) / x_scale, z, spec)
    projected = np.linalg.solve(chol, cross.T)
    expected_mean = y_mean + cross @ alpha * y_scale
    expected_std = np.sqrt(np.maximum(1 - np.sum(projected ** 2, axis=0), 1e-9)) * y_scale
    selector = HybridGPSelector(objective_name='score', direction='maximize', categorical_dims=range(11),
                                continuous_dims=range(11, 236), feature_version='v1')
    selector.fit(obs)
    candidates = [Candidate(str(i), '{}', str(i)) for i in range(len(queries))]
    reps = {c.candidate_id: SurrogateVector(tuple(queries[i]), 'v1', c.candidate_id)
            for i, c in enumerate(candidates)}
    result = selector.select(candidates, reps, count=2)
    mean, cov = gp_joint({'available': True, **gp.snapshot_fields()}, queries)
    fast_mean, fast_cov = gp_joint(gp._fast_gp_dict(), queries)
    np.testing.assert_allclose(mean, expected_mean, rtol=0, atol=1e-10)
    np.testing.assert_allclose(np.sqrt(np.diag(cov)), expected_std, rtol=0, atol=1e-10)
    np.testing.assert_allclose(fast_mean, mean, rtol=0, atol=1e-10)
    np.testing.assert_allclose(fast_cov, cov, rtol=0, atol=1e-10)
    for i, pred in enumerate(result.predictions):
        direct = gp.predict_record(str(i), queries[i])
        np.testing.assert_allclose([direct.scalar_mean, direct.scalar_std, pred.scalar_mean, pred.scalar_std],
                                   [mean[i], np.sqrt(cov[i, i]), mean[i], np.sqrt(cov[i, i])], rtol=0, atol=1e-10)


@pytest.mark.parametrize('name', ['ucb_kb', 'ei_kb', 'ts_batch', 'ucb_topk'])
def test_grouped_ard_selector_predictions(name):
    selector = ModularGPSelector(objective_name='score', direction='maximize',
                                 kernel_kind='additive_cat_grouped_ard_matern52', categorical_dims=(0,),
                                 continuous_dims=(1, 2, 3), continuous_groups=((1, 3), (2,)),
                                 feature_version='v1', name=name)
    x = np.array([[0, 1, 2, 3], [1, 2, 0, 2], [2, 0, 1, 4], [0, 3, 4, 0]], dtype=float)
    selector.fit([BOObservation.scalar(str(i), float(i % 3), row, feature_version='v1')
                  for i, row in enumerate(x)])
    candidates = [Candidate(str(i), '{}', str(i)) for i in range(len(x))]
    reps = {c.candidate_id: SurrogateVector(tuple(x[i]), 'v1', c.candidate_id) for i, c in enumerate(candidates)}
    result = selector.select(candidates, reps, count=3)
    assert result == selector.select(candidates, reps, count=3)
    assert len(set(result.selected_candidate_ids)) == 3
    mean, cov = gp_joint({'available': True, **selector.gp.snapshot_fields()}, x)
    for i, prediction in enumerate(result.predictions):
        direct = selector.gp.predict_record(str(i), x[i])
        np.testing.assert_allclose([prediction.scalar_mean, prediction.scalar_std, direct.scalar_mean, direct.scalar_std],
                                   [mean[i], np.sqrt(cov[i, i]), mean[i], np.sqrt(cov[i, i])], rtol=0, atol=1e-10)


def test_db_docker_runs_as_nobody_with_accessible_mounts(monkeypatch):
    import json
    import stat
    from pathlib import Path

    import ldm_rl.cases.scorer as scorer_module
    from ldm_rl.cases.config import load_case
    from ldm_rl.cases.db.evaluator import db_evaluate
    from ldm_rl.cases.scorer import LocalDockerScorer

    case = load_case('d669', m=1)
    calls = []

    class Process:
        def wait(self, timeout=None):
            return 0

    def popen(args, **kwargs):
        calls.append(args)
        candidate = Path(next(arg.split(':/input/candidate.json:ro')[0] for arg in args
                              if arg.endswith(':/input/candidate.json:ro')))
        output = Path(next(arg.split(':/output:rw')[0] for arg in args if arg.endswith(':/output:rw')))
        assert stat.S_IMODE(candidate.parent.stat().st_mode) == 0o755
        assert stat.S_IMODE(candidate.stat().st_mode) == 0o644
        assert stat.S_IMODE(output.stat().st_mode) == 0o777
        (output / 'report.json').write_text(json.dumps({'status': 'succeeded', 'metrics': {case.metric: 1.0}}))
        return Process()

    monkeypatch.setattr(scorer_module.subprocess, 'Popen', popen)
    public, _ = db_evaluate(case, LocalDockerScorer(), {'smiles': 'CCO'})
    assert public['status'] == 'succeeded'
    args = calls[0]
    assert args[args.index('--user') + 1] == '65534:65534'
    assert '--read-only' in args and '--network=none' in args


def test_flat_score_kb_downdate_preserves_batch_diversity():
    from ldm_tts.contracts import Candidate
    from ldm_tts.optimization.records import BOObservation, SurrogateVector

    from ldm_rl.cases.gp import HybridGPSelector, ModularGPSelector

    def bits(*idx, d=8):
        v = [0.0] * d
        for i in idx:
            v[i] = 1.0
        return tuple(v)

    obs = [
        BOObservation('o1', (1.0,), SurrogateVector(bits(1, 2), 'v1', 'o1', {'representable': True})),
        BOObservation('o2', (1.0,), SurrogateVector(bits(1, 2, 6), 'v1', 'o2', {'representable': True})),
    ]
    cands = [Candidate(cid, '{}', cid, source='s') for cid in ('A', 'B', 'C')]
    reps = {
        'A': SurrogateVector(bits(3, 4), 'v1', 'A', {'representable': True}),
        'B': SurrogateVector(bits(3, 4, 5), 'v1', 'B', {'representable': True}),
        'C': SurrogateVector(bits(1), 'v1', 'C', {'representable': True}),
    }
    sel = ModularGPSelector(
        objective_name='score', direction='maximize', kernel_kind='tanimoto',
        tanimoto_dims=range(8), feature_version='v1', name='ucb_kb', pool_size=16, seed=0, beta=2.0,
    )
    sel.fit(obs)
    chosen = sel.select(cands, reps, count=2, round_idx=0).selected_candidate_ids
    assert chosen == ('A', 'C')

    # HybridGPSelector (D609) also maintains Kriging Believer diversity under flat scores.
    h_obs = [
        BOObservation('h1', (5.0,), SurrogateVector((0.0, 0.0, 0.0), 'v1', 'h1', {'representable': True})),
        BOObservation('h2', (5.0,), SurrogateVector((1.0, 0.0, 0.0), 'v1', 'h2', {'representable': True})),
    ]
    h_cands = [Candidate(cid, '{}', cid, source='s') for cid in ('X', 'Y', 'Z')]
    h_reps = {
        'X': SurrogateVector((2.0, 10.0, 10.0), 'v1', 'X', {'representable': True}),
        'Y': SurrogateVector((2.0, 10.01, 10.01), 'v1', 'Y', {'representable': True}),
        'Z': SurrogateVector((3.0, -10.0, -10.0), 'v1', 'Z', {'representable': True}),
    }
    hsel = HybridGPSelector(
        objective_name='score', direction='maximize', categorical_dims=[0], continuous_dims=[1, 2],
        feature_version='v1', name='ucb_kb', pool_size=16, seed=0, beta=2.0,
    )
    hsel.fit(h_obs)
    hchosen = hsel.select(h_cands, h_reps, count=2, round_idx=0).selected_candidate_ids
    assert set(hchosen) == {'X', 'Z'} or set(hchosen) == {'Y', 'Z'}


def test_modular_gp_high_dim_sqrt_d_lengthscale_scaling():
    rng = np.random.default_rng(7)
    n_train, n_test = 60, 40
    n_cat, n_cont = 11, 225
    cat_all = rng.integers(0, 20, size=(n_train + n_test, n_cat)).astype(float)
    # Correlated 225-D continuous block (analogous to 11x20 BLOSUM62 features) with a smooth latent signal.
    latent = rng.normal(size=(n_train + n_test, 4))
    cont_all = latent @ rng.normal(size=(4, n_cont)) + 0.1 * rng.normal(size=(n_train + n_test, n_cont))
    y_all = latent @ np.array([1.2, -0.8, 0.5, 0.3]) + 0.05 * rng.normal(size=n_train + n_test)
    x_all = np.hstack([cat_all, cont_all])

    obs = [BOObservation.scalar(str(i), float(y_all[i]), x_all[i]) for i in range(n_train)]
    gp = ModularGPSurrogate(
        obs,
        kernel_kind="additive_cat_matern52",
        categorical_dims=tuple(range(n_cat)),
        continuous_dims=tuple(range(n_cat, n_cat + n_cont)),
    )
    assert gp.ready
    cont_comp = next(c for c in gp.kernel["components"] if c["type"] == "matern52")
    assert cont_comp["lengthscale"] > 5.0

    x_test = x_all[n_train:]
    y_test = y_all[n_train:]
    mean, cov = gp_joint({"available": True, **gp.snapshot_fields()}, x_test)
    z = (x_test - gp.x_mean) / gp.x_std
    cross = kernel_matrix(z, gp.Xz, gp.kernel)
    projected = np.linalg.solve(gp.L, cross.T)
    expected_mean = gp.y_mean + cross @ gp.alpha * gp.y_std
    expected_cov = (kernel_matrix(z, z, gp.kernel) - projected.T @ projected) * gp.y_std ** 2
    np.testing.assert_allclose(mean, expected_mean, rtol=0, atol=1e-12)
    np.testing.assert_allclose(cov, expected_cov, rtol=0, atol=1e-12)

    ss_res = float(np.sum((y_test - mean) ** 2))
    ss_tot = float(np.sum((y_test - y_test.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    assert r2 > 0.6
