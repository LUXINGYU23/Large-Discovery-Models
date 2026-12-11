"""Analytic and enumerated checks for the optional-computation numeric pilot."""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gpytorch")
pytest.importorskip("botorch")

from tasks.minibinder.repro.synthetic_mf.numeric_gate_benchmark import DEFAULT_CEILING, decision
from tasks.minibinder.repro.synthetic_mf.numeric_information import Information, best_query, local_information
from tasks.minibinder.repro.synthetic_mf.numeric_information_gp import DTYPE, fit


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize("corr", [0, 0.6, -0.6])
def test_continuous_information_accounts_for_noise(corr):
    covariance = torch.tensor([[1, corr], [corr, 1]], dtype=DTYPE)
    assert local_information(covariance, 0.25).item() == pytest.approx(-0.5 * math.log1p(-corr**2 / 1.25))


@pytest.mark.parametrize("strategy", ["local", "mes", "pes"])
def test_no_transfer_and_no_batch_dependence(strategy):
    gp = fit([], 1, 0, initial_corr=0)
    acq = Information(gp, strategy, 42)
    points = torch.linspace(0, 1, 9, dtype=DTYPE)[:, None, None]
    assert acq(points).abs().max().item() < 1e-10
    torch.testing.assert_close(acq(points)[0], acq(points[:1])[0])


def test_pending_covariance_and_actual_value():
    x = torch.tensor([[[0.2]]], dtype=DTYPE)
    gp = fit([], 2, 0, initial_corr=0.4)
    fresh = Information(gp, "local", 3)
    pending = Information(gp, "local", 3, [(0.2, None)])
    actual = Information(gp, "local", 3, [(0.2, -1)])
    assert pending(x).item() < fresh(x).item()
    torch.testing.assert_close(pending(x), actual(x))


@pytest.mark.parametrize("strategy", ["local", "mes", "pes"])
def test_multistart_against_grid(strategy):
    gp = fit([], 1, 0, initial_corr=0.55)
    acq = Information(gp, strategy, 4, [(0.25, 1), (0.75, -1)])
    _, best = best_query(acq, 7)
    grid = torch.linspace(0, 1, 101, dtype=DTYPE)[:, None, None]
    with torch.no_grad():
        assert best + 1e-5 >= acq(grid).max().item()


@pytest.mark.parametrize("sign", [1, -1])
def test_learned_direction_and_censored_observations(sign):
    data = []
    for x in torch.linspace(0, 1, 36).tolist():
        value = math.sin(8 * x)
        data.extend([[x, 0, value, -math.inf, math.inf], [x, 1, float(value > 0), -math.inf, math.inf],
                     [x, 2, sign * value, -math.inf, math.inf]])
    data.extend([[0.2, 2, math.nan, -math.inf, 1.2], [0.5, 2, math.nan, -1.2, math.inf],
                 [0.1, 2, math.nan, -0.8, 0.8]])
    gp = fit(data, 1, 100)
    assert sign * gp.correlations()[0][0][2] > 0.2


def test_quota_is_a_ceiling():
    assert decision(0.04, 2, 0.025, 0, DEFAULT_CEILING) == "below_information_threshold"
    assert decision(0.05, 1, 0.025, 0, DEFAULT_CEILING) == "submit"
    assert decision(0.05, 1, 0.025, 224, DEFAULT_CEILING) == "submit"
    assert decision(0.05, 1, 0.025, DEFAULT_CEILING, DEFAULT_CEILING) == "compute_ceiling"
