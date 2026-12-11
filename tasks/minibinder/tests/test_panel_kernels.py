import pytest
import json

torch = pytest.importorskip("torch")
pytest.importorskip("gpytorch")

from tasks.minibinder.bo.modeling.encoders import KERNELS, build_kernel
from tasks.minibinder.simulation.world import random_families


@pytest.mark.parametrize("name", KERNELS)
def test_registered_kernel_diagonal_reordering_and_psd(name):
    rows = random_families(48, 16, rounds=1)
    # Deterministic vectors exercise metric indexing without downloading an encoder.
    vectors = torch.randn(16, 9, generator=torch.Generator().manual_seed(3))
    kernel = build_kernel(name, rows, vectors)
    ids = torch.arange(16, dtype=torch.float64)[:, None]
    gram = kernel(ids).to_dense()
    assert torch.linalg.eigvalsh(gram).min() >= -1e-9
    torch.testing.assert_close(gram.diagonal(), kernel(ids, diag=True))
    torch.testing.assert_close(kernel(ids[[9, 0]], ids[[7, 2, 7]]).to_dense(), gram[[9, 0]][:, [7, 2, 7]])
    if name.startswith("protbert_"):
        gram.sum().backward()
        grad = kernel.metric.raw_lengthscale.grad
        assert grad is not None and grad.isfinite().all() and grad.abs().sum() > 0


def test_retired_panel_entry_is_explicitly_rejected():
    from tasks.minibinder.ldm_task.procedure import parse_args
    with pytest.raises(SystemExit):
        parse_args(['--method', 'sequence_bo', '--backend', 'mock', '--bo-search', 'panel'])
