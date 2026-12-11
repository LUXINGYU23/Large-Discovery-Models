import pytest
import json

torch = pytest.importorskip("torch")
pytest.importorskip("gpytorch")

from tasks.minibinder.repro.synthetic_mf.kernel_comparison import KERNELS, build_kernel
from tasks.minibinder.repro.synthetic_mf.world import random_families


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


def test_standard_runner_dispatches_sequence_settings(tmp_path):
    pytest.importorskip("botorch")
    from ldm_tts.cli.runner import main
    from tasks.minibinder.ldm_task.procedure import parse_args

    with pytest.raises(SystemExit):
        parse_args(["--bo-kernel", "kmer_tk"])
    schedule = tmp_path / "one-round.json"
    schedule.write_text('[{"assay":"purified_affinity","quota":3}]', encoding="utf-8")
    out = tmp_path / "run"
    assert main(["config/minibinder/sequence_bo.yaml", "--set", f"args.out-dir={out}",
                 "--set", "args.bo-search=panel",
                 "--set", f"args.schedule={schedule}", "--set", "args.bo-kernel=subsequence",
                 "--set", "args.bo-components=2", "--set", "args.compute-policy=fixed",
                 "--set", "args.fixed-per-round=1", "--set", "args.compute-acquisition=pes"]) == 0
    result = json.loads((out / "sequence-bo-result.json").read_text())
    assert (result["kernel"], result["components"], result["compute_acquisition"]) == ("subsequence", 2, "pes")
    assert result["compute_attempts"] == 1 and len(result["rounds"][0]["wet"]) == 3
