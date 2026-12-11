import json

import numpy as np
import pytest
import torch
from botorch.acquisition import AcquisitionFunction

from tasks.minibinder.bo.modeling.features import SequenceFeatures
from tasks.minibinder.bo.modeling.kernels import SequenceKernel
from tasks.minibinder.bo.modeling.representations import SequenceRepresentation, SequenceCovariance
from tasks.minibinder.bo.search.sequences import search
from tasks.minibinder.repro.synthetic_mf.numeric_information import Information
from tasks.minibinder.bo.modeling.gp import fit, inputs, DTYPE

SEQUENCES = ["ACDEFGHIKLMNPQRSTVWY" * 3, "CCDEFGHIKLMNPQRSTVWY" * 3, "YWVTSRQPNMLKIHGFEDCA" * 3]


@pytest.mark.parametrize("name", ["kmer", "kmer_tk", "subsequence"])
def test_relaxed_kernel_agrees_with_discrete_and_has_gradients(name):
    features = {s: SequenceFeatures(scaffold_id="a" if i < 2 else "b", alignment=s)
                for i, s in enumerate(SEQUENCES)}
    representation = SequenceRepresentation(name, features)
    vectors = torch.stack([representation.hard(s) for s in SEQUENCES])
    x = inputs(vectors, 0, vector=True)
    kernel = SequenceCovariance(representation)
    expected = SequenceKernel(name, features).matrix(SEQUENCES, SEQUENCES)
    actual = kernel(x).to_dense()
    np.testing.assert_allclose(actual.detach().numpy(), expected, atol=1e-10)
    torch.testing.assert_close(actual.diagonal(), kernel(x, diag=True))
    assert torch.linalg.eigvalsh(actual).min() >= -1e-8
    logits = representation.probabilities(SEQUENCES[0]).requires_grad_()
    soft = representation.encode(logits.softmax(-1), SEQUENCES[0])
    value = kernel(inputs(soft[None], 0, vector=True), x).to_dense().sum()
    value.backward()
    assert logits.grad.isfinite().all() and logits.grad.abs().sum() > 0


@pytest.mark.parametrize("strategy", ["local", "mes", "pes"])
def test_information_on_new_vectors_and_pending(strategy):
    representation = SequenceRepresentation("kmer")
    vectors = torch.stack([representation.hard(s) for s in SEQUENCES])
    gp = fit([[0, 0, .4, -float("inf"), float("inf")]], 1, 2,
             base_kernels=[SequenceCovariance(representation)], inducing_sites=vectors[:2], input_values=vectors)
    acq = Information(gp, strategy, 4, vector_inputs=True, target_sites=vectors, samples=32)
    x = vectors[2:3, None].clone().requires_grad_()
    value = acq(x)
    value.sum().backward()
    assert value.isfinite().all() and x.grad.isfinite().all()
    pending = Information(gp, "local", 4, [(vectors[2], None)], vector_inputs=True)
    original = Information(gp, "local", 4, vector_inputs=True)
    query = inputs(vectors[2:3], 2, vector=True)
    assert pending.joint(query)[1][0, 0] <= original.joint(query)[1][0, 0] + 1e-9


def test_search_can_leave_initial_sequences():
    representation = SequenceRepresentation("kmer")

    class Value(AcquisitionFunction):
        def __init__(self):
            super().__init__(None)

        def forward(self, X):
            return X[..., 0, 0]

    ranking, diagnostics = search(Value(), representation, SEQUENCES[:1], seed=42,
                                  restarts=2, maxiter=2, blocked=SEQUENCES, lengths=(40,))
    assert ranking and ranking[0][0] not in SEQUENCES
    assert all(40 <= len(s) <= 100 for s, _ in ranking)
    assert all("hard_value" in d for d in diagnostics)


def test_independent_and_negative_channels_and_query_batch_invariance():
    representation = SequenceRepresentation("kmer")
    vectors = torch.stack([representation.hard(s) for s in SEQUENCES])
    independent = fit([], 1, 0, initial_corr=0., base_kernels=[SequenceCovariance(representation)],
                      inducing_sites=vectors)
    zero = Information(independent, "local", 42, vector_inputs=True)
    assert zero(vectors[:, None]).max() < 1e-10
    negative = fit([], 1, 0, initial_corr=-.4, base_kernels=[SequenceCovariance(representation)],
                   inducing_sites=vectors)
    informative = Information(negative, "local", 42, vector_inputs=True)
    first = informative(vectors[:1, None])[0]
    assert first > .01
    torch.testing.assert_close(first, informative(vectors[:, None])[0])
    assert negative.correlations()[0][0][2] < 0


@pytest.mark.parametrize("components", [1, 2, 3])
def test_standard_runner_dynamic_two_assays(tmp_path, components):
    from ldm_tts.cli.runner import main

    schedule = tmp_path / "schedule.json"
    schedule.write_text(json.dumps([{"assay": a, "quota": 2} for a in ("supernatant_binding", "purified_affinity")]))
    out = tmp_path / "run"
    argv = ["config/minibinder/mfkg.yaml"]
    for key, value in {"backend": "mock", "out-dir": out, "schedule": schedule, "compute-policy": "fixed", "fixed-per-round": 1,
                       "bo-restarts": 2, "bo-maxiter": 1, "bo-fit-steps": 2, "bo-components": components}.items():
        argv.extend(["--set", f"args.{key}={value}"])
    assert main(argv) == 0
    result = json.loads((out / "sequence-bo-result.json").read_text())
    assert result["compute_attempts"] == 2
    assert [len(r["wet"]) for r in result["rounds"]] == [2, 2]
    assert result["search"] == "discrete_local"
    assert result["best_hidden_pkd"] is None


def test_protbert_inputs_embeds_matches_hard_tokens(monkeypatch):
    from transformers import BertConfig, BertModel
    from tasks.minibinder.bo.modeling import representations as sequence_search

    class Tokenizer:
        cls_token_id, sep_token_id = 1, 2

        def convert_tokens_to_ids(self, residues):
            return [sequence_search.ALPHABET.index(a) + 3 for a in residues]

    model = BertModel(BertConfig(vocab_size=23, hidden_size=8, num_hidden_layers=1,
                                num_attention_heads=2, intermediate_size=16)).eval()
    model.requires_grad_(False)
    tokenizer = Tokenizer()
    monkeypatch.setattr(sequence_search, "encoder", lambda *_: (tokenizer, model))
    representation = SequenceRepresentation("protbert_rbf")
    sequence = SEQUENCES[0]
    encoded = representation.hard(sequence)[:8]
    ids = torch.tensor([[1, *tokenizer.convert_tokens_to_ids(sequence), 2]])
    expected = model(ids).last_hidden_state[:, 1:-1].mean(1)[0].double()
    torch.testing.assert_close(encoded, expected)
    p = representation.probabilities(sequence).requires_grad_()
    representation.encode(p)[:8].square().sum().backward()
    assert p.grad.isfinite().all() and p.grad.abs().sum() > 0
