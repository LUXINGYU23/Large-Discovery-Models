"""Paired, offline sequence-kernel comparison on the three synthetic readouts."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import gpytorch
import numpy as np
import torch
from scipy.stats import spearmanr

from tasks.minibinder.bo.modeling.features import SequenceFeatures
from tasks.minibinder.bo.modeling.kernels import SequenceKernel
from tasks.minibinder.bo.modeling.observations import measurement_datum
from tasks.minibinder.core.schedule import AFFINITY, FAST
from tasks.minibinder.bo.modeling.gp import BINARY, COMPUTE, DTYPE, TARGET, fit, inputs
from tasks.minibinder.simulation.world import MockOracle, random_families


KERNELS = ("kmer", "subsequence", "kmer_tk", "protbert_rbf", "protbert_matern52")
PROTBERT = "Rostlab/prot_bert"
REVISION = "7a894481acdc12202f0a415dd567f6cfdb698908"










from tasks.minibinder.bo.modeling.encoders import build_kernel, encoder, embed

def paired_rounds(rows, oracle):
    history = []
    for number in range(1, 7):
        ids = [i for i, r in enumerate(rows) if r.round == number]
        # The common proxy roster is visible before this round's wet-assay decisions.
        for i in ids[:32]:
            score = oracle.compute(rows[i].sequence)
            if score is not None:
                history.append([i, COMPUTE, score, -np.inf, np.inf])
        if number >= 4:
            yield number, history.copy(), ids
        assay, channel = (FAST, BINARY) if number <= 3 else (AFFINITY, TARGET)
        for i in ids[:32]:
            seq = rows[i].sequence
            obs = measurement_datum(seq, assay, oracle.measurement(seq, assay))
            history.append([i, channel, np.nan if obs.value is None else obs.value, obs.lower, obs.upper])


def compare(seed, names, steps, bert, batch_size):
    rows = random_families(seed, 64)
    vectors = embed([r.sequence for r in rows], *bert, batch_size) if bert else None
    families = {}
    for i, row in enumerate(rows[:64]):
        families.setdefault(row.family, i)
    inducing = torch.tensor(list(families.values()), dtype=DTYPE)
    oracle = MockOracle(seed, "positive")
    rounds = list(paired_rounds(rows, oracle))
    results = []
    for name in names:
        kernel = build_kernel(name, rows, vectors)
        for number, history, ids in rounds:
            torch.manual_seed(seed)
            gp = fit(history, 1, steps, base_kernels=[deepcopy(kernel)], inducing_sites=inducing)
            with torch.no_grad():
                mu = gp(inputs(torch.tensor(ids, dtype=DTYPE), TARGET)).mean.numpy()
            truth = np.array([oracle.reference(rows[i].sequence) for i in ids])
            rho = float(spearmanr(mu, truth).statistic)
            results.append(dict(seed=seed, kernel=name, round=number, spearman=rho if np.isfinite(rho) else None,
                                counts=[sum(r[1] == c for r in history) for c in (COMPUTE, BINARY, TARGET)],
                                top32_mean_hidden=float(truth[np.argsort(-mu, kind="stable")[:32]].mean())))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-cache", type=Path)
    parser.add_argument("--encoder-device", default="cpu")
    parser.add_argument("--kernels", nargs="+", choices=KERNELS, default=list(KERNELS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--fit-steps", type=int, default=80)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--embedding-batch", type=int, default=8)
    args = parser.parse_args()
    if min(args.fit_steps, args.threads, args.embedding_batch) < 1 or args.out.exists():
        parser.error("supply positive execution settings and a fresh output path")
    torch.set_num_threads(args.threads)
    bert = encoder(args.model_cache, args.encoder_device) if any(n.startswith("protbert_") for n in args.kernels) else None
    result = {"world": "synthetic-v1-positive", "model": "learned ICM, Q=1", "seeds": args.seeds,
              "fit_steps": args.fit_steps, "embedding_revision": REVISION if bert else None, "rounds": []}
    for seed in args.seeds:
        result["rounds"].extend(compare(seed, args.kernels, args.fit_steps, bert, args.embedding_batch))
        print(f"completed seed {seed}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
