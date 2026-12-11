"""One scheduled sequence BO policy loop with a selectable feedback provider."""

from copy import deepcopy
import json
import math
import time
from threading import Event, Thread

import torch

from tasks.minibinder.bo.modeling.observations import measurement_datum
from tasks.minibinder.core.schedule import AFFINITY, FAST, Schedule
from tasks.minibinder.bo.modeling.priors import sequence_prior_metadata
from tasks.minibinder.bo.modeling.encoders import build_kernel, encoder, embed
from tasks.minibinder.repro.synthetic_mf.numeric_gate_benchmark import decision
from tasks.minibinder.repro.synthetic_mf.numeric_information import Information
from tasks.minibinder.bo.modeling.gp import BINARY, COMPUTE, DTYPE, TARGET, fit, inputs
from tasks.minibinder.simulation.world import MockOracle, random_families




def run(args, schedule, rows, oracle, features=None):
    seed, policy = args.seed, args.compute_policy
    ceiling, threshold = args.compute_ceiling, args.information_threshold
    vectors = None
    if args.bo_kernel.startswith("protbert_"):
        vectors = embed([r.sequence for r in rows], *encoder(args.model_cache, args.encoder_device), 8)
    kernel = build_kernel(args.bo_kernel, rows, vectors, features=features)
    kernels = [kernel]
    for q in range(1, args.bo_components):
        other = deepcopy(kernel)
        if other.metric is None:
            other.table = other.table.pow(2 ** q)
        else:
            other.metric.lengthscale = other.metric.lengthscale.detach() / (2 ** q)
        kernels.append(other)
    families = {}
    for i, row in enumerate(rows):
        if row.round == 1:
            feature = (features or {}).get(row.sequence)
            family = feature.scaffold_id if feature else row.family
            families.setdefault(family or row.sequence, i)
            if len(families) == 12:
                break
    inducing = torch.tensor(list(families.values()), dtype=DTYPE)
    history, rounds = [], []
    calls = 0
    for number, (assay, quota) in enumerate(schedule.rounds, 1):
        if hasattr(oracle, "begin_round"):
            oracle.begin_round(number)
        ids = [i for i, row in enumerate(rows) if row.round == number]
        sites = torch.tensor(ids, dtype=DTYPE)
        torch.manual_seed(seed)
        gp = fit(history, len(kernels), 80, base_kernels=deepcopy(kernels), inducing_sites=inducing)
        attempted, returned = [], []
        strategy = args.compute_acquisition
        best_gain = None
        remaining = list(ids)
        while True:
            if policy == "zero" or (policy == "fixed" and len(attempted) == args.fixed_per_round):
                reason = "control_allocation"
                break
            if calls >= ceiling or not remaining:
                reason = "compute_ceiling" if calls >= ceiling else "round_panel_exhausted"
                break
            with torch.no_grad():
                acq = Information(gp, strategy, seed * 100 + number, returned, target_sites=sites, samples=512)
                queries = torch.tensor(remaining, dtype=DTYPE)[:, None, None]
                gains = torch.cat([acq(chunk) for chunk in queries.split(8)])
                if not torch.isfinite(gains).all():
                    raise ArithmeticError("nonfinite information estimate")
                idx = int(gains.argmax())
                best_gain = gains[idx].item()
            if policy != "fixed" and decision(best_gain, 1, threshold, calls, ceiling) != "submit":
                reason = "below_information_threshold"
                break
            i = remaining.pop(idx)
            score = oracle.compute(rows[i].sequence)
            calls += 1
            attempted.append({"id": rows[i].candidate_id, "gain": best_gain, "score": score})
            if score is not None:
                returned.append((i, score))
                history.append([i, COMPUTE, score, -math.inf, math.inf])
        channel = BINARY if assay == FAST else TARGET
        with torch.no_grad():
            posterior = Information(gp, "local", seed, returned)
            mu, cov = posterior.joint(inputs(sites, channel))
            priority = mu if number == len(schedule.rounds) and channel == TARGET else mu + cov.diagonal().clamp_min(0).sqrt()
            chosen = sites[priority.argsort(descending=True, stable=True)[:quota]].long().tolist()
        wet = []
        sequences = [rows[i].sequence for i in chosen]
        results = (oracle.measurements(sequences, assay) if hasattr(oracle, "measurements") else
                   [oracle.measurement(seq, assay) for seq in sequences])
        for i, result in zip(chosen, results, strict=True):
            row = rows[i]
            if result is not None:
                obs = measurement_datum(row.sequence, assay, result)
                history.append([i, channel, obs.value if obs.value is not None else math.nan, obs.lower, obs.upper])
            wet.append({"id": row.candidate_id, "measurement": result})
        rounds.append({"round": number, "assay": assay, "calls": attempted, "wet": wet, "stop": reason,
                       "last_max_gain": best_gain, "correlations": gp.correlations()})
    # Grade archived choices only after the six decisions have finished.
    selected_ids = {w["id"] for r in rounds if r["assay"] == AFFINITY for w in r["wet"]}
    references = ([oracle.reference(row.sequence) for row in rows if row.candidate_id in selected_ids]
                  if isinstance(oracle, MockOracle) else None)
    return {"seed": seed, "policy": policy, "compute_attempts": calls,
            "hidden_hits_pkd_ge_7": sum(v >= 7 for v in references) if references is not None else None,
            "best_hidden_pkd": max(references or (), default=None), "rounds": rounds}
