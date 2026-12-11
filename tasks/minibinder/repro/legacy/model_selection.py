"""Rank candidates for the assay already assigned by the campaign schedule."""

import json
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import expit

from tasks.minibinder.repro.legacy.acquisition import plan_batch
from tasks.minibinder.bo.modeling.features import finite_value
from tasks.minibinder.bo.modeling.kernels import KERNELS, SequenceKernel
from tasks.minibinder.repro.legacy.models import MODELS, MixedSequenceGP
from tasks.minibinder.bo.modeling.observations import PKD_CENTER, assay_datum
from tasks.minibinder.core.schedule import AFFINITY, FAST


@dataclass(frozen=True)
class ModelSettings:
    model: str = "independent"
    kernel: str = "kmer"
    kmer_sizes: tuple = (2, 3)
    lengthscale: float = 1.0
    local_weight: float = 0.5
    beta: float = 1.0
    transfer: tuple = (0.5, 0.5, 0.5)
    affinity_noise: float = 0.5
    compute_noise: float = 0.5
    use_compute_score: bool = True
    fantasy_group: int = 1

    @classmethod
    def load(cls, path):
        body = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(body, dict) or body.keys() - cls.__dataclass_fields__.keys():
            raise ValueError("unknown model settings")
        settings = asdict(cls(**body))
        if settings["model"] not in MODELS or settings["kernel"] not in KERNELS:
            raise ValueError(f"model must be one of {MODELS} and kernel one of {KERNELS}")
        if type(settings["use_compute_score"]) is not bool:
            raise ValueError("use_compute_score must be boolean")
        if type(settings["fantasy_group"]) is not int or settings["fantasy_group"] < 1:
            raise ValueError("fantasy_group must be a positive integer")
        sizes = settings["kmer_sizes"]
        if (not isinstance(sizes, (list, tuple)) or not sizes or
                any(type(size) is not int or not 1 <= size <= 40 for size in sizes) or len(set(sizes)) != len(sizes)):
            raise ValueError("kmer_sizes must contain distinct integers between 1 and 40")
        transfer = settings["transfer"]
        if (not isinstance(transfer, (list, tuple)) or len(transfer) != 3 or
                any(abs(finite_value(value, "transfer loading")) >= 1 for value in transfer)):
            raise ValueError("transfer requires three loadings in (-1, 1), in fast, affinity, compute order")
        for key in ("lengthscale", "local_weight", "beta", "affinity_noise", "compute_noise"):
            value = finite_value(settings[key], key)
            if value < 0 or (value == 0 and key in {"lengthscale", "affinity_noise", "compute_noise"}):
                raise ValueError(f"invalid {key}")
        return cls(**{**settings, "kmer_sizes": tuple(sizes), "transfer": tuple(transfer)})


class ModelSelector:
    name = "minibinder_mixed_feedback_ucb"
    version = "1"

    def __init__(self, settings, features, panel, *, schedule=None, fast_policy=None, score_snapshot=None):
        self.settings, self.features = settings, features
        self.panel, self.schedule, self.fast_policy = panel, schedule, fast_policy
        self.score_snapshot = score_snapshot
        self.plan_order = {}
        kernel = SequenceKernel(settings.kernel, features, kmer_sizes=settings.kmer_sizes,
                                lengthscale=settings.lengthscale, local_weight=settings.local_weight)
        sequences = [c.payload["sequence"] for c in panel]
        if settings.kernel.startswith("embedding"):
            kernel.embeddings(sequences)
        scores = {x: row.compute_score for x, row in features.items() if row.compute_score is not None}
        self.gp = MixedSequenceGP(settings.model, kernel, scores, transfer=settings.transfer,
                                  affinity_noise=settings.affinity_noise, compute_noise=settings.compute_noise)
        self.history = None
        self.round_history = None
        self.cache_key = None

    def select(self, view, candidates, seed):
        from ldm_tts.async_runtime.selection import Selection

        eligible = [candidate for candidate in candidates if candidate.canonical_key not in view.dedup_keys]
        if not eligible:
            return None
        row = eligible[0].payload
        key = row["round"]
        if self.cache_key != key:
            self.rank(candidates, row["assay"], key)
            self.cache_key = key
        if self.plan_order:
            chosen = min((c for c in eligible if c.candidate_id in self.plan_order),
                         key=lambda c: self.plan_order[c.candidate_id], default=None)
            if chosen is None:
                return None
        else:
            chosen = max(eligible, key=lambda candidate: self.predictions[candidate.candidate_id][0])
        score, mean, std = self.predictions[chosen.candidate_id]
        return Selection(chosen, record={
            "assay": row["assay"], "round": row["round"], "model": self.settings.model,
            "kernel": self.settings.kernel, "acquisition": self.active_policy, "acquisition_score": score,
            "posterior_mean": mean, "posterior_std_latent": std,
            "posterior_mean_kind": "binding_probability" if row["assay"] == FAST else "pKD",
            "training_counts": self.counts, "has_compute_score": chosen.payload["sequence"] in self.available_scores,
            "calibrated_mean_active": self.gp.calibration is not None, "eligible_count": len(eligible),
            "affinity_cold_start": row["assay"] == AFFINITY and self.counts[AFFINITY] == 0,
        })

    def rank(self, candidates, assay, round_number, *, include_backups=False):
        history = (self.round_history(round_number) if self.round_history is not None else
                   [obs for obs in self.history() if obs.candidate.payload["round"] < round_number])
        data = [datum for obs in history if (datum := assay_datum(obs)) is not None]
        counts = Counter(row.channel for row in data)
        self.available_scores = {x: row.compute_score for x, row in self.features.items() if row.compute_score is not None}
        if self.score_snapshot is not None:
            self.available_scores.update(self.score_snapshot(round_number))
        if not self.settings.use_compute_score:
            self.available_scores = {}
        self.gp.set_scores(self.available_scores)
        self.counts = {FAST: counts[FAST], AFFINITY: counts[AFFINITY],
                       "censored_affinity": sum(row.value is None for row in data),
                       "compute_score": len(self.gp.scores), "excluded_receipts": len(history) - len(data)}
        self.gp.fit(data)
        self.active_policy = "ucb"
        if self.fast_policy is not None:
            self.plan(candidates, assay, round_number, include_backups=include_backups)
            return
        means, variances = self.gp.predict([c.payload["sequence"] for c in candidates], assay)
        stds = np.sqrt(variances)
        scores = means + self.settings.beta * stds
        if assay == FAST:
            means = expit(means / np.sqrt(1 + np.pi * variances / 8))
        else:
            means += PKD_CENTER
        self.predictions = {candidate.candidate_id: (float(score), float(mean), float(std))
                            for candidate, score, mean, std in zip(candidates, scores, means, stds)}

    def plan(self, candidates, assay, round_number, *, include_backups=False):
        affinity_rounds = [i for i, (kind, _) in enumerate(self.schedule.rounds, 1) if kind == AFFINITY]
        future_rounds = [i for i in affinity_rounds if i > round_number]
        anchors, anchor_quota = [], 0
        if assay == FAST:
            self.active_policy = self.fast_policy
            if self.active_policy == "kg":
                if not future_rounds:
                    raise ValueError("knowledge gradient requires a future quantitative round")
                anchor_round = future_rounds[0]
                anchors = [c.payload["sequence"] for c in self.panel if c.payload["round"] == anchor_round]
                anchor_quota = self.schedule.rounds[anchor_round - 1][1]
        elif round_number == affinity_rounds[-1]:
            self.active_policy = "mean"
        sequences = [c.payload["sequence"] for c in candidates]
        families = [self.features[x].scaffold_id if x in self.features and self.features[x].scaffold_id else x
                    for x in sequences]
        quota = len(candidates) if include_backups else self.schedule.rounds[round_number - 1][1]
        batch = plan_batch(self.gp, sequences, assay, quota,
                           policy=self.active_policy, beta=self.settings.beta, anchors=anchors,
                           anchor_quota=anchor_quota, families=families, fantasy_group=self.settings.fantasy_group)
        self.predictions = {candidates[row.index].candidate_id: (row.score, row.mean, row.std) for row in batch}
        self.plan_order = {key: rank for rank, key in enumerate(self.predictions)}
