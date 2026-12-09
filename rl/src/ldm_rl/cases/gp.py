"""Exact additive Gaussian process for mixed categorical and continuous features."""

import itertools
import math

import numpy as np
from ldm_tts.contracts import AcquisitionSpec
from ldm_tts.optimization.records import BOObservation, BOPrediction, BOSelectionResult


def kernel_matrix(left: np.ndarray, right: np.ndarray, spec: dict) -> np.ndarray:
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    kind = spec["type"]
    if kind == "additive":
        return sum(c["weight"] * kernel_matrix(left[:, c["dims"]], right[:, c["dims"]], c)
                   for c in spec["components"])
    lengthscale = float(spec["lengthscale"])
    if kind == "categorical":
        return np.exp(-np.mean(left[:, None, :] != right[None, :, :], axis=2) / lengthscale)
    left_sq = np.sum(left * left, axis=1)[:, None]
    right_sq = np.sum(right * right, axis=1)[None, :]
    d2 = np.maximum(left_sq + right_sq - 2.0 * left @ right.T, 0.0)
    if kind == "rbf":
        return np.exp(-0.5 * d2 / (lengthscale * lengthscale))
    if kind == "matern52":
        r = np.sqrt(d2) / lengthscale
        return (1 + np.sqrt(5.0) * r + 5.0 / 3.0 * r * r) * np.exp(-np.sqrt(5.0) * r)
    raise ValueError(f"unknown kernel type {kind!r}")


class AdditiveGPSurrogate:
    """Standardized exact GP fitted on scalar utility observations."""

    def __init__(self, observations, *, categorical_dims, continuous_dims, feature_version="",
                 feature_scale_floor=0.2, target_scale_floor=None, min_training_observations=2):
        self.observations = list(observations)
        self.categorical_dims, self.continuous_dims = list(categorical_dims), list(continuous_dims)
        self.feature_version = feature_version
        self.ready = False
        self.fit_status = "prior" if not observations else "fallback"
        if len(observations) < min_training_observations:
            return
        self.X = np.asarray([o.feature_vector for o in observations], dtype=float)
        self.y = np.asarray([o.scalar_score for o in observations], dtype=float)
        self.x_mean = np.zeros(self.X.shape[1])
        self.x_std = np.ones(self.X.shape[1])
        self.x_mean[self.continuous_dims] = self.X[:, self.continuous_dims].mean(axis=0)
        self.x_std[self.continuous_dims] = np.maximum(
            self.X[:, self.continuous_dims].std(axis=0), feature_scale_floor)
        self.Xz = (self.X - self.x_mean) / self.x_std
        self.y_mean = float(self.y.mean())
        self.y_std = (float(self.y.std()) + 1e-9 if target_scale_floor is None
                      else max(float(self.y.std()), target_scale_floor))
        yz = (self.y - self.y_mean) / self.y_std
        cat = self.Xz[:, self.categorical_dims]
        cont = self.Xz[:, self.continuous_dims]
        mismatch = np.mean(cat[:, None, :] != cat[None, :, :], axis=2)
        sq = np.sum(cont * cont, axis=1)
        distance = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * cont @ cont.T, 0))
        eye = np.eye(len(self.Xz))
        bounds = np.array([[math.log(0.03), math.log(30)], [math.log(0.1), math.log(200)],
                           [-5, 5], [math.log(1e-5), 0]])

        def objective(p, return_fit=False):
            lc, lr, w, noise = np.exp(p[0]), np.exp(p[1]), 1 / (1 + np.exp(-p[2])), np.exp(p[3])
            r = distance / lr
            kernel = w * np.exp(-mismatch / lc) + (1 - w) * (
                1 + np.sqrt(5) * r + 5 / 3 * r * r) * np.exp(-np.sqrt(5) * r)
            for jitter in (1e-8, 1e-7, 1e-6, 1e-5):
                try:
                    chol = np.linalg.cholesky(kernel + (noise + jitter) * eye)
                    alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, yz))
                    value = -0.5 * yz @ alpha - np.log(np.diag(chol)).sum()
                    return (value, chol, alpha, lc, lr, w, noise) if return_fit else value
                except np.linalg.LinAlgError:
                    continue
            return (-np.inf, None, None, lc, lr, w, noise) if return_fit else -np.inf

        best, best_value = None, -np.inf
        for values in itertools.product((0.1, 1., 10.), (2., 15., 80.), (0.2, 0.8), (1e-4, 0.1)):
            lc, lr, w, noise = values
            p = np.array([np.log(lc), np.log(lr), np.log(w / (1 - w)), np.log(noise)])
            value = objective(p)
            if value > best_value:
                best, best_value = p, value
        if best is None:
            return
        step = np.array([1., 1., 1., 1.5])
        for _ in range(5):
            for dim in range(4):
                for sign in (-1, 1):
                    trial = best.copy()
                    trial[dim] = np.clip(trial[dim] + sign * step[dim], *bounds[dim])
                    value = objective(trial)
                    if value > best_value:
                        best, best_value = trial, value
            step *= 0.5
        _, self.L, self.alpha, lc, lr, w, noise = objective(best, True)
        self.kernel = {"type": "additive", "components": [
            {"type": "categorical", "dims": self.categorical_dims, "lengthscale": lc, "weight": w},
            {"type": "matern52", "dims": self.continuous_dims, "lengthscale": lr, "weight": 1 - w},
        ], "noise": noise}
        self.ready, self.fit_status = True, "fitted"

    def predict_record(self, candidate_id, vector, *, beta=1.0):
        if self.ready:
            xz = (np.asarray(vector, dtype=float)[None, :] - self.x_mean) / self.x_std
            cross = kernel_matrix(xz, self.Xz, self.kernel)
            projected = np.linalg.solve(self.L, cross.T)
            prior = kernel_matrix(xz, xz, self.kernel)[0, 0]
            mean = self.y_mean + float((cross @ self.alpha)[0]) * self.y_std
            std = math.sqrt(max(prior - float((projected * projected).sum()), 1e-9)) * self.y_std
        else:
            scores = [o.scalar_score for o in self.observations]
            mean = float(np.mean(scores)) if scores else 0.0
            std = max(float(np.std(scores)), 0.25) if scores else 0.25
        return BOPrediction.scalar(candidate_id, mean=mean, std=std,
                                   acquisition_score=mean + beta * std)

    def snapshot_fields(self):
        return {"x_mean": self.x_mean.tolist(), "x_scale": self.x_std.tolist(),
                "training_features": self.Xz.tolist(), "alpha": self.alpha.tolist(),
                "cholesky": self.L.tolist(), "target_mean": self.y_mean,
                "target_scale": self.y_std, "kernel": self.kernel}


class HybridGPSelector:
    def __init__(self, *, objective_name, direction, categorical_dims, continuous_dims,
                 feature_version="", pool_size=16, seed=0, beta=2.0, name="ucb_kb",
                 feature_scale_floor=0.2, min_training_observations=2):
        if name not in ("ucb_topk", "ucb_kb"):
            raise ValueError("unsupported selector")
        self.objective_name, self.direction, self.name = objective_name, direction, name
        self.pool_size, self.seed, self.beta = pool_size, seed, beta
        self.gp_args = dict(categorical_dims=categorical_dims, continuous_dims=continuous_dims,
                            feature_version=feature_version, feature_scale_floor=feature_scale_floor,
                            min_training_observations=min_training_observations)
        self.fit([])

    def describe(self):
        return AcquisitionSpec(name=self.name, objective_names=(self.objective_name,),
                               score_direction="maximize", selection_rule="highest utility UCB",
                               parameters={"beta": self.beta, "pool_size": self.pool_size, "seed": self.seed})

    def fit(self, history):
        self.history, self.history_excluded = [], 0
        sign = -1.0 if self.direction == "minimize" else 1.0
        dims = len(self.gp_args["categorical_dims"]) + len(self.gp_args["continuous_dims"])
        for item in history:
            try:
                feature = item.feature
                if (feature is None or not feature.metadata.get("representable", True)
                        or len(feature.values) != dims or feature.version != self.gp_args["feature_version"]
                        or not np.isfinite(feature.values).all()
                        or not math.isfinite(item.scalar_score)):
                    raise ValueError("invalid observation")
                self.history.append(BOObservation(item.candidate_id, (sign * item.scalar_score,), feature))
            except (TypeError, ValueError):
                self.history_excluded += 1
        self.gp = AdditiveGPSurrogate(self.history, **self.gp_args)

    def select(self, candidates, representations, *, count=1, round_idx=0):
        if count < 1:
            raise ValueError("selection count must be positive")
        by_id = {candidate.candidate_id: candidate for candidate in candidates}
        candidates = [by_id[key] for key in sorted(by_id)]
        if len(candidates) > self.pool_size:
            import random

            candidates = random.Random(f"{self.seed}:{round_idx}").sample(candidates, self.pool_size)
        if not self.gp.ready:
            order = np.random.default_rng(self.seed + round_idx).permutation(len(candidates))
            return BOSelectionResult(tuple(candidates[i].candidate_id for i in order[:count]),
                                     fallback_reason="gp_unavailable")
        from ldm_rl.reward.gp_joint import gp_joint

        vectors = [representations[c.candidate_id].values for c in candidates]
        if not vectors:
            return BOSelectionResult(())
        means, cov = gp_joint({"available": True, **self.gp.snapshot_fields()}, vectors)
        predictions = tuple(BOPrediction.scalar(c.candidate_id, mean=means[i],
                            std=math.sqrt(cov[i, i]),
                            acquisition_score=means[i] + self.beta * math.sqrt(cov[i, i]))
                            for i, c in enumerate(candidates))
        remaining, chosen = list(range(len(candidates))), []
        for _ in range(min(count, len(candidates))):
            best = min(remaining, key=lambda i: (-(means[i] + self.beta * math.sqrt(max(cov[i, i], 0))),
                                                 candidates[i].candidate_id))
            chosen.append(candidates[best].candidate_id)
            remaining.remove(best)
            if self.name == "ucb_kb":
                denom = cov[best, best] + self.gp.kernel["noise"] * self.gp.y_std ** 2
                cov -= np.outer(cov[:, best], cov[best, :]) / denom
        return BOSelectionResult(tuple(chosen), predictions=predictions)
