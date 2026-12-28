"""Exact additive Gaussian process for mixed categorical and continuous features."""

import itertools
import math

import numpy as np
from ldm_tts.contracts import AcquisitionSpec
from ldm_tts.optimization.records import BOObservation, BOPrediction, BOSelectionResult


def _cat_mismatch(left, right):
    if left.shape[0] * right.shape[0] * left.shape[1] <= 5_000_000:
        return np.mean(left[:, None, :] != right[None, :, :], axis=2)
    mismatch = np.zeros((len(left), len(right)))
    for dim in range(left.shape[1]):
        mismatch += left[:, None, dim] != right[None, :, dim]
    return mismatch / left.shape[1]


def kernel_matrix(left: np.ndarray, right: np.ndarray, spec: dict) -> np.ndarray:
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    kind = spec["type"]
    if kind == "additive":
        return sum(c["weight"] * kernel_matrix(left[:, c["dims"]], right[:, c["dims"]], c)
                   for c in spec["components"])
    if kind == "tanimoto":
        dot = left @ right.T
        left_sq = np.sum(left * left, axis=1)[:, None]
        right_sq = np.sum(right * right, axis=1)[None, :]
        denom = left_sq + right_sq - dot
        return np.divide(dot, denom, out=np.where((left_sq == 0) & (right_sq == 0), 1.0, 0.0), where=denom > 0)
    if kind == "ard_matern52":
        scales = np.asarray(spec["lengthscales"], dtype=float)
        left, right = left / scales, right / scales
        lengthscale = 1.0
    else:
        lengthscale = float(spec["lengthscale"])
    if kind == "categorical":
        return np.exp(-_cat_mismatch(left, right) / lengthscale)
    left_sq = np.sum(left * left, axis=1)[:, None]
    right_sq = np.sum(right * right, axis=1)[None, :]
    d2 = np.maximum(left_sq + right_sq - 2.0 * left @ right.T, 0.0)
    if kind == "rbf":
        return np.exp(-0.5 * d2 / (lengthscale * lengthscale))
    if kind in ("matern52", "ard_matern52"):
        r = np.sqrt(d2) / lengthscale
        return (1 + np.sqrt(5.0) * r + 5.0 / 3.0 * r * r) * np.exp(-np.sqrt(5.0) * r)
    raise ValueError(f"unknown kernel type {kind!r}")


def _fast_gp_dict(gp):
    return {"available": True, "x_mean": gp.x_mean, "x_scale": gp.x_std,
            "training_features": gp.Xz, "alpha": gp.alpha, "cholesky": gp.L,
            "_l_inv": gp.L_inv, "target_mean": gp.y_mean, "target_scale": gp.y_std,
            "kernel": gp.kernel}


def _predict(gp, vector):
    xz = (np.asarray(vector, dtype=float)[None, :] - gp.x_mean) / gp.x_std
    cross = kernel_matrix(xz, gp.Xz, gp.kernel)
    projected = gp.L_inv @ cross.T
    # Every component has unit diagonal, including the zero-vector Tanimoto kernel.
    prior = sum(component["weight"] for component in gp.kernel["components"])
    mean = gp.y_mean + float((cross @ gp.alpha)[0]) * gp.y_std
    std = math.sqrt(max(prior - float((projected * projected).sum()), 1e-9)) * gp.y_std
    return mean, std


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
        self.L_inv = np.linalg.solve(self.L, eye)
        self.ready, self.fit_status = True, "fitted"

    def predict_record(self, candidate_id, vector, *, beta=1.0):
        if self.ready:
            mean, std = _predict(self, vector)
        else:
            scores = [o.scalar_score for o in self.observations]
            mean = float(np.mean(scores)) if scores else 0.0
            std = max(float(np.std(scores)), 0.25) if scores else 0.25
        return BOPrediction.scalar(candidate_id, mean=mean, std=std,
                                   acquisition_score=mean + beta * std)

    def _fast_gp_dict(self):
        return _fast_gp_dict(self)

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
        means, cov = gp_joint(self.gp._fast_gp_dict(), vectors)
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
                denom = max(float(cov[best, best]), 0.0) + max(self.gp.kernel["noise"] * self.gp.y_std ** 2, 0.0)
                if denom > 0.0:
                    cov -= np.outer(cov[:, best], cov[best, :]) / denom
        return BOSelectionResult(tuple(chosen), predictions=predictions)


class ModularGPSurrogate:
    """Exact GP whose fitted kernel is also the serialized posterior kernel."""

    def __init__(self, observations, *, kernel_kind, categorical_dims=(), tanimoto_dims=(),
                 continuous_dims=(), continuous_groups=(), feature_version="",
                 feature_scale_floor=0.2, target_scale_floor=None, min_training_observations=2):
        self.observations = list(observations)
        self.feature_version = feature_version
        self.ready = False
        self.fit_status = "prior" if not self.observations else "fallback"
        if len(self.observations) < min_training_observations:
            return
        self.X = np.asarray([o.feature_vector for o in self.observations], dtype=float)
        self.y = np.asarray([o.scalar_score for o in self.observations], dtype=float)
        cat, tan, cont = list(categorical_dims), list(tanimoto_dims), list(continuous_dims)
        dims = cat + tan + cont
        if sorted(dims) != list(range(self.X.shape[1])):
            raise ValueError("feature dimensions must partition the vector")
        self.x_mean, self.x_std = np.zeros(self.X.shape[1]), np.ones(self.X.shape[1])
        if cont:
            self.x_mean[cont] = self.X[:, cont].mean(axis=0)
            self.x_std[cont] = np.maximum(self.X[:, cont].std(axis=0), feature_scale_floor)
        self.Xz = (self.X - self.x_mean) / self.x_std
        self.y_mean = float(self.y.mean())
        self.y_std = (float(self.y.std()) + 1e-9 if target_scale_floor is None
                      else max(float(self.y.std()), target_scale_floor))
        yz = (self.y - self.y_mean) / self.y_std
        kinds = {
            "matern52": ("cont",), "ard_matern52": ("ard",),
            "grouped_ard_matern52": ("grouped",), "tanimoto": ("tan",),
            "categorical": ("cat",), "additive_tanimoto_matern52": ("tan", "cont"),
            "additive_cat_matern52": ("cat", "cont"),
            "additive_cat_grouped_ard_matern52": ("cat", "grouped"),
            "additive_tanimoto_cat_matern52": ("tan", "cat", "cont"),
        }
        if kernel_kind not in kinds:
            raise ValueError(f"unknown kernel kind {kernel_kind!r}")
        components = [(kind, tan if kind == "tan" else cat if kind == "cat" else cont)
                      for kind in kinds[kernel_kind]]
        components = [(kind, d) for kind, d in components if d]
        if not components:
            raise ValueError("kernel has no nonempty components")
        groups = [list(g) for g in continuous_groups]
        if kernel_kind in ("grouped_ard_matern52", "additive_cat_grouped_ard_matern52"):
            if any(not group for group in groups) or sorted(i for g in groups for i in g) != sorted(cont):
                raise ValueError("continuous groups must partition continuous dimensions")
        if kernel_kind == "additive_tanimoto_matern52" and groups:
            if any(not group for group in groups) or sorted(i for group in groups for i in group) != sorted(cont):
                raise ValueError("continuous groups must partition continuous dimensions")
            components = [(kind, dims_) for kind, dims_ in components if kind != "cont"]
            components.extend(("cont", group) for group in groups)
        scale_refs: list[float] = []
        for kind, dims_ in components:
            if kind == "tan":
                continue
            if kind == "cat":
                scale_refs.append(1.0)
            elif kind == "cont":
                scale_refs.append(math.sqrt(max(len(dims_), 1)))
            elif kind == "ard":
                scale_refs.extend([math.sqrt(max(len(dims_), 1))] * len(dims_))
            else:
                scale_refs.extend(math.sqrt(max(len(g), 1)) for g in groups)
        nscale = len(scale_refs)
        log_refs = [math.log(max(ref, 1.0)) for ref in scale_refs]
        nweight = len(components) if len(components) > 1 else 0
        lo_bounds = [lr - 4.0 for lr in log_refs] + [-4.0] * nweight + [-9.0]
        hi_bounds = [lr + 4.0 for lr in log_refs] + [4.0] * nweight + [0.0]

        def spec_for(p):
            offset, parts = 0, []
            weights = np.exp(p[nscale:nscale + nweight] - np.max(p[nscale:nscale + nweight])) if nweight else [1.0]
            weights = weights / np.sum(weights)
            for (kind, dims_), weight in zip(components, weights, strict=True):
                part = {"dims": dims_, "weight": float(weight)}
                if kind == "tan":
                    part["type"] = "tanimoto"
                elif kind == "ard":
                    part.update(type="ard_matern52", lengthscales=np.exp(p[offset:offset + len(dims_)]).tolist())
                    offset += len(dims_)
                elif kind == "grouped":
                    scale_by_dim = {d: float(np.exp(p[offset + i])) for i, group in enumerate(groups) for d in group}
                    part.update(type="ard_matern52", lengthscales=[scale_by_dim[d] for d in dims_])
                    offset += len(groups)
                else:
                    part.update(type="categorical" if kind == "cat" else "matern52", lengthscale=float(np.exp(p[offset])))
                    offset += 1
                parts.append(part)
            return {"type": "additive", "components": parts, "noise": float(np.exp(p[-1]))}

        eye = np.eye(len(self.X))
        blocks = []
        for kind, dims_ in components:
            sub = self.Xz[:, dims_]
            if kind == "tan":
                data = kernel_matrix(sub, sub, {"type": "tanimoto"})
            elif kind == "cat":
                data = _cat_mismatch(sub, sub)
            elif kind == "cont":
                sq = np.sum(sub * sub, axis=1)
                data = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * sub @ sub.T, 0))
            else:
                # Each scale applies to a dimension or a group of dimensions.
                scale_groups = [[d] for d in dims_] if kind == "ard" else groups
                data = np.stack([np.sum((self.Xz[:, None, g] - self.Xz[None, :, g]) ** 2, axis=2)
                                 for g in scale_groups])
            blocks.append((kind, data))

        def objective(p, fit=False):
            spec = spec_for(p)
            offset = 0
            kernel = np.zeros_like(eye)
            for (kind, data), part in zip(blocks, spec["components"], strict=True):
                if kind == "tan":
                    block = data
                elif kind == "cat":
                    block = np.exp(-data / part["lengthscale"])
                    offset += 1
                else:
                    if kind == "cont":
                        r = data / part["lengthscale"]
                        offset += 1
                    else:
                        count = len(data)
                        d2 = np.tensordot(np.exp(-2 * p[offset:offset + count]), data, axes=(0, 0))
                        r = np.sqrt(np.maximum(d2, 0))
                        offset += count
                    block = (1 + np.sqrt(5.0) * r + 5.0 / 3.0 * r * r) * np.exp(-np.sqrt(5.0) * r)
                kernel += part["weight"] * block
            if fit:
                # Serialize exactly the same kernel used for posterior reconstruction.
                kernel = kernel_matrix(self.Xz, self.Xz, spec)
            for jitter in (1e-8, 1e-7, 1e-6, 1e-5):
                try:
                    chol = np.linalg.cholesky(kernel + (spec["noise"] + jitter) * eye)
                    alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, yz))
                    value = float(-0.5 * yz @ alpha - np.log(np.diag(chol)).sum())
                    return (value, chol, alpha, spec) if fit else value
                except np.linalg.LinAlgError:
                    continue
            return (-np.inf, None, None, spec) if fit else -np.inf

        best, value = None, -np.inf
        for scale, noise in itertools.product((0.3, 1.0, 3.0), (1e-4, 0.1)):
            p = np.array([lr + math.log(scale) for lr in log_refs] + [0.0] * nweight + [math.log(noise)])
            score = objective(p)
            if score > value:
                best, value = p, score
        if best is None:
            return
        step = 1.0
        for _ in range(4):
            for i in range(len(best)):
                for sign in (-1, 1):
                    trial = best.copy()
                    trial[i] = np.clip(trial[i] + sign * step, lo_bounds[i], hi_bounds[i])
                    score = objective(trial)
                    if score > value:
                        best, value = trial, score
            step *= 0.5
        _, self.L, self.alpha, self.kernel = objective(best, True)
        self.L_inv = np.linalg.solve(self.L, eye)
        self.ready, self.fit_status = True, "fitted"

    def predict_record(self, candidate_id, vector, *, beta=1.0):
        if self.ready:
            mean, std = _predict(self, vector)
        else:
            scores = [o.scalar_score for o in self.observations]
            mean = float(np.mean(scores)) if scores else 0.0
            std = max(float(np.std(scores)), 0.25) if scores else 0.25
        return BOPrediction.scalar(candidate_id, mean=mean, std=std, acquisition_score=mean + beta * std)

    def _fast_gp_dict(self):
        return _fast_gp_dict(self)

    def snapshot_fields(self):
        return {"x_mean": self.x_mean.tolist(), "x_scale": self.x_std.tolist(),
                "training_features": self.Xz.tolist(), "alpha": self.alpha.tolist(),
                "cholesky": self.L.tolist(), "target_mean": self.y_mean,
                "target_scale": self.y_std, "kernel": self.kernel}


class ModularGPSelector:
    def __init__(self, *, objective_name, direction, kernel_kind, categorical_dims=(), tanimoto_dims=(),
                 continuous_dims=(), continuous_groups=(), feature_version="", pool_size=128,
                 seed=0, beta=2.0, name="ucb_kb", feature_scale_floor=0.2,
                 min_training_observations=2):
        if name not in ("ucb_topk", "ucb_kb", "ei_kb", "ts_batch"):
            raise ValueError("unsupported selector")
        self.objective_name, self.direction, self.name = objective_name, direction, name
        self.pool_size, self.seed, self.beta = pool_size, seed, beta
        self.gp_args = dict(kernel_kind=kernel_kind, categorical_dims=categorical_dims,
                            tanimoto_dims=tanimoto_dims, continuous_dims=continuous_dims,
                            continuous_groups=continuous_groups, feature_version=feature_version,
                            feature_scale_floor=feature_scale_floor,
                            min_training_observations=min_training_observations)
        self.fit([])

    def describe(self):
        return AcquisitionSpec(name=self.name, objective_names=(self.objective_name,),
                               score_direction="maximize", selection_rule=self.name,
                               parameters={"beta": self.beta, "pool_size": self.pool_size, "seed": self.seed})

    def fit(self, history):
        self.history, self.history_excluded = [], 0
        sign = -1.0 if self.direction == "minimize" else 1.0
        dims = sum(len(self.gp_args[k]) for k in ("categorical_dims", "tanimoto_dims", "continuous_dims"))
        for item in history:
            try:
                feature = item.feature
                if (feature is None or not feature.metadata.get("representable", True)
                        or len(feature.values) != dims or feature.version != self.gp_args["feature_version"]
                        or not np.isfinite(feature.values).all() or not math.isfinite(item.scalar_score)):
                    raise ValueError("invalid observation")
                self.history.append(BOObservation(item.candidate_id, (sign * item.scalar_score,), feature))
            except (TypeError, ValueError):
                self.history_excluded += 1
        self.gp = ModularGPSurrogate(self.history, **self.gp_args)

    def select(self, candidates, representations, *, count=1, round_idx=0):
        if count < 1:
            raise ValueError("selection count must be positive")
        by_id = {c.candidate_id: c for c in candidates}
        candidates = [by_id[key] for key in sorted(by_id)]
        if len(candidates) > self.pool_size:
            import random

            candidates = random.Random(f"{self.seed}:{round_idx}").sample(candidates, self.pool_size)
        if not self.gp.ready:
            order = np.random.default_rng(self.seed + round_idx).permutation(len(candidates))
            return BOSelectionResult(tuple(candidates[i].candidate_id for i in order[:count]),
                                     fallback_reason="gp_unavailable")
        if not candidates:
            return BOSelectionResult(())
        from ldm_rl.reward.gp_joint import gp_joint
        from ldm_rl.reward.qei import joint_samples

        vectors = [representations[c.candidate_id].values for c in candidates]
        means, cov = gp_joint(self.gp._fast_gp_dict(), vectors)
        initial_std = np.sqrt(np.maximum(np.diag(cov), 0))
        scores = None
        remaining, chosen = list(range(len(candidates))), []
        samples = None
        if self.name == "ts_batch":
            rng = np.random.default_rng(self.seed + round_idx)
            samples = joint_samples(means, cov, rng.standard_normal((min(count, len(candidates)), len(candidates))))
        incumbent = max(o.scalar_score for o in self.history)
        for step in range(min(count, len(candidates))):
            std = np.sqrt(np.maximum(np.diag(cov), 0))
            if self.name == "ei_kb":
                improvement = means - incumbent
                z = np.divide(improvement, std, out=np.zeros_like(std), where=std > 0)
                cdf = np.array([0.5 * (1 + math.erf(float(v) / math.sqrt(2))) for v in z])
                current = np.where(std > 0, improvement * cdf + std * np.exp(-z * z / 2) / math.sqrt(2 * math.pi),
                                   np.maximum(improvement, 0))
            elif samples is not None:
                current = samples[step]
            else:
                current = means + self.beta * std
            if scores is None:
                scores = current.copy()
            best = min(remaining, key=lambda i: (-current[i], candidates[i].candidate_id))
            scores[best] = current[best]
            chosen.append(best)
            remaining.remove(best)
            if self.name in ("ucb_kb", "ei_kb"):
                denom = max(float(cov[best, best]), 0.0) + max(self.gp.kernel["noise"] * self.gp.y_std ** 2, 0.0)
                if denom > 0.0:
                    cov -= np.outer(cov[:, best], cov[best, :]) / denom
        predictions = tuple(BOPrediction.scalar(c.candidate_id, mean=float(means[i]), std=float(initial_std[i]),
                                                acquisition_score=float(scores[i]))
                            for i, c in enumerate(candidates))
        return BOSelectionResult(tuple(candidates[i].candidate_id for i in chosen), predictions=predictions)
