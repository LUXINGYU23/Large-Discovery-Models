"""Exact modular Gaussian process surrogates and batch BO selectors."""
import itertools
import math
import random

import numpy as np
from ldm_tts.contracts import AcquisitionSpec
from ldm_tts.optimization.records import BOObservation, BOPrediction, BOSelectionResult

_SQRT5, _SQRT2, _INV_SQRT2PI = math.sqrt(5.0), math.sqrt(2.0), 1.0 / math.sqrt(2.0 * math.pi)
_KERNEL_KINDS = {
    "matern52": ("cont",), "ard_matern52": ("ard",), "grouped_ard_matern52": ("grouped",),
    "tanimoto": ("tan",), "categorical": ("cat",), "additive_tanimoto_matern52": ("tan", "cont"),
    "additive_cat_matern52": ("cat", "cont"), "additive_tanimoto_cat_matern52": ("tan", "cat", "cont"),
}
_m52 = lambda r: (1.0 + (sr := _SQRT5 * r) + (5.0 / 3.0) * (r * r)) * np.exp(-sr)
_sq_dists = lambda a, b: np.maximum(np.sum(a * a, axis=1)[:, None] + np.sum(b * b, axis=1)[None, :] - 2.0 * (a @ b.T), 0.0)
_tanimoto = lambda dot, lsq, rsq: np.divide(dot, d := lsq + rsq - dot, out=np.where((lsq == 0.0) & (rsq == 0.0), 1.0, 0.0), where=d > 0.0)


def _cat_mismatch(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if (d := left.shape[1]) == 0:
        return np.zeros((len(left), len(right)), dtype=float)
    if left.shape[0] * right.shape[0] * d <= 5_000_000:
        return np.mean(left[:, None, :] != right[None, :, :], axis=2)
    out = np.zeros((len(left), len(right)), dtype=float)
    for dim in range(d):
        out += left[:, None, dim] != right[None, :, dim]
    return out / d

def kernel_matrix(left: np.ndarray, right: np.ndarray, spec: dict) -> np.ndarray:
    left, right, kind = np.asarray(left, dtype=float), np.asarray(right, dtype=float), spec["type"]
    if kind == "additive":
        return sum(c["weight"] * kernel_matrix(left[:, c["dims"]], right[:, c["dims"]], c) for c in spec["components"])
    if kind == "tanimoto":
        return _tanimoto(left @ right.T, np.sum(left * left, axis=1)[:, None], np.sum(right * right, axis=1)[None, :])
    if kind == "ard_matern52":
        scales = np.asarray(spec["lengthscales"], dtype=float)
        left, right, ls = left / scales, right / scales, 1.0
    else:
        ls = float(spec["lengthscale"])
    if kind == "categorical":
        return np.exp(-_cat_mismatch(left, right) / ls)
    d2 = _sq_dists(left, right)
    if kind == "rbf":
        return np.exp(-0.5 * d2 / (ls * ls))
    if kind in ("matern52", "ard_matern52"):
        return _m52(np.sqrt(d2) / ls)
    raise ValueError(f"unknown kernel type {kind!r}")

def _cholesky_mll(kernel: np.ndarray, noise: float, eye: np.ndarray, yz: np.ndarray, fit: bool):
    for jitter in (1e-8, 1e-7, 1e-6, 1e-5):
        try:
            chol = np.linalg.cholesky(kernel + (noise + jitter) * eye)
            v = np.linalg.solve(chol, yz)
            val = float(-0.5 * (v @ v) - np.log(np.diag(chol)).sum())
            return (val, chol, np.linalg.solve(chol.T, v)) if fit else val
        except np.linalg.LinAlgError:
            continue
    return (-np.inf, None, None) if fit else -np.inf


class ModularGPSurrogate:
    """Exact GP whose fitted kernel is also the serialized posterior kernel."""
    def __init__(self, observations, *, kernel_kind, categorical_dims=(), tanimoto_dims=(), continuous_dims=(),
                 continuous_groups=(), feature_version="", feature_scale_floor=0.2, target_scale_floor=None, min_training_observations=2):
        self.observations, self.feature_version, self.ready = list(observations), feature_version, False
        self.fit_status = "prior" if not self.observations else "fallback"
        if len(self.observations) < min_training_observations:
            return
        self.X = np.asarray([o.feature_vector for o in self.observations], dtype=float)
        self.y = np.asarray([o.scalar_score for o in self.observations], dtype=float)
        cat, tan, cont = list(categorical_dims), list(tanimoto_dims), list(continuous_dims)
        if sorted(cat + tan + cont) != list(range(self.X.shape[1])):
            raise ValueError("feature dimensions must partition the vector")
        self.x_mean, self.x_std = np.zeros(self.X.shape[1]), np.ones(self.X.shape[1])
        if cont:
            self.x_mean[cont], self.x_std[cont] = self.X[:, cont].mean(axis=0), np.maximum(self.X[:, cont].std(axis=0), feature_scale_floor)
        self.Xz, self.y_mean = (self.X - self.x_mean) / self.x_std, float(self.y.mean())
        self.y_std = float(self.y.std()) + 1e-9 if target_scale_floor is None else max(float(self.y.std()), target_scale_floor)
        yz = (self.y - self.y_mean) / self.y_std
        if kernel_kind not in _KERNEL_KINDS:
            raise ValueError(f"unknown kernel kind {kernel_kind!r}")
        comps = [(k, d) for k in _KERNEL_KINDS[kernel_kind] for d in (tan if k == "tan" else cat if k == "cat" else cont,) if d]
        if not comps:
            raise ValueError("kernel has no nonempty components")
        groups = [list(g) for g in continuous_groups]
        if (kernel_kind == "grouped_ard_matern52" or (kernel_kind == "additive_tanimoto_matern52" and groups)) and (
            any(not g for g in groups) or sorted(i for g in groups for i in g) != sorted(cont)
        ):
            raise ValueError("continuous groups must partition continuous dimensions")
        if kernel_kind == "additive_tanimoto_matern52" and groups:
            comps = [(k, d) for k, d in comps if k != "cont"] + [("cont", g) for g in groups]
        precomp = [
            (k, d, kernel_matrix(sub, sub, {"type": "tanimoto"}) if k == "tan" else _cat_mismatch(sub, sub) if k == "cat"
             else np.sqrt(_sq_dists(sub, sub)) if k == "cont" else np.moveaxis((sub[:, None, :] - sub[None, :, :]) ** 2, 2, 0) if k == "ard"
             else np.stack([_sq_dists(self.Xz[:, g], self.Xz[:, g]) for g in groups], axis=0))
            for k, d in comps for sub in (self.Xz[:, d],)
        ]
        nscale = sum(len(d) if k == "ard" else len(groups) if k == "grouped" else 0 if k == "tan" else 1 for k, d in comps)
        nweight, eye = len(comps) if len(comps) > 1 else 0, np.eye(len(self.X))
        _weights = lambda p: np.array([1.0]) if not nweight else (w := np.exp(p[nscale:nscale + nweight] - np.max(p[nscale:nscale + nweight]))) / np.sum(w)
        def build_kernel(p):
            off, total = 0, np.zeros_like(eye)
            for (kind, _, data), w in zip(precomp, _weights(p), strict=True):
                if kind == "tan":
                    km = data
                elif kind in ("cat", "cont"):
                    km = np.exp(-data / math.exp(float(p[off]))) if kind == "cat" else _m52(data / math.exp(float(p[off])))
                    off += 1
                else:
                    cnt = data.shape[0]
                    km = _m52(np.sqrt(np.maximum(np.tensordot(np.exp(-2.0 * p[off:off + cnt]), data, axes=(0, 0)), 0.0)))
                    off += cnt
                total += float(w) * km
            return total
        def spec_for(p):
            off, parts = 0, []
            for (kind, d), w in zip(comps, _weights(p), strict=True):
                part = {"dims": d, "weight": float(w)}
                if kind == "tan":
                    part["type"] = "tanimoto"
                elif kind == "ard":
                    part.update(type="ard_matern52", lengthscales=np.exp(p[off:off + len(d)]).tolist())
                    off += len(d)
                elif kind == "grouped":
                    smap = {dim: float(np.exp(p[off + i])) for i, g in enumerate(groups) for dim in g}
                    part.update(type="ard_matern52", lengthscales=[smap[dim] for dim in d])
                    off += len(groups)
                else:
                    part.update(type="categorical" if kind == "cat" else "matern52", lengthscale=float(np.exp(p[off])))
                    off += 1
                parts.append(part)
            return {"type": "additive", "components": parts, "noise": float(np.exp(p[-1]))}
        single_ard = len(precomp) == 1 and precomp[0][0] in ("ard", "grouped")
        ard_blocks, best, value = precomp[0][2] if single_ard else None, None, -np.inf
        for scale, noise in itertools.product((0.3, 1.0, 3.0), (1e-4, 0.1)):
            p = np.array([math.log(scale)] * nscale + [0.0] * nweight + [math.log(noise)])
            if (sc := _cholesky_mll(build_kernel(p), math.exp(float(p[-1])), eye, yz, False)) > value:
                best, value = p, sc
        if best is None:
            return
        step = 1.0
        cur_d2 = np.tensordot(np.exp(-2.0 * best[:nscale]), ard_blocks, axes=(0, 0)) if single_ard else None
        cur_k = _m52(np.sqrt(np.maximum(cur_d2, 0.0))) if single_ard else None
        for _ in range(4):
            for i in range(len(best)):
                lo, hi = (-9.0, 0.0) if i == len(best) - 1 else (-4.0, 4.0)
                for sign in (-1, 1):
                    if (nv := float(np.clip(best[i] + sign * step, lo, hi))) == best[i]:
                        continue
                    if single_ard and i < nscale:
                        td2 = cur_d2 + (math.exp(-2.0 * nv) - math.exp(-2.0 * best[i])) * ard_blocks[i]
                        tk = _m52(np.sqrt(np.maximum(td2, 0.0)))
                        if (sc := _cholesky_mll(tk, math.exp(float(best[-1])), eye, yz, False)) > value:
                            best[i], value, cur_d2, cur_k = nv, sc, td2, tk
                    elif single_ard and i == len(best) - 1:
                        if (sc := _cholesky_mll(cur_k, math.exp(nv), eye, yz, False)) > value:
                            best[i], value = nv, sc
                    else:
                        trial = best.copy()
                        trial[i] = nv
                        if (sc := _cholesky_mll(build_kernel(trial), math.exp(float(trial[-1])), eye, yz, False)) > value:
                            best, value = trial, sc
            step *= 0.5
        _, self.L, self.alpha = _cholesky_mll(cur_k if single_ard else build_kernel(best), math.exp(float(best[-1])), eye, yz, True)
        self.L_inv, self.kernel = np.linalg.solve(self.L, eye), spec_for(best)
        self._prior_var, self._pred_blocks = float(sum(c["weight"] for c in self.kernel["components"])), []
        for c in self.kernel["components"]:
            d, w, kind = np.asarray(c["dims"], dtype=np.intp), float(c["weight"]), c["type"]
            sub = self.Xz[:, d]
            if kind == "tanimoto":
                self._pred_blocks.append(("tan", w, d, sub, np.sum(sub * sub, axis=1), None))
            elif kind == "categorical":
                self._pred_blocks.append(("cat", w, d, sub, None, 1.0 / float(c["lengthscale"])))
            else:
                inv = 1.0 / (float(c["lengthscale"]) if kind == "matern52" else np.asarray(c["lengthscales"], dtype=float))
                sc = sub * inv
                self._pred_blocks.append(("m52", w, d, sc, np.sum(sc * sc, axis=1), inv))
        self.ready, self.fit_status = True, "fitted"

    def _fast_gp_dict(self):
        return {"available": True, "x_mean": self.x_mean, "x_scale": self.x_std, "training_features": self.Xz, "alpha": self.alpha,
                "cholesky": self.L, "_l_inv": self.L_inv, "target_mean": self.y_mean, "target_scale": self.y_std, "kernel": self.kernel}

    def predict_record(self, candidate_id, vector, *, beta=1.0):
        if self.ready:
            xz, cross = (np.asarray(vector, dtype=float) - self.x_mean) / self.x_std, np.zeros(len(self.Xz), dtype=float)
            for kind, w, d, sub, sub_sq, scale in self._pred_blocks:
                v = xz[d]
                k = (_tanimoto(sub @ v, sub_sq, float(v @ v)) if kind == "tan"
                     else np.exp(-np.mean(sub != v, axis=1) * scale) if kind == "cat"
                     else _m52(np.sqrt(np.maximum(sub_sq + float((vs := v * scale) @ vs) - 2.0 * (sub @ vs), 0.0))))
                cross += w * k
            proj = self.L_inv @ cross
            mean, std = self.y_mean + float(cross @ self.alpha) * self.y_std, math.sqrt(max(self._prior_var - float(proj @ proj), 1e-9)) * self.y_std
        else:
            scores = [o.scalar_score for o in self.observations]
            mean, std = (float(np.mean(scores)), max(float(np.std(scores)), 0.25)) if scores else (0.0, 0.25)
        return BOPrediction.scalar(candidate_id, mean=mean, std=std, acquisition_score=mean + beta * std)

    def snapshot_fields(self):
        return {"x_mean": self.x_mean.tolist(), "x_scale": self.x_std.tolist(), "training_features": self.Xz.tolist(), "alpha": self.alpha.tolist(),
                "cholesky": self.L.tolist(), "target_mean": self.y_mean, "target_scale": self.y_std, "kernel": self.kernel}


class AdditiveGPSurrogate(ModularGPSurrogate):
    def __init__(self, observations, *, categorical_dims, continuous_dims, **kwargs):
        self.categorical_dims, self.continuous_dims = list(categorical_dims), list(continuous_dims)
        super().__init__(observations, kernel_kind="additive_cat_matern52", categorical_dims=self.categorical_dims, continuous_dims=self.continuous_dims, **kwargs)


class ModularGPSelector:
    _allowed_names = ("ucb_topk", "ucb_kb", "ei_kb", "ts_batch")
    def __init__(self, *, objective_name, direction, kernel_kind, categorical_dims=(), tanimoto_dims=(), continuous_dims=(), continuous_groups=(),
                 feature_version="", pool_size=128, seed=0, beta=2.0, name="ucb_kb", feature_scale_floor=0.2, min_training_observations=2):
        if name not in self._allowed_names:
            raise ValueError("unsupported selector")
        self.objective_name, self.direction, self.name, self.pool_size, self.seed, self.beta = objective_name, direction, name, pool_size, seed, beta
        self.gp_args = dict(kernel_kind=kernel_kind, categorical_dims=categorical_dims, tanimoto_dims=tanimoto_dims, continuous_dims=continuous_dims,
                            continuous_groups=continuous_groups, feature_version=feature_version, feature_scale_floor=feature_scale_floor,
                            min_training_observations=min_training_observations)
        self.fit([])

    def describe(self):
        return AcquisitionSpec(self.name, (self.objective_name,), "maximize", self.name, {"beta": self.beta, "pool_size": self.pool_size, "seed": self.seed})

    def fit(self, history):
        self.history, self.history_excluded, sign = [], 0, -1.0 if self.direction == "minimize" else 1.0
        dims = sum(len(self.gp_args[k]) for k in ("categorical_dims", "tanimoto_dims", "continuous_dims"))
        for item in history:
            try:
                f = item.feature
                if (f is None or not f.metadata.get("representable", True) or len(f.values) != dims
                        or f.version != self.gp_args["feature_version"] or not np.isfinite(f.values).all() or not math.isfinite(item.scalar_score)):
                    raise ValueError("invalid observation")
                self.history.append(BOObservation(item.candidate_id, (sign * item.scalar_score,), f))
            except (TypeError, ValueError):
                self.history_excluded += 1
        self.gp = ModularGPSurrogate(self.history, **self.gp_args)

    def select(self, candidates, representations, *, count=1, round_idx=0):
        if count < 1:
            raise ValueError("selection count must be positive")
        by_id = {c.candidate_id: c for c in candidates}
        candidates = [by_id[k] for k in sorted(by_id)]
        if len(candidates) > self.pool_size:
            candidates = random.Random(f"{self.seed}:{round_idx}").sample(candidates, self.pool_size)
        if not self.gp.ready:
            order = np.random.default_rng(self.seed + round_idx).permutation(len(candidates))
            return BOSelectionResult(tuple(candidates[i].candidate_id for i in order[:count]), fallback_reason="gp_unavailable")
        if not candidates:
            return BOSelectionResult(())
        from ldm_rl.reward.gp_joint import gp_joint
        from ldm_rl.reward.qei import joint_samples
        means, cov = gp_joint(self.gp._fast_gp_dict(), [representations[c.candidate_id].values for c in candidates])
        init_std, scores, remaining, chosen, n_pick = np.sqrt(np.maximum(np.diag(cov), 0.0)), None, list(range(len(candidates))), [], min(count, len(candidates))
        samples = joint_samples(means, cov, np.random.default_rng(self.seed + round_idx).standard_normal((n_pick, len(candidates)))) if self.name == "ts_batch" else None
        incumbent, noise_var = max(o.scalar_score for o in self.history), max(self.gp.kernel["noise"] * (self.gp.y_std ** 2), 1e-12)
        for step in range(n_pick):
            std = np.sqrt(np.maximum(np.diag(cov), 0.0))
            if self.name == "ei_kb":
                imp = means - incumbent
                z = np.divide(imp, std, out=np.zeros_like(std), where=std > 0)
                cdf = 0.5 * (1.0 + np.fromiter(map(math.erf, z / _SQRT2), dtype=float, count=len(z)))
                cur = np.where(std > 0, imp * cdf + std * np.exp(-0.5 * z * z) * _INV_SQRT2PI, np.maximum(imp, 0.0))
            else:
                cur = samples[step] if samples is not None else means + self.beta * std
            scores = cur.copy() if scores is None else scores
            best = min(remaining, key=lambda i: (-cur[i], candidates[i].candidate_id))
            scores[best] = cur[best]
            chosen.append(best)
            remaining.remove(best)
            if self.name in ("ucb_kb", "ei_kb"):
                cov -= np.outer(cov[:, best], cov[best, :]) / (max(float(cov[best, best]), 0.0) + noise_var)
        preds = tuple(BOPrediction.scalar(c.candidate_id, mean=float(means[i]), std=float(init_std[i]), acquisition_score=float(scores[i])) for i, c in enumerate(candidates))
        return BOSelectionResult(tuple(candidates[i].candidate_id for i in chosen), predictions=preds)


class HybridGPSelector(ModularGPSelector):
    _allowed_names = ("ucb_topk", "ucb_kb")
    def __init__(self, *, pool_size=16, **kwargs):
        super().__init__(kernel_kind="additive_cat_matern52", pool_size=pool_size, **kwargs)
    def describe(self):
        return AcquisitionSpec(self.name, (self.objective_name,), "maximize", "highest utility UCB", {"beta": self.beta, "pool_size": self.pool_size, "seed": self.seed})
