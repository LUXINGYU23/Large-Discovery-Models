"""Seeded synthetic observations. No structure, real target or experimental data are used."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256

import numpy as np
from scipy.special import expit

from ...core.protocol import AMINO_ACIDS, canonical_sequence
from ...core.schedule import AFFINITY, FAST
from ...feedback import FastResult

ALPHABET = np.array(sorted(AMINO_ACIDS))
AA_INDEX = {symbol: i for i, symbol in enumerate(ALPHABET)}
SCENARIOS = {
    "positive": (0.8, 0.8),
    "unrelated": (0.0, 0.0),
    "compute_misleading": (-0.6, 0.8),
    "fast_misleading": (0.8, -0.6),
}
VERSION = "synthetic-minibinder-v1"
V2_SCENARIOS = ("moderate", "proxy_bias")
PKD_MEASUREMENT_NOISE = 0.2


@dataclass(frozen=True)
class Row:
    candidate_id: str
    sequence: str
    round: int
    family: str

    def panel_row(self):
        return {"candidate_id": self.candidate_id, "sequence": self.sequence, "round": self.round}


def random_families(seed, size, *, rounds=6):
    rng = np.random.default_rng(seed)
    lengths = np.round(np.linspace(40, 100, 12)).astype(int)
    prototypes = [rng.choice(ALPHABET, size=length) for length in lengths]
    used = set()
    rows = []
    for number in range(1, rounds + 1):
        for slot in rng.permutation(size):
            family = int(slot % len(prototypes))
            while True:
                variant = prototypes[family].copy()
                positions = rng.choice(len(variant), size=int(rng.integers(3, len(variant) // 3)), replace=False)
                variant[positions] = rng.choice(ALPHABET, size=len(positions))
                sequence = "".join(variant)
                if sequence not in used:
                    break
            used.add(sequence)
            rows.append(Row(f"r{number}-{slot:03d}", sequence, number, f"family-{family:02d}"))
    return rows


class MockOracle:
    def __init__(self, seed, scenario):
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown synthetic scenario: {scenario}")
        self.seed, self.scenario = seed, scenario
        rng = np.random.default_rng(seed + 20173)
        self.symbol = rng.normal(size=(3, 3, 20))
        self.pairs = rng.normal(size=(3, 2, 20, 20))
        calibration = np.array([self.components(row.sequence) for row in random_families(seed + 94051, 720, rounds=1)])
        self.center, self.scale = calibration.mean(axis=0), calibration.std(axis=0)
        combined = self.combine(calibration)
        self.level, self.level_scale = combined.mean(axis=0), combined.std(axis=0)
        latent = (combined - self.level) / self.level_scale
        self.projection = latent[:, 0] @ latent[:, 1:] / (latent[:, 0] @ latent[:, 0])
        self.residual_scale = (latent[:, 1:] - latent[:, :1] * self.projection).std(axis=0)

    @property
    def version(self):
        return f"{VERSION}:{self.seed}:{self.scenario}"

    def components(self, sequence):
        x = np.array([AA_INDEX[symbol] for symbol in sequence])
        third = len(x) // 3
        global_score = self.symbol[:, 0, x].mean(axis=1)
        pair_score = sum(self.pairs[:, j, x[:-gap], x[gap:]].mean(axis=1) for j, gap in enumerate((4, 11))) / 2
        interaction = self.symbol[:, 1, x[:third]].mean(axis=1) * self.symbol[:, 2, x[-third:]].mean(axis=1)
        return np.column_stack((global_score, pair_score, interaction))

    def combine(self, components):
        return ((components - self.center) / self.scale) @ np.array([0.5, 0.35, 0.15])

    @lru_cache(maxsize=8192)
    def latents(self, sequence):
        level = (self.combine(self.components(canonical_sequence(sequence))) - self.level) / self.level_scale
        return float(level[0]), (level[1:] - level[0] * self.projection) / self.residual_scale

    def random(self, sequence, channel):
        key = f"{self.seed}:{channel}:{sequence}".encode()
        return np.random.default_rng(int.from_bytes(sha256(key).digest()[:8], "big"))

    def reference(self, sequence):
        return 7 + self.latents(sequence)[0]

    def compute(self, sequence):
        if self.random(sequence, "missing").random() < 0.2:
            return None
        h, (bias, _) = self.latents(sequence)
        rho = SCENARIOS[self.scenario][0]
        return float(rho * h + np.sqrt(1 - rho ** 2) * bias + self.random(sequence, "compute").normal(0, 0.25))

    def fast_logit(self, sequence):
        h, (_, bias) = self.latents(sequence)
        rho = SCENARIOS[self.scenario][1]
        return -0.5 + 2 * (rho * h + np.sqrt(1 - rho ** 2) * bias)

    def measurement(self, sequence, assay, *, fast_logit_offset=0.0):
        if assay == FAST:
            probability = expit(self.fast_logit(sequence) + fast_logit_offset)
            return {"binding_detected": bool(self.random(sequence, "fast").random() < probability)}
        if assay != AFFINITY:
            raise ValueError("unsupported mock assay")
        pkd = self.reference(sequence) + self.random(sequence, "quantitative").normal(0, PKD_MEASUREMENT_NOISE)
        bound = float(np.clip(pkd, 5.5, 8.5))
        return {"kd": {"value": 10 ** (9 - bound), "unit": "nM",
                       "relation": "gt" if pkd < 5.5 else "lt" if pkd > 8.5 else "eq"}}

    def fast_score(self, spec, *, job_id, public_config_id=None):
        score = self.compute(spec["sequence"])
        if score is None:
            return None
        tag = public_config_id or VERSION
        return FastResult(compute_score=score, artifact_ref=f"synthetic://{tag}/{job_id}", execution_id=job_id)

    def receipt(self, request):
        return {**{key: request[key] for key in ("experiment_id", "sample_id", "assay")},
                "outcome": "valid", "measurement": self.measurement(request["sequence"], request["assay"]),
                "details": {"oracle": self.version}}


class MockOracleV2(MockOracle):
    """Bounded synthetic truth with epistasis missed by the computational proxy."""

    def __init__(self, seed, scenario, *, pkd_center=0.0, pkd_scale=1.0):
        if scenario not in V2_SCENARIOS:
            raise ValueError(f"unknown v2 synthetic scenario: {scenario}")
        super().__init__(seed, "positive")
        self.scenario = scenario
        self.pkd_center, self.pkd_scale = pkd_center, pkd_scale
        rng = np.random.default_rng(seed + 182041)
        self.positions = np.array([rng.choice(32, size=3, replace=False) for _ in range(24)])
        self.epistasis = rng.uniform(-1, 1, size=(24, 20, 20, 20))

    @property
    def version(self):
        return f"synthetic-minibinder-v2:{self.seed}:{self.scenario}"

    @lru_cache(maxsize=8192)
    def signals(self, sequence):
        h, (bias, sample) = self.latents(sequence)
        residues = np.array([AA_INDEX[symbol] for symbol in canonical_sequence(sequence)])
        a, b, c = residues[self.positions * len(residues) // 32].T
        epistasis = np.tanh(np.sqrt(3 / 24) * self.epistasis[np.arange(24), a, b, c].sum())
        composition = np.tanh(h / 2)
        return 0.35 * composition + 0.65 * epistasis, composition, np.tanh(bias / 2), np.tanh(sample)

    def reference(self, sequence):
        return float(7 + self.pkd_scale * (self.signals(sequence)[0] - self.pkd_center))

    def compute(self, sequence):
        if self.random(sequence, "missing").random() < 0.2:
            return None
        hidden, composition, bias, _ = self.signals(sequence)
        score = 0.30 * hidden + 0.25 * composition + 0.45 * bias
        if self.scenario == "proxy_bias":
            # Beyond the proxy's reliable range, its own bias can reward weak candidates.
            score += 0.80 * max(bias - 0.32, 0) * (1 - hidden)
        return float(score + self.random(sequence, "compute").normal(0, 0.10))

    def fast_logit(self, sequence):
        return 1.5 * (self.reference(sequence) - 7) + self.signals(sequence)[3]


def oracle_from_config(seed, scenario, world=None):
    if world is None:
        return MockOracle(seed, scenario)
    return MockOracleV2(seed, scenario, pkd_center=world["pkd_center"], pkd_scale=world["pkd_scale"])


def fast_provider(config):
    oracle = oracle_from_config(int(config.get("seed", 42)), str(config.get("scenario", "positive")), config.get("mock_world"))
    public_id = str(config.get("public_config_id", f"{VERSION}:fast"))
    return (lambda spec, *, job_id: oracle.fast_score(spec, job_id=job_id, public_config_id=public_id)), public_id


def reference_provider(config):
    oracle = oracle_from_config(int(config.get("seed", 42)), str(config.get("scenario", "positive")), config.get("mock_world"))
    return lambda spec: oracle.reference(spec["sequence"])
