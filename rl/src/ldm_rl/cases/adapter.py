"""Case operations over Discovery Suite, D609, and Discovery-Bench interfaces."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ldm_tts.contracts import Candidate, CandidateRejection, RawProposal
from ldm_tts.optimization.gp import RBFGPSurrogate
from ldm_tts.optimization.records import BOObservation

from ldm_rl._util import write_json, write_visible_dir

from .config import CaseConfig
from .scorer import LocalDockerScorer, ScorerInfraError, ScorerRunner


class CaseAdapter:
    def __init__(self, case: CaseConfig, scorer: ScorerRunner | None = None):
        self.case, self.scorer = case, scorer or LocalDockerScorer()
        gp, sel = case.bo["gp"], case.bo["selector"]
        common = dict(objective_name=case.metric, direction=case.direction, pool_size=sel["pool_size"], seed=sel["seed"], beta=sel["beta"])
        if case.backend == "d609":
            from .d609.plugin import D609Domain, D609Encoder
            from .gp import HybridGPSelector
            self.domain, self.encoder = D609Domain(), D609Encoder()
            if case.bo["encoder"]["name"] != "D609PeptideEncoder" or case.bo["encoder"]["version"] != self.encoder.version or gp["kernel"] != "additive_cat_matern52":
                raise ValueError("unsupported D609 configuration")
            self.selector = HybridGPSelector(**common, categorical_dims=gp["categorical_dims"], continuous_dims=range(*gp["continuous_dims_range"]),
                                             feature_version=self.encoder.version, name=sel["name"], feature_scale_floor=gp["feature_scale_floor"], min_training_observations=gp["min_fit"])
            return
        if case.backend == "discovery_bench":
            from .db import DiscoveryBenchDomain
            from .db.encoders import make_encoder
            from .gp import ModularGPSelector
            self.encoder = make_encoder(case)
            self.domain = DiscoveryBenchDomain(case, self.encoder)
            self.selector = ModularGPSelector(**common, kernel_kind=gp["kernel"], categorical_dims=self.encoder.categorical_dims, tanimoto_dims=self.encoder.tanimoto_dims,
                                              continuous_dims=self.encoder.continuous_dims, continuous_groups=self.encoder.continuous_groups, feature_version=self.encoder.version,
                                              name=sel["name"], feature_scale_floor=gp["feature_scale_floor"], min_training_observations=gp["min_fit"])
            return
        if case.backend != "discovery_suite":
            raise ValueError(f"unsupported case backend {case.backend!r}")
        from discovery_suite.campaign import CandidateFileDomain
        from discovery_suite.features import ScienceEncoder
        from discovery_suite.scoring import score as ds_score
        from discovery_suite.selection import ScienceGPSelector
        global score
        score = ds_score
        self.ds_id = case.case_id.removeprefix("dev_").upper()
        self.domain, self.encoder = CandidateFileDomain(self.ds_id), ScienceEncoder(self.ds_id)
        if case.bo["encoder"]["name"] != "ScienceEncoder" or case.bo["encoder"]["version"] != self.encoder.version:
            raise ValueError("case encoder does not match the Discovery Suite encoder")
        if gp["kernel"] != "rbf" or gp["lengthscale"] != "sqrt_d":
            raise ValueError("unsupported GP configuration")
        if sel["name"] != "ucb_topk":
            raise ValueError("unsupported selector")
        self.selector = ScienceGPSelector(**common, dimension=self.encoder.dimension, feature_version=self.encoder.version)
        self.fit_gp([])

    def _candidate(self, value):
        if isinstance(value, Candidate):
            return value
        payload = value.read_text(encoding="utf-8") if isinstance(value, Path) else (json.dumps(value, ensure_ascii=False) if isinstance(value, dict) else value)
        return self.domain.admit(RawProposal(payload=payload, source="submission"))

    def public_view(self):
        return {"instruction": (self.case.root / self.case.public["instruction"]).read_text(encoding="utf-8"),
                "files": [self.case.root / "public" / name for name in self.case.public["files"]]}

    def r0_snapshot(self, out_dir):
        out_dir, case = Path(out_dir), self.case
        info = write_visible_dir(out_dir / "visible", self, round_idx=0, rounds_total=case.campaign["rounds"], history=[])
        private = out_dir / "private"
        write_json(private / "gp.json", CaseAdapter(case).gp_snapshot())
        write_json(private / "incumbent.json", {"I_t": None, "candidate_id": None})
        write_json(private / "scorer.json", {"image": case.images["scorer"], **case.scorer})
        (private / "receipts.jsonl").touch()
        write_json(out_dir / "meta.json", {"case_id": case.case_id, "case_version": case.version, "source_run": None, "round": 0,
                                           "gp_available": False, "remaining_evaluations": info["remaining_evaluations"]})
        return out_dir

    def admit(self, files, history):
        measured, results = {item["candidate_id"] for item in history}, []
        for f in files:
            try:
                c = self._candidate(Path(f))
            except (OSError, UnicodeError):
                c = None
            if c is None or isinstance(c, CandidateRejection):
                results.append({"canonical_id": None, "reason": "invalid_candidate_file"})
            elif not self.encoder.encode(c).metadata["representable"]:
                results.append({"canonical_id": None, "reason": "unrepresentable"})
            else:
                results.append({"canonical_id": c.canonical_key, "reason": "already_measured" if c.canonical_key in measured else None})
        return results

    def encode(self, candidates):
        return np.asarray([self.encoder.encode(self._candidate(c)).values for c in candidates], dtype=float).reshape(-1, self.encoder.dimension)

    def fit_gp(self, observations):
        self.fit_selector([BOObservation(c.candidate_id, (float(item["metrics"][self.case.metric]),), self.encoder.encode(c))
                           for item in observations if item["status"] == "succeeded" for c in (self._candidate(item["candidate"]),)])

    def fit_selector(self, history):
        self.selector.fit(history)
        if self.case.backend not in ("d609", "discovery_bench"):
            gp = self.case.bo["gp"]
            self.selector.gp = RBFGPSurrogate(self.selector.history, feature_version=self.encoder.version, lengthscale=math.sqrt(self.encoder.dimension),
                                              feature_scale_floor=gp["feature_scale_floor"], min_training_observations=gp["min_fit"])

    def gp_snapshot(self):
        gp = self.selector.gp
        res = {"schema_version": 1, "case_id": self.case.case_id, "metric": self.case.metric, "direction": self.case.direction,
               "feature_version": self.encoder.version, "dimension": self.encoder.dimension, "training_count": len(self.selector.history),
               "excluded_count": self.selector.history_excluded, "fit_status": gp.fit_status, "available": bool(gp.ready),
               "interpretation": "GP prediction from previously observed successful evaluations; not a measurement",
               **({"candidate_format": self.encoder.candidate_format} if self.encoder.candidate_format is not None else {})}
        if gp.ready:
            res.update(gp.snapshot_fields() if self.case.backend in ("d609", "discovery_bench") else dict(
                x_mean=gp.x_mean.tolist(), x_scale=gp.x_std.tolist(), training_features=gp.Xz.tolist(), alpha=gp.alpha.tolist(),
                cholesky=gp.L.tolist(), lengthscale=gp.lengthscale, target_mean=gp.y_mean, target_scale=gp.y_std))
        return res

    def select(self, pool, observations, *, round_idx=0):
        self.fit_gp(observations)
        by_id = {}
        for item in pool:
            c = self._candidate(item)
            by_id.setdefault(c.candidate_id, c)
        cands = list(by_id.values())
        return [by_id[k] for k in self.selector.select(cands, {c.candidate_id: self.encoder.encode(c) for c in cands},
                                                       count=self.case.bo["selector"]["k"], round_idx=round_idx).selected_candidate_ids]

    def _docker(self, mounts, command, seconds):
        from discovery_suite.numerics import environment as num_env
        env = {**dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS"), "4"), **num_env(self.ds_id)}
        return self.scorer.run(self.case.images["scorer"], mounts, command, min(seconds, self.case.scorer["timeout_sec"]), env)

    def native_files(self, payload):
        if self.case.backend in ("d609", "discovery_bench"):
            return self.domain.native_files(payload)
        from discovery_suite.campaign import native_files
        return native_files(payload, self.domain.case)

    def task_spec(self, *, bo_pool_size, seed):
        if self.case.backend == "d609":
            from .d609.plugin import d609_task_spec
            return d609_task_spec(self.case, bo_pool_size=bo_pool_size, seed=seed)
        if self.case.backend == "discovery_bench":
            from .db import db_task_spec
            return db_task_spec(self.case, bo_pool_size=bo_pool_size, seed=seed, encoder=self.encoder)
        from discovery_suite.campaign import candidate_task_spec
        return candidate_task_spec(self.ds_id, bo_pool_size=bo_pool_size, seed=seed)

    def evaluate(self, candidate):
        candidate = self._candidate(candidate)
        if self.case.backend == "d609":
            from .d609.plugin import d609_evaluate
            return d609_evaluate(self.case, self.scorer, candidate)
        if self.case.backend == "discovery_bench":
            from .db import db_evaluate
            return db_evaluate(self.case, self.scorer, candidate, domain=self.domain)
        from discovery_suite.campaign import case_metadata
        md = {**case_metadata(self.ds_id), "scorer_argv": self.case.scorer["argv"]}
        sb = SimpleNamespace(case_id=self.ds_id, case=md, name=md["candidate_filename"], store=None, docker=self._docker)
        try:
            receipt = score(sb, candidate).to_dict()
        except ScorerInfraError:
            raise
        except Exception as exc:  # noqa: BLE001
            reason, receipt = ("timeout" if isinstance(exc, TimeoutError) else "scorer_failed"), {"status": "failed", "metrics": {}, "error": f"{type(exc).__name__}: {exc}"}
        else:
            reason = {"succeeded": None, "invalid": "invalid_candidate"}.get(receipt["status"], "scorer_failed")
        receipt["scorer"] = self.scorer.descriptor(self.case.images["scorer"])
        public = {"status": receipt["status"], "reason": reason, "metrics": {k: v for k, v in receipt["metrics"].items() if k in self.case.public["metric_keys"]}}
        if reason is not None and reason not in self.case.public["failure_reasons"]:
            raise ValueError(f"failure reason {reason!r} is not configured")
        return public, receipt
