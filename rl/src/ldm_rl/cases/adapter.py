"""Case operations over Discovery Suite's candidate, BO and scoring interfaces.

Candidates are LDM Candidate records or paths to UTF-8 candidate files. Observations
use the snapshot history format; their ``candidate`` is a JSON object or payload.
"""

import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ldm_tts.contracts import Candidate, CandidateRejection, RawProposal
from ldm_tts.optimization.gp import RBFGPSurrogate
from ldm_tts.optimization.records import BOObservation

from .config import CaseConfig
from .scorer import LocalDockerScorer, ScorerInfraError, ScorerRunner


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class CaseAdapter:
    def __init__(self, case: CaseConfig, scorer: ScorerRunner | None = None):
        self.case = case
        self.scorer = scorer or LocalDockerScorer()
        if case.backend == "d609":
            from .d609.plugin import D609Domain, D609Encoder
            from .gp import HybridGPSelector

            self.domain, self.encoder = D609Domain(), D609Encoder()
            gp, selection = case.bo["gp"], case.bo["selector"]
            if (case.bo["encoder"]["name"] != "D609PeptideEncoder"
                    or case.bo["encoder"]["version"] != self.encoder.version
                    or gp["kernel"] != "additive_cat_matern52"):
                raise ValueError("unsupported D609 configuration")
            self.selector = HybridGPSelector(
                objective_name=case.metric, direction=case.direction,
                categorical_dims=gp["categorical_dims"], continuous_dims=range(*gp["continuous_dims_range"]),
                feature_version=self.encoder.version, pool_size=selection["pool_size"],
                seed=selection["seed"], beta=selection["beta"], name=selection["name"],
                feature_scale_floor=gp["feature_scale_floor"], min_training_observations=gp["min_fit"])
            return
        if case.backend == "discovery_bench":
            from .db import DiscoveryBenchDomain
            from .db.encoders import make_encoder
            from .gp import ModularGPSelector

            self.encoder = make_encoder(case)
            self.domain = DiscoveryBenchDomain(case, self.encoder)
            gp, selection = case.bo["gp"], case.bo["selector"]
            self.selector = ModularGPSelector(
                objective_name=case.metric,
                direction=case.direction,
                kernel_kind=gp["kernel"],
                categorical_dims=self.encoder.categorical_dims,
                tanimoto_dims=self.encoder.tanimoto_dims,
                continuous_dims=self.encoder.continuous_dims,
                continuous_groups=self.encoder.continuous_groups,
                feature_version=self.encoder.version,
                pool_size=selection["pool_size"],
                seed=selection["seed"],
                beta=selection["beta"],
                name=selection["name"],
                feature_scale_floor=gp["feature_scale_floor"],
                min_training_observations=gp["min_fit"],
            )
            return
        if case.backend != "discovery_suite":
            raise ValueError(f"unsupported case backend {case.backend!r}")
        from discovery_suite.campaign import CandidateFileDomain
        from discovery_suite.features import ScienceEncoder
        from discovery_suite.scoring import score as ds_score
        from discovery_suite.selection import ScienceGPSelector

        global score
        score = ds_score
        # Development configurations retain the DS case ID after the dev_ prefix.
        self.ds_id = case.case_id.removeprefix("dev_").upper()
        self.domain = CandidateFileDomain(self.ds_id)
        self.encoder = ScienceEncoder(self.ds_id)
        if (
            case.bo["encoder"]["name"] != "ScienceEncoder"
            or case.bo["encoder"]["version"] != self.encoder.version
        ):
            raise ValueError("case encoder does not match the Discovery Suite encoder")
        gp = case.bo["gp"]
        if gp["kernel"] != "rbf" or gp["lengthscale"] != "sqrt_d":
            raise ValueError("unsupported GP configuration")
        selection = case.bo["selector"]
        if selection["name"] != "ucb_topk":
            raise ValueError("unsupported selector")
        self.selector = ScienceGPSelector(
            objective_name=case.metric,
            direction=case.direction,
            dimension=self.encoder.dimension,
            feature_version=self.encoder.version,
            pool_size=selection["pool_size"],
            seed=selection["seed"],
            beta=selection["beta"],
        )
        self.fit_gp([])

    def _candidate(self, value):
        if isinstance(value, Candidate):
            return value
        if isinstance(value, Path):
            payload = value.read_bytes().decode("utf-8")
        elif isinstance(value, dict):
            payload = json.dumps(value, ensure_ascii=False)
        else:
            payload = value
        return self.domain.admit(RawProposal(payload=payload, source="submission"))

    def public_view(self):
        return {
            "instruction": (self.case.root / self.case.public["instruction"]).read_text(encoding="utf-8"),
            "files": [self.case.root / "public" / name for name in self.case.public["files"]],
        }

    def r0_snapshot(self, out_dir):
        out_dir = Path(out_dir)
        visible, private = out_dir / "visible", out_dir / "private"
        (visible / "public").mkdir(parents=True)
        private.mkdir()
        view = self.public_view()
        (visible / "task.md").write_text(view["instruction"], encoding="utf-8")
        for path in view["files"]:
            target = visible / "public" / path.relative_to(self.case.root / "public")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        case = self.case
        remaining = case.campaign["rounds"] * case.bo["selector"]["k"]
        _write_json(
            visible / "state.json",
            {
                "case_id": case.case_id,
                "metric": case.metric,
                "direction": case.direction,
                "round": 0,
                "rounds_total": case.campaign["rounds"],
                "remaining_evaluations": remaining,
                "submit_max_candidates": case.candidate["submit_max"],
            },
        )
        _write_json(visible / "history.json", {"observations": []})
        (visible / "history").mkdir()
        _write_json(private / "gp.json", CaseAdapter(case).gp_snapshot())
        _write_json(private / "incumbent.json", {"I_t": None, "candidate_id": None})
        _write_json(private / "scorer.json", {"image": case.images["scorer"], **case.scorer})
        (private / "receipts.jsonl").touch()
        _write_json(
            out_dir / "meta.json",
            {
                "case_id": case.case_id,
                "case_version": case.version,
                "source_run": None,
                "round": 0,
                "gp_available": False,
                "remaining_evaluations": remaining,
            },
        )
        return out_dir

    def admit(self, files, history):
        measured = {item["candidate_id"] for item in history}
        results = []
        for file in files:
            try:
                candidate = self._candidate(Path(file))
            except (OSError, UnicodeError):
                candidate = None
            if candidate is None or isinstance(candidate, CandidateRejection):
                results.append({"canonical_id": None, "reason": "invalid_candidate_file"})
            elif not self.encoder.encode(candidate).metadata["representable"]:
                results.append({"canonical_id": None, "reason": "unrepresentable"})
            elif candidate.canonical_key in measured:
                results.append({"canonical_id": candidate.canonical_key, "reason": "already_measured"})
            else:
                results.append({"canonical_id": candidate.canonical_key, "reason": None})
        return results

    def encode(self, candidates):
        return np.asarray(
            [self.encoder.encode(self._candidate(c)).values for c in candidates], dtype=float
        ).reshape(-1, self.encoder.dimension)

    def fit_gp(self, observations):
        history = []
        for item in observations:
            if item["status"] != "succeeded":
                continue
            candidate = self._candidate(item["candidate"])
            history.append(
                BOObservation(
                    candidate_id=candidate.candidate_id,
                    objectives=(float(item["metrics"][self.case.metric]),),
                    feature=self.encoder.encode(candidate),
                )
            )
        self.fit_selector(history)

    def fit_selector(self, history):
        self.selector.fit(history)
        if self.case.backend in ("d609", "discovery_bench"):
            return
        gp = self.case.bo["gp"]
        self.selector.gp = RBFGPSurrogate(
            self.selector.history,
            feature_version=self.encoder.version,
            lengthscale=math.sqrt(self.encoder.dimension),
            feature_scale_floor=gp["feature_scale_floor"],
            min_training_observations=gp["min_fit"],
        )

    def gp_snapshot(self):
        gp = self.selector.gp
        result = {
            "schema_version": 1,
            "case_id": self.case.case_id,
            "metric": self.case.metric,
            "direction": self.case.direction,
            "feature_version": self.encoder.version,
            "dimension": self.encoder.dimension,
            "training_count": len(self.selector.history),
            "excluded_count": self.selector.history_excluded,
            "fit_status": gp.fit_status,
            "available": bool(gp.ready),
            "interpretation": "GP prediction from previously observed successful evaluations; not a measurement",
        }
        if self.encoder.candidate_format is not None:
            result["candidate_format"] = self.encoder.candidate_format
        if gp.ready and self.case.backend in ("d609", "discovery_bench"):
            result.update(gp.snapshot_fields())
        elif gp.ready:
            result.update(
                x_mean=gp.x_mean.tolist(),
                x_scale=gp.x_std.tolist(),
                training_features=gp.Xz.tolist(),
                alpha=gp.alpha.tolist(),
                cholesky=gp.L.tolist(),
                lengthscale=gp.lengthscale,
                target_mean=gp.y_mean,
                target_scale=gp.y_std,
            )
        return result

    def select(self, pool, observations, *, round_idx=0):
        self.fit_gp(observations)
        by_id = {}
        for item in pool:
            candidate = self._candidate(item)
            by_id.setdefault(candidate.candidate_id, candidate)
        candidates = list(by_id.values())
        representations = {c.candidate_id: self.encoder.encode(c) for c in candidates}
        result = self.selector.select(
            candidates, representations, count=self.case.bo["selector"]["k"], round_idx=round_idx
        )
        return [by_id[key] for key in result.selected_candidate_ids]

    def _docker(self, mounts, command, seconds):
        from discovery_suite.numerics import environment as numerical_environment

        env = {
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
            "NUMEXPR_NUM_THREADS": "4",
            "TORCH_NUM_THREADS": "4",
            **numerical_environment(self.ds_id),
        }
        return self.scorer.run(
            self.case.images["scorer"], mounts, command,
            min(seconds, self.case.scorer["timeout_sec"]), env,
        )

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

        metadata = case_metadata(self.ds_id)
        metadata["scorer_argv"] = self.case.scorer["argv"]
        sandbox = SimpleNamespace(
            case_id=self.ds_id,
            case=metadata,
            name=metadata["candidate_filename"],
            store=None,
            docker=self._docker,
        )
        try:
            receipt = score(sandbox, candidate).to_dict()
        except ScorerInfraError:
            raise
        except Exception as exc:  # noqa: BLE001 - scorer exceptions must remain private
            reason = "timeout" if isinstance(exc, TimeoutError) else "scorer_failed"
            receipt = {"status": "failed", "metrics": {}, "error": f"{type(exc).__name__}: {exc}"}
        else:
            reason = {"succeeded": None, "invalid": "invalid_candidate"}.get(
                receipt["status"], "scorer_failed"
            )
        receipt["scorer"] = self.scorer.descriptor(self.case.images["scorer"])
        public = {
            "status": receipt["status"],
            "reason": reason,
            "metrics": {k: v for k, v in receipt["metrics"].items() if k in self.case.public["metric_keys"]},
        }
        if reason is not None and reason not in self.case.public["failure_reasons"]:
            raise ValueError(f"failure reason {reason!r} is not configured")
        return public, receipt
