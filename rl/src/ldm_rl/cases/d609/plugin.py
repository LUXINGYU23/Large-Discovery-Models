"""D609 candidate domain, representation, and scorer adapter."""

import hashlib
import json
import math
import re
import tempfile
from pathlib import Path

from ldm_tts.contracts import (
    AcquisitionSpec,
    Candidate,
    CandidateDomainSpec,
    CandidateRejection,
    LDMTaskSpec,
    ObjectiveSpec,
    ReservoirExpansionSpec,
    ReservoirSpec,
    ResponseSpaceSpec,
    SurrogateSpaceSpec,
)
from ldm_tts.optimization.records import SurrogateVector

from ldm_rl.cases.scorer import ScorerInfraError

D609_PEPTIDE_LENGTH = 11
D609_AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYV"
D609_CONTINUOUS_DIM = D609_PEPTIDE_LENGTH * len(D609_AMINO_ACIDS) + 5
_D609_AA_INDEX = {aa: i for i, aa in enumerate(D609_AMINO_ACIDS)}
_D609_KYTE_DOOLITTLE = dict(zip(D609_AMINO_ACIDS, (
    1.8, -4.5, -3.5, -3.5, 2.5, -3.5, -3.5, -0.4, -3.2, 4.5,
    3.8, -3.9, 1.9, 2.8, -1.6, -0.8, -0.7, -0.9, -1.3, 4.2,
), strict=True))
_D609_HYDROPHOBIC = "ILVFWYM"

# Standard BLOSUM62 20-AA submatrix, in D609_AMINO_ACIDS order on both axes.
# Source: Biopython 1.86 BLOSUM62 table (digest recorded in the feasibility report).
_D609_BLOSUM62 = tuple(tuple(map(int, row.split())) for row in """
 4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0
-1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3
-2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3
-2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3
 0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
-1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2
-1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2
 0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3
-2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3
-1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3
-1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1
-1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2
-1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1
-2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2
 1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2
 0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3
-2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1
 0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4
""".strip().splitlines())


def canonicalize(raw):
    def reject_constant(value):
        raise ValueError(f"invalid constant {value}")

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    try:
        if isinstance(raw, dict):
            doc = raw
        else:
            doc = json.loads(raw, parse_constant=reject_constant, object_pairs_hook=pairs)
        if not isinstance(doc, dict) or set(doc) != {"peptide_11"}:
            raise ValueError("expected peptide_11")
        seq = doc["peptide_11"]
        if (not isinstance(seq, str) or not seq.isascii() or len(seq) != 11
                or any(aa not in _D609_AA_INDEX for aa in seq)):
            raise ValueError("expected 11 uppercase amino acids")
        data = json.dumps({"peptide_11": seq}, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return data, hashlib.sha256(data).hexdigest()
    except (TypeError, ValueError, UnicodeError, RecursionError):
        return None


class D609Domain:
    def admit(self, proposal):
        result = canonicalize(proposal.payload)
        if result is None:
            return CandidateRejection("invalid_candidate", source=proposal.source)
        data, key = result
        return Candidate(key, data.decode("utf-8"), key, source=proposal.source)

    def native_files(self, payload):
        result = canonicalize(payload)
        if result is None:
            raise ValueError("invalid candidate")
        return {"candidate.json": result[0]}


class D609Encoder:
    version = "d609-peptide-11-v1"
    dimension = 236
    candidate_format = "json"

    def describe(self):
        return SurrogateSpaceSpec(kind="vector", representation="peptide features", dimension_policy="fixed",
                                  dimension=self.dimension, encoder="D609PeptideEncoder", version=self.version)

    def encode(self, candidate):
        result = canonicalize(candidate.payload)
        if result is None:
            return SurrogateVector((), self.version, candidate.candidate_id, {"representable": False})
        seq = json.loads(result[0])["peptide_11"]
        indices = tuple(_D609_AA_INDEX[aa] for aa in seq)
        profile = tuple(float(score) for idx in indices for score in _D609_BLOSUM62[idx])
        descriptors = (float(sum(seq.count(aa) for aa in "KR") - sum(seq.count(aa) for aa in "DE")),
                       math.fsum(_D609_KYTE_DOOLITTLE[aa] for aa in seq) / len(seq),
                       float(sum(seq.count(aa) for aa in "FWY")),
                       float(max((len(run) for run in re.findall(f"[{_D609_HYDROPHOBIC}]+", seq)), default=0)),
                       sum(seq.count(aa) for aa in _D609_HYDROPHOBIC) / len(seq))
        return SurrogateVector(tuple(map(float, indices)) + profile + descriptors, self.version,
                               candidate.candidate_id, {"representable": True})


def d609_task_spec(case, *, bo_pool_size, seed):
    response = ResponseSpaceSpec(name="candidate", output_kind="json", parser="json")
    return LDMTaskSpec(
        task=case.case_id,
        candidate_domain=CandidateDomainSpec(name="peptide", kind="discrete", dimension=11,
                                             representation="json"),
        objectives=(ObjectiveSpec(name=case.metric, direction=case.direction),),
        response_spaces=(response,),
        acquisition=AcquisitionSpec(name=case.bo["selector"]["name"], objective_names=(case.metric,),
                                    score_direction="maximize", selection_rule="highest utility UCB",
                                    parameters={"pool_size": bo_pool_size, "seed": case.bo["selector"]["seed"]}),
        reservoir=ReservoirSpec(name="peptides", expansions=(ReservoirExpansionSpec(
            name="emit", action_kind="emit_candidate", response_space="candidate", produces_candidates=True),),
            candidate_validator="d609", deduplication_key="canonical_key", max_size=bo_pool_size),
        surrogate=D609Encoder().describe(),
    )


def d609_evaluate(case, scorer, candidate):
    try:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cand_path, out_dir = root / "candidate.json", root / "out"
            cand_path.write_bytes(D609Domain().native_files(candidate.payload)["candidate.json"])
            out_dir.mkdir()
            argv = [arg.replace("{candidate}", "/input/candidate.json").replace("{report}", "/output/report.json")
                    for arg in case.scorer["argv"]]
            env = {key: str(case.scorer.get("threads", 1)) for key in (
                "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "OPENMM_CPU_THREADS", "TORCH_NUM_THREADS")}
            rc = scorer.run(case.images["scorer"], [(cand_path, "/input/candidate.json", True),
                            (out_dir, "/output", False)], argv, case.scorer["timeout_sec"], env)
            report_path = out_dir / "report.json"
            if rc != 0 and not report_path.is_file():
                raise ValueError(f"scorer exited {rc}")
            receipt = json.loads(report_path.read_text(encoding="utf-8"))
            if rc != 0:
                receipt["scorer_exit_code"] = rc
                if receipt["status"] == "succeeded":
                    receipt["status"] = "failed"
                    receipt["error"] = f"scorer exited {rc} after reporting success"
            if receipt["status"] == "succeeded":
                value = float(receipt["metrics"][case.metric])
                if not math.isfinite(value):
                    raise ValueError("non-finite objective")
                receipt["metrics"][case.metric] = value
            reason = {"succeeded": None, "invalid": "invalid_candidate"}.get(receipt["status"], "scorer_failed")
    except ScorerInfraError:
        raise
    except Exception as exc:  # noqa: BLE001 - scorer errors remain private
        reason = "timeout" if isinstance(exc, TimeoutError) else "scorer_failed"
        receipt = {"status": "failed", "metrics": {}, "error": f"{type(exc).__name__}: {exc}"}
    receipt["scorer"] = scorer.descriptor(case.images["scorer"])
    public = {"status": receipt["status"], "reason": reason,
              "metrics": {k: v for k, v in receipt.get("metrics", {}).items() if k in case.public["metric_keys"]}}
    return public, receipt
