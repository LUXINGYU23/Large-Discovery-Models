"""D609 candidate domain, representation, and scorer adapter."""
import hashlib
import json
import math
import re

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

from ldm_rl._util import strict_json_loads
from ldm_rl.cases.db import db_evaluate

D609_PEPTIDE_LENGTH, D609_AMINO_ACIDS, D609_CONTINUOUS_DIM = 11, "ARNDCQEGHILKMFPSTWYV", 225
_D609_AA_INDEX, _D609_HYDROPHOBIC = {aa: i for i, aa in enumerate(D609_AMINO_ACIDS)}, "ILVFWYM"
_D609_KD = dict(zip(D609_AMINO_ACIDS, (1.8, -4.5, -3.5, -3.5, 2.5, -3.5, -3.5, -0.4, -3.2, 4.5, 3.8, -3.9, 1.9, 2.8, -1.6, -0.8, -0.7, -0.9, -1.3, 4.2), strict=True))
_D609_BLOSUM62 = tuple(tuple(map(int, row.split())) for row in (
    "4 -1 -2 -2 0 -1 -1 0 -2 -1 -1 -1 -1 -2 -1 1 0 -3 -2 0;-1 5 0 -2 -3 1 0 -2 0 -3 -2 2 -1 -3 -2 -1 -1 -3 -2 -3;"
    "-2 0 6 1 -3 0 0 0 1 -3 -3 0 -2 -3 -2 1 0 -4 -2 -3;-2 -2 1 6 -3 0 2 -1 -1 -3 -4 -1 -3 -3 -1 0 -1 -4 -3 -3;"
    "0 -3 -3 -3 9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1;-1 1 0 0 -3 5 2 -2 0 -3 -2 1 0 -3 -1 0 -1 -2 -1 -2;"
    "-1 0 0 2 -4 2 5 -2 0 -3 -3 1 -2 -3 -1 0 -1 -3 -2 -2;0 -2 0 -1 -3 -2 -2 6 -2 -4 -4 -2 -3 -3 -2 0 -2 -2 -3 -3;"
    "-2 0 1 -1 -3 0 0 -2 8 -3 -3 -1 -2 -1 -2 -1 -2 -2 2 -3;-1 -3 -3 -3 -1 -3 -3 -4 -3 4 2 -3 1 0 -3 -2 -1 -3 -1 3;"
    "-1 -2 -3 -4 -1 -2 -3 -4 -3 2 4 -2 2 0 -3 -2 -1 -2 -1 1;-1 2 0 -1 -3 1 1 -2 -1 -3 -2 5 -1 -3 -1 0 -1 -3 -2 -2;"
    "-1 -1 -2 -3 -1 0 -2 -3 -2 1 2 -1 5 0 -2 -1 -1 -1 -1 1;-2 -3 -3 -3 -2 -3 -3 -3 -1 0 0 -3 0 6 -4 -2 -2 1 3 -1;"
    "-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4 7 -1 -1 -4 -3 -2;1 -1 1 0 -1 0 0 0 -1 -2 -2 0 -1 -2 -1 4 1 -3 -2 -2;"
    "0 -1 0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1 1 5 -2 -2 0;-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1 1 -4 -3 -2 11 2 -3;"
    "-2 -2 -2 -3 -2 -1 -2 -3 2 -1 -1 -2 -1 3 -3 -2 -2 2 7 -1;0 -3 -3 -3 -1 -2 -2 -3 -3 3 1 -2 1 -1 -2 -2 0 -3 -1 4"
).split(";"))


def canonicalize(raw):
    try:
        doc = strict_json_loads(raw)
        if set(doc) != {"peptide_11"} or not isinstance(seq := doc["peptide_11"], str) or not seq.isascii() or len(seq) != 11 or any(a not in _D609_AA_INDEX for a in seq):
            return None
        data = json.dumps({"peptide_11": seq}, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return data, hashlib.sha256(data).hexdigest()
    except (TypeError, ValueError, UnicodeError, RecursionError):
        return None

def protein_features(seq: str) -> tuple[float, ...]:
    idx = tuple(_D609_AA_INDEX[aa] for aa in seq)
    desc = (float(sum(seq.count(a) for a in "KR") - sum(seq.count(a) for a in "DE")),
            math.fsum(_D609_KD[a] for a in seq) / len(seq), float(sum(seq.count(a) for a in "FWY")),
            float(max((len(r) for r in re.findall(f"[{_D609_HYDROPHOBIC}]+", seq)), default=0)),
            sum(seq.count(a) for a in _D609_HYDROPHOBIC) / len(seq))
    return tuple(map(float, idx)) + tuple(float(s) for i in idx for s in _D609_BLOSUM62[i]) + desc

class D609Domain:
    admit = lambda self, p: CandidateRejection("invalid_candidate", source=p.source) if (r := canonicalize(p.payload)) is None else Candidate(r[1], r[0].decode(), r[1], source=p.source)
    def native_files(self, payload):
        if (res := canonicalize(payload)) is None:
            raise ValueError("invalid candidate")
        return {"candidate.json": res[0]}

class D609Encoder:
    version, dimension, candidate_format = "d609-peptide-11-v1", 236, "json"
    describe = lambda self: SurrogateSpaceSpec("vector", "peptide features", "fixed", self.dimension, "D609PeptideEncoder", self.version)
    def encode(self, candidate):
        if (res := canonicalize(candidate.payload)) is None:
            return SurrogateVector((), self.version, candidate.candidate_id, {"representable": False})
        return SurrogateVector(protein_features(json.loads(res[0])["peptide_11"]), self.version, candidate.candidate_id, {"representable": True})

def d609_task_spec(case, *, bo_pool_size, seed):
    return LDMTaskSpec(
        task=case.case_id, candidate_domain=CandidateDomainSpec("peptide", "discrete", 11, "json"),
        objectives=(ObjectiveSpec(case.metric, case.direction),), response_spaces=(ResponseSpaceSpec("candidate", "json", "json"),),
        acquisition=AcquisitionSpec(case.bo["selector"]["name"], (case.metric,), "maximize", "highest utility UCB", {"pool_size": bo_pool_size, "seed": case.bo["selector"]["seed"]}),
        reservoir=ReservoirSpec("peptides", (ReservoirExpansionSpec("emit", "emit_candidate", "candidate", produces_candidates=True),),
                                candidate_validator="d609", deduplication_key="canonical_key", max_size=bo_pool_size),
        surrogate=D609Encoder().describe(),
    )

d609_evaluate = lambda case, scorer, candidate: db_evaluate(case, scorer, candidate, domain=D609Domain())
