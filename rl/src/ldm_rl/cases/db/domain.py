"""Discovery-Bench candidate domain backed by the task's declarative encoder."""

import json

from ldm_tts.contracts import Candidate, CandidateRejection


class DiscoveryBenchDomain:
    """Admit and serialize candidates using the task encoder's canonicalizer."""

    def __init__(self, case, encoder):
        self.case = case
        self.encoder = encoder

    def admit(self, proposal):
        max_bytes = self.case.candidate.get("max_bytes")
        try:
            raw = proposal.payload
            if isinstance(raw, str):
                size = len(raw.encode("utf-8"))
            elif isinstance(raw, (bytes, bytearray)):
                size = len(raw)
            else:
                size = len(json.dumps(raw, allow_nan=False).encode("utf-8"))
            if max_bytes is not None and size > max_bytes:
                return CandidateRejection("invalid_candidate", source=proposal.source)
        except (TypeError, ValueError, OverflowError, RecursionError, UnicodeError):
            return CandidateRejection("invalid_candidate", source=proposal.source)
        result = self.encoder.canonicalize(proposal.payload)
        if result is None:
            return CandidateRejection("invalid_candidate", source=proposal.source)
        data, key = result
        if max_bytes is not None and len(data) > max_bytes:
            return CandidateRejection("invalid_candidate", source=proposal.source)
        return Candidate(key, data.decode("utf-8"), key, source=proposal.source)

    def native_files(self, payload):
        result = self.encoder.canonicalize(payload)
        if result is None:
            raise ValueError("invalid candidate")
        return {"candidate.json": result[0]}
