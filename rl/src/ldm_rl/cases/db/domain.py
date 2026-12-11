"""Discovery-Bench candidate domain backed by the task's declarative encoder."""

from ldm_tts.contracts import Candidate, CandidateRejection


class DiscoveryBenchDomain:
    """Admit and serialize candidates using the task encoder's canonicalizer."""

    def __init__(self, case, encoder):
        self.case = case
        self.encoder = encoder

    def admit(self, proposal):
        result = self.encoder.canonicalize(proposal.payload)
        if result is None:
            return CandidateRejection("invalid_candidate", source=proposal.source)
        data, key = result
        max_bytes = self.case.candidate.get("max_bytes")
        if max_bytes is not None and len(data) > max_bytes:
            return CandidateRejection("invalid_candidate", source=proposal.source)
        return Candidate(key, data.decode("utf-8"), key, source=proposal.source)

    def native_files(self, payload):
        result = self.encoder.canonicalize(payload)
        if result is None:
            raise ValueError("invalid candidate")
        return {"candidate.json": result[0]}
