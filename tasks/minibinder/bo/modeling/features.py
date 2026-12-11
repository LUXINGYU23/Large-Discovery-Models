"""Read sequence-keyed model inputs and build explicitly synthetic fixtures."""

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

from tasks.minibinder.core.protocol import nonblank


@dataclass(frozen=True)
class SequenceFeatures:
    compute_score: float | None = None
    embedding: tuple[float, ...] | None = None
    scaffold_id: str | None = None
    alignment: str | None = None


def finite_value(value, label):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def load_features(path: Path | None, sequences, *, fixture=False):
    if path is None:
        if not fixture:
            return {}, None
        features = {}
        for sequence in sequences:
            rng = random.Random(sequence)
            features[sequence] = SequenceFeatures(
                compute_score=rng.gauss(0, 1) if rng.randrange(4) else None,
                embedding=tuple(rng.gauss(0, 1) for _ in range(8)),
            )
        return features, "synthetic_fixture_v1"

    body = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(body, dict) or set(body) != {"source", "sequences"} or not isinstance(body["sequences"], dict):
        raise ValueError("features require a source and an object keyed by canonical sequence")
    source = nonblank(body["source"], "features.source")
    features = {}
    widths = {}
    dimensions = set()
    for sequence, row in body["sequences"].items():
        if sequence not in sequences:
            raise ValueError(f"features contain a sequence outside the candidate panel: {sequence}")
        if not isinstance(row, dict) or row.keys() - SequenceFeatures.__dataclass_fields__.keys():
            raise ValueError("unknown sequence feature fields")
        score = row.get("compute_score")
        embedding = row.get("embedding")
        if embedding is not None:
            if not isinstance(embedding, list) or not embedding:
                raise ValueError("embedding must be a nonempty array")
            embedding = tuple(finite_value(value, "embedding value") for value in embedding)
            dimensions.add(len(embedding))
        scaffold, alignment = row.get("scaffold_id"), row.get("alignment")
        if scaffold is not None or alignment is not None:
            nonblank(scaffold, "scaffold_id")
            if not isinstance(alignment, str) or alignment.replace("-", "") != sequence:
                raise ValueError("alignment must round-trip to the canonical sequence after removing gaps")
            if widths.setdefault(scaffold, len(alignment)) != len(alignment):
                raise ValueError("one scaffold must use a common alignment width")
        features[sequence] = SequenceFeatures(
            compute_score=finite_value(score, "compute_score") if score is not None else None,
            embedding=embedding, scaffold_id=scaffold, alignment=alignment,
        )
    if len(dimensions) > 1:
        raise ValueError("all embeddings must have the same dimension")
    return features, source
