"""Export one selected structure score as an optional MiniBinder campaign feature."""

import argparse
import csv
import json
from pathlib import Path

from tasks.minibinder.bo.modeling.features import finite_value
from tasks.minibinder.core.protocol import canonical_sequence, nonblank


def build_features(panel, scores, *, metric, source):
    sequences = {}
    seen_sequences = set()
    for candidate in panel:
        candidate_id = nonblank(candidate["candidate_id"], "candidate_id")
        sequence = canonical_sequence(candidate["sequence"])
        if candidate_id in sequences or sequence in seen_sequences:
            raise ValueError("Candidate IDs and canonical sequences must be unique")
        sequences[candidate_id] = sequence
        seen_sequences.add(sequence)
    if not sequences:
        raise ValueError("Candidate panel is empty")

    features = {}
    seen_ids = set()
    for row in scores:
        candidate_id = nonblank(row["candidate_id"], "score candidate_id")
        if candidate_id in seen_ids:
            raise ValueError(f"Duplicate score row for {candidate_id}")
        if candidate_id not in sequences:
            raise ValueError(f"Score candidate {candidate_id} is outside the panel")
        seen_ids.add(candidate_id)
        raw = row[metric]
        if raw is None:
            raise ValueError(f"Malformed score row for {candidate_id}")
        if raw == "":
            continue
        value = finite_value(float(raw), f"{candidate_id} {metric}")
        if not 0 <= value <= 1:
            raise ValueError(f"{candidate_id} {metric} must be in [0, 1]")
        features[sequences[candidate_id]] = {"compute_score": value}
    if not features:
        raise ValueError("No finite structure scores were supplied")
    return {"source": nonblank(source, "source"), "sequences": features}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path, help="Campaign candidate JSON with explicit IDs")
    parser.add_argument("--scores", required=True, type=Path, help="One score row per ID for a single model and protocol")
    parser.add_argument("--metric", choices=("ipSAE", "ipTM"), required=True)
    parser.add_argument("--source", required=True, help="Frozen target construct and prediction/scoring version")
    args = parser.parse_args()
    try:
        panel = json.loads(args.panel.read_text())
        with args.scores.open(newline="") as handle:
            scores = csv.DictReader(handle)
            if not {"candidate_id", args.metric} <= set(scores.fieldnames or []):
                raise ValueError("Score CSV must contain candidate_id and the selected metric")
            result = build_features(panel, scores, metric=args.metric, source=args.source)
    except (OSError, TypeError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
