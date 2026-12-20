"""Externally assigned assay and capacity for each round."""

import json
from bisect import bisect_right
from dataclasses import dataclass
from functools import cached_property
from itertools import accumulate

FAST = "supernatant_binding"
AFFINITY = "purified_affinity"
ASSAYS = (FAST, AFFINITY)
SLOTS = 32
DEFAULT_ASSAYS = (FAST,) * 3 + (AFFINITY,) * 3


def validate_round(number):
    if type(number) is not int or number < 1:
        raise ValueError("round must be a positive integer")
    return number


@dataclass(frozen=True)
class Schedule:
    rounds: tuple[tuple[str, int], ...]
    booked_offset: int = 0

    @classmethod
    def load(cls, path, quota, *, wet=False):
        rows = (json.loads(path.read_text(encoding="utf-8")) if path else
                [{"assay": assay, "quota": quota} for assay in DEFAULT_ASSAYS])
        if not isinstance(rows, list) or not rows:
            raise ValueError("schedule must be a nonempty JSON array in round order")
        rounds = []
        for number, row in enumerate(rows, 1):
            if not isinstance(row, dict) or set(row) != {"assay", "quota"} or row["assay"] not in ASSAYS:
                raise ValueError(f"schedule round {number} must specify a supported assay and quota")
            count = row["quota"]
            if type(count) is not int or count < 1:
                raise ValueError(f"schedule round {number}: quota must be positive")
            rounds.append((row["assay"], count))
        schedule = cls(tuple(rounds))
        return schedule

    @cached_property
    def boundaries(self):
        return tuple(n - self.booked_offset for n in accumulate(quota for _, quota in self.rounds))

    def assay(self, number):
        validate_round(number)
        if number > len(self.rounds):
            raise ValueError(f"round {number} is outside the configured schedule")
        return self.rounds[number - 1][0]

    def next_round(self, booked):
        return bisect_right(self.boundaries, booked) + 1

    def to_json(self):
        return [{"assay": assay, "quota": quota} for assay, quota in self.rounds]
