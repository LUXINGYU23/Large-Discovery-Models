"""Receipt parsing. Legacy Datum is pKd minus 7; BO history uses absolute pKd."""
from dataclasses import dataclass
from math import log10
import math
import numpy as np
from tasks.minibinder.core.protocol import MOLAR
from tasks.minibinder.core.schedule import FAST, AFFINITY
from tasks.minibinder.bo.channels import BINARY, TARGET
PKD_CENTER = 7.0
COMPUTE = "compute_score"
CHANNELS = (FAST, AFFINITY, COMPUTE)
@dataclass(frozen=True)
class Datum:
    sequence: str
    channel: str
    value: float | None = None
    lower: float = -np.inf
    upper: float = np.inf


def assay_datum(observation):
    receipt = observation.evaluation.metadata.get("receipt") or {}
    if observation.evaluation.status != "succeeded" or receipt.get("outcome") != "valid":
        return None
    return measurement_datum(observation.candidate.payload["sequence"], receipt["assay"], receipt["measurement"])


def measurement_datum(sequence, assay, measurement):
    if assay == FAST:
        return Datum(sequence, FAST, float(measurement["binding_detected"]))
    kd = measurement["kd"]
    offset = -log10(MOLAR[kd["unit"]]) - PKD_CENTER
    relation = kd["relation"]
    if relation == "interval":
        return Datum(sequence, AFFINITY, lower=offset - log10(kd["upper"]), upper=offset - log10(kd["lower"]))
    value = offset - log10(kd["value"])
    if relation == "eq":
        return Datum(sequence, AFFINITY, value)
    if relation in ("lt", "le"):
        return Datum(sequence, AFFINITY, lower=value)
    return Datum(sequence, AFFINITY, upper=value)


def assay_history_row(index, sequence, assay, measurement):
    datum = measurement_datum(sequence, assay, measurement)
    channel = BINARY if assay == FAST else TARGET
    # The legacy task parser centers affinity at pKd=7. This sequence-space GP
    # and its censoring/acquisition use absolute pKd (prior 6, bounds 5.5..8.5).
    offset = PKD_CENTER if channel == TARGET else 0.
    return [index, channel, math.nan if datum.value is None else datum.value+offset,
            datum.lower+offset, datum.upper+offset]
