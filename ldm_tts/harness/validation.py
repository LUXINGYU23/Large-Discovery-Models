"""Collect independent input errors without changing the submission wire format."""
from __future__ import annotations

import json
from collections import Counter
from typing import Iterable

from .protocol import HarnessSubmissionError


class SubmissionIssues(ValueError):
    def __init__(self, errors: Iterable[HarnessSubmissionError]):
        self.errors = tuple(errors)
        super().__init__(" | ".join(f"{e.path} [{e.code}] {e.message}" for e in self.errors))


def report(errors):
    return {"total": len(errors), "by_code": dict(Counter(e.code for e in errors)),
            "errors": [e.to_dict() for e in errors]}


def kind(value):
    return {dict: "object", list: "array", str: "string", type(None): "null",
            bool: "boolean", int: "number", float: "number"}.get(type(value), "unknown")


def field_errors(value, required, *, path="", label="Submission"):
    if not isinstance(value, dict):
        return [HarnessSubmissionError(path, "object_required",
                f"{label} is {kind(value)}, expected an object.", "Supply a JSON object.")]
    errors = []
    for field in sorted(set(required) ^ value.keys()):
        token = field.replace("~", "~0").replace("/", "~1")
        missing = field not in value
        errors.append(HarnessSubmissionError(
            f"{path}/{token}", "missing_field" if missing else "unexpected_field",
            f"{label} {'is missing' if missing else 'does not allow'} field {json.dumps(field)}.",
            "Add the required field." if missing else "Remove this extra field."))
    return errors
