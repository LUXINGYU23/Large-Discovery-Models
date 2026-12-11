"""Read and classify individual teacher-tree leaves from sidecar artifacts."""
import json
import re
from dataclasses import make_dataclass
from pathlib import Path
from typing import Literal

from ldm_rl._util import read_json, read_jsonl
from ldm_rl.normalize import normalize_responses
from ldm_rl.tools.calls import parse_response

_PROVIDER_ERR = re.compile(
    r"(?:\b(?:server_error|internal_server_error|overloaded_error|rate_limit_exceeded|request_timeout|authentication_error|"
    r"invalid_api_key|408|429|500|502|503|504)\b|econnreset|econnrefused|etimedout|fetch failed|provider transport failed|"
    r"stream_read_error|stream ended before a terminal response)", re.I)
_OVERFLOW_ERR = re.compile(r"context_length_exceeded|maximum context length|context window.*(?:exceed|too (?:large|long))", re.I)
_RESUME_PREFIX = "Continue the interrupted turn from your existing research and files."
_json = lambda p: read_json(p) if p.exists() else {}
_turn_root = lambda rr, pid, tid: rr / "sessions" / pid / "turns" / tid
LeafResult = make_dataclass("LeafResult", [
    ("profile_id", str), ("turn_id", str), ("status", Literal["ok", "policy_failure", "infra_failure"]),
    ("failure", str | None), ("resumed", bool), ("submission", list[dict]),
], namespace={"__module__": __name__})


def read_submission(round_root: Path, profile_id: str, turn_id: str) -> list[dict]:
    turn_root, commit = _turn_root(round_root, profile_id, turn_id), _json(round_root / "turns" / turn_id / "turn_committed.json")
    return [{"ordinal": i, "relative_path": a["relativePath"], "file": (round_root / a["snapshotPath"]).relative_to(turn_root).as_posix(),
             "size_bytes": a["sizeBytes"]} for i, a in enumerate(commit["submittedArtifacts"])]

def _response(turn_root: Path, event: dict, replayed: dict | None = None) -> tuple[bool, str]:
    if event.get("type") != "provider_exchange":
        return False, event.get("message", "")
    resp = event["response"]
    status, path = resp.get("status", 0), turn_root / resp["artifact"]
    if not path.exists():
        return False, "missing provider response"
    if replayed is not None:
        msg = replayed.get("message") or {}
        err = ("context_length_exceeded " if replayed.get("overflow") else "") + (msg.get("errorMessage") or "")
        return 200 <= status < 300 and msg.get("stopReason") in ("stop", "length", "toolUse"), err
    try:
        parsed = parse_response(path.read_bytes())
    except (ValueError, UnicodeDecodeError):
        return False, "invalid provider response"
    return 200 <= status < 300 and parsed["status"] not in ("failed",), json.dumps(parsed.get("error") or "")

def classify_leaf(round_root: Path, profile_id: str, turn_id: str, harness_error: str | None) -> LeafResult:
    turn_root = _turn_root(round_root, profile_id, turn_id)
    parent_ids = {e["id"] for e in read_jsonl(round_root / "fork-sources" / profile_id / "session.jsonl") if "id" in e}
    messages = [e["message"] for p in (round_root / "sessions" / profile_id / "pi-session").glob("*.jsonl")
                for e in read_jsonl(p) if e.get("type") == "message" and e.get("id") not in parent_ids]
    resumed = any((isinstance(c, str) and c.startswith(_RESUME_PREFIX)) or (isinstance(c, list) and any(
        p.get("type") == "text" and p.get("text", "").startswith(_RESUME_PREFIX) for p in c))
        for m in messages if m.get("role") == "user" for c in (m.get("content", ""),))
    out = lambda s, f=None, sub=(): LeafResult(profile_id, turn_id, s, f, resumed, list(sub))
    if _json(round_root / "turns" / turn_id / "turn_committed.json").get("submissionStatus") == "accepted":
        return out("ok", None, read_submission(round_root, profile_id, turn_id))
    if isinstance(tb := _json(turn_root / "tool_backend.json"), dict) and tb.get("synced") is False:
        return out("infra_failure", "env_error")
    events, run = read_jsonl(turn_root / "provider_index.jsonl"), _json(round_root.parents[2] / "run.json")
    replayed = normalize_responses([
        {"id": i, "api": run["api"], "model": run["model"], "context_window": run["context_window"], "status": r["status"],
         "content_type": (r.get("headers") or {}).get("content-type", "text/event-stream"), "response_path": str((turn_root / r["artifact"]).resolve())}
        for i, e in enumerate(events) if e.get("type") == "provider_exchange"
        for r in (e.get("response") or {},) if r.get("status") is not None and (turn_root / r.get("artifact", "")).is_file()
    ]) if run.get("api") in ("anthropic-messages", "google-generative-ai") else {}
    responses, last = [_response(turn_root, e, replayed.get(i)) for i, e in enumerate(events)], (events[-1] if events else {})
    last_st, last_err = last.get("response", {}).get("status", 0), responses[-1][1] if responses else ""
    assoc = harness_error if harness_error and any(re.search(rf"(?<![\w-]){re.escape(x)}(?![\w-])", harness_error) for x in (turn_id, profile_id)) else ""
    if (not any(ok for ok, _ in responses) or last.get("type") == "provider_transport_error" or last_st in (401, 403, 429)
            or last_st >= 500 or _PROVIDER_ERR.search(last_err) or _PROVIDER_ERR.search(assoc)):
        return out("infra_failure", "provider_error")
    rec = _json(turn_root / "history-recovery.json")
    if re.search(r"wall[- ]time limit reached", (rec.get("failure") or {}).get("message", ""), re.I):
        return out("policy_failure", "timeout")
    if _OVERFLOW_ERR.search(last_err):
        return out("policy_failure", "context_overflow")
    if (turn_root / "attempts").exists():
        return out("policy_failure", "rejected")
    submitted = any(p.get("type") == "toolCall" and p.get("name") == "submit_candidates" for m in messages if m.get("role") == "assistant" for p in m.get("content", []))
    return out("policy_failure", "no_submission") if rec.get("continuations", 0) >= 2 and not submitted else out("infra_failure", "unknown")

def render_leaf_message(first_message: str, *, role: str, current_instruction: str, parent_id: str, node_selection_rule: str,
                        history_from_seq: int, history_to_seq: int, new_observations: list[dict], requirements: list[str]) -> str:
    obs, reqs = "\n".join(json.dumps(x, ensure_ascii=False) for x in new_observations[-12:]), "\n".join(f"- {r}" for r in requirements)
    sep = "\n" if first_message.endswith("\n") else "\n\n"
    return (f"{first_message}{sep}## Research branch\n- Role: {role}. {current_instruction}\n- Parent node: {parent_id} (selected by {node_selection_rule}).\n"
            f"- Measurements added since your parent node ({history_from_seq}..{history_to_seq}):\n{obs}\n{reqs}\n")
