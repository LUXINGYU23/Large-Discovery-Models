"""Classify an episode from Harbor and recording-proxy artifacts."""

import gzip
import json
from pathlib import Path

from ldm_rl._util import read_json, read_jsonl
from ldm_rl.normalize import classify_call, normalize_responses
from ldm_rl.tools.calls import successful_response


def _overflow(proxy, entry):
    try:
        raw = (proxy / f"{entry['seq']}.response.bin").read_bytes()
        return (json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw).get("error") or {}).get("code") == "context_length_exceeded"
    except (OSError, ValueError, UnicodeDecodeError):
        return False

def classify(episode_dir: Path, *, call_results: dict | None = None, wall_sec: float | None = None, throttle_ratio: float = 0.2, context_window: int = 0, expected_calls: int | None = None) -> tuple[str, str | None]:
    ep, sub_dir = Path(episode_dir), Path(episode_dir) / "raw/agent/submission"
    entries = sorted(read_jsonl((proxy := ep / "raw/proxy") / "index.jsonl"), key=lambda e: e["seq"])
    if call_results is None and any(e.get("api") for e in entries):
        replayed = normalize_responses([{"id": e["seq"], "api": e["api"], "model": e["model"], "context_window": context_window, "status": e["status"], "content_type": e.get("response_content_type"), "response_path": str((proxy / f"{e['seq']}.response.bin").resolve())}
                                        for e in entries if e.get("api") and e.get("status") is not None and (e.get("outcome") == "ok" or (proxy / f"{e['seq']}.response.bin").is_file())])
        call_results = {e["seq"]: classify_call(e, replayed.get(e["seq"], {}).get("message"), replayed.get(e["seq"], {}).get("overflow", False), replay_error=replayed.get(e["seq"], {}).get("replay_error")) for e in entries}
    outcomes = [call_results.get(e["seq"], "provider_error") if call_results is not None else ("context_overflow" if _overflow(proxy, e) else "throttled" if e.get("outcome") == "throttled" else "completed" if successful_response(e.get("status"), e.get("error"), proxy / f"{e['seq']}.response.bin") else "provider_error") for e in entries]
    if "replay_error" in outcomes or (call_results is not None and "replay_error" in call_results.values()):
        return "infra_failure", "normalize_error"
    if expected_calls is not None and len(entries) < expected_calls:
        return "infra_failure", "missing_capture"
    if (sub := sub_dir / "submission.json").is_file() and all((sub_dir / x["file"]).is_file() for x in read_json(sub)):
        if not entries:
            return "infra_failure", "missing_capture"
        return "ok", None
    if (exec_path := ep / "raw/exec.json").is_file():
        d = read_json(exec_path)
        exc_type, finished = d.get("exception_type") or "", bool(d.get("finished"))
    else:
        if len(results := list((ep / "harbor").glob("*/*/result.json"))) != 1:
            return "infra_failure", "env_error"
        res = read_json(results[0])
        exc_type, finished = (res.get("exception_info") or {}).get("exception_type") or "", bool((res.get("agent_execution") or {}).get("finished_at"))
    if exc_type and exc_type != "AgentTimeoutError" and not exc_type.startswith("Verifier"):
        return "infra_failure", "env_error"
    if outcomes and outcomes[0] == "context_overflow":
        return "infra_failure", "prompt_too_long"
    if outcomes and outcomes[-1] == "throttled":
        return "infra_failure", "throttled"
    if not any(v in ("completed", "truncated") for v in outcomes) or outcomes[-1] == "provider_error":
        return "infra_failure", "provider_error"
    if exc_type == "AgentTimeoutError":
        return ("infra_failure", "throttled") if wall_sec and sum(e.get("queue_wait_sec", 0) for e in entries) / wall_sec >= throttle_ratio else ("policy_failure", "timeout")
    if outcomes[-1] == "context_overflow":
        return "policy_failure", "context_overflow"
    return ("policy_failure", "rejected") if (att := sub_dir / "attempts").is_dir() and any(att.iterdir()) else (("policy_failure", "no_submission") if not exc_type and finished else ("infra_failure", "unknown"))
