"""Run a batch of response recordings through the pinned Pi provider parsers."""
import atexit
import json
import subprocess
import threading
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[3] / "tools/pi_normalize/normalize.mjs"
_LOCK, _WORKER = threading.Lock(), None


def _close_worker() -> None:
    global _WORKER
    if _WORKER is None:
        return
    _, proc = _WORKER
    _WORKER = None
    try:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=2)
    except Exception:
        proc.kill()
        proc.wait()

atexit.register(_close_worker)

def _get_worker() -> subprocess.Popen:
    global _WORKER
    if _WORKER is not None and _WORKER[0] == _SCRIPT and _WORKER[1].poll() is None:
        return _WORKER[1]
    _close_worker()
    proc = subprocess.Popen(["node", str(_SCRIPT)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    _WORKER = (_SCRIPT, proc)
    return proc

def normalize_responses(items: list[dict]) -> dict:
    if not items:
        return {}
    payload = json.dumps(items) + "\n"
    with _LOCK:
        proc = _get_worker()
        try:
            assert proc.stdin and proc.stdout
            proc.stdin.write(payload)
            proc.stdin.flush()
            if not (line := proc.stdout.readline()):
                stderr, rc = proc.stderr.read() if proc.stderr else "", proc.wait()
                _close_worker()
                raise subprocess.CalledProcessError(rc or 1, ["node", str(_SCRIPT)], output="", stderr=stderr)
            rows = json.loads(line)
        except Exception:
            _close_worker()
            raise
    return {row["id"]: row for row in rows}

def classify_call(index_row, pi_message, overflow) -> str:
    if overflow:
        return "context_overflow"
    if index_row.get("outcome") == "throttled":
        return "throttled"
    if index_row.get("outcome") == "ok" and (stop := (pi_message or {}).get("stopReason")) in ("stop", "toolUse", "length"):
        return "truncated" if stop == "length" else "completed"
    return "provider_error"
