"""Run a batch of response recordings through the pinned Pi provider parsers."""
import atexit
import contextlib
import json
import os
import select
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[3] / "tools/pi_normalize/normalize.mjs"
_LOCK, _WORKER = threading.Lock(), None


def _close_pipes(proc: subprocess.Popen) -> None:
    for pipe in (proc.stdin, proc.stdout, proc.stderr):
        if pipe is not None:
            with contextlib.suppress(OSError):
                pipe.close()

def _reset_in_child() -> None:
    global _LOCK, _WORKER
    prev, _LOCK, _WORKER = _WORKER, threading.Lock(), None
    if prev is not None:
        _close_pipes(prev[1])

if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_in_child)

def _close_worker(*, force: bool = False) -> None:
    global _WORKER
    if _WORKER is None:
        return
    proc, _WORKER = _WORKER[1], None
    try:
        proc.kill() if force else (proc.stdin and proc.stdin.close())
        proc.wait(timeout=2)
    except Exception:
        with contextlib.suppress(Exception):
            proc.kill()
            proc.wait(timeout=2)
    finally:
        _close_pipes(proc)

atexit.register(_close_worker)

def _get_worker():
    global _WORKER
    if _WORKER is not None and _WORKER[0] == _SCRIPT and _WORKER[1].poll() is None:
        return _WORKER
    _close_worker()
    proc = subprocess.Popen(["node", str(_SCRIPT)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    os.set_blocking(proc.stdin.fileno(), False)
    _WORKER = (_SCRIPT, proc, bytearray(), deque(maxlen=32))
    return _WORKER

def _exchange(proc: subprocess.Popen, buf: bytearray, tail: deque, payload: bytes, timeout_sec: float) -> bytes:
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    in_fd, out_fd, err_fd = proc.stdin.fileno(), proc.stdout.fileno(), proc.stderr.fileno()
    deadline, offset, err_open = time.monotonic() + timeout_sec, 0, True
    while True:
        if offset == len(payload) and (nl := buf.find(b"\n")) >= 0:
            line = bytes(buf[:nl + 1])
            del buf[:nl + 1]
            return line
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"normalize worker timed out after {timeout_sec}s")
        ready, writable, _ = select.select([out_fd] + ([err_fd] if err_open else []), [in_fd] if offset < len(payload) else [], [], rem)
        if not ready and not writable:
            raise TimeoutError(f"normalize worker timed out after {timeout_sec}s")
        if in_fd in writable:
            try:
                offset += os.write(in_fd, payload[offset:offset + 65536])
            except BlockingIOError:
                pass
        if err_open and err_fd in ready:
            chunk = os.read(err_fd, 65536)
            if chunk:
                tail.extend(chunk.decode("utf-8", errors="replace").splitlines())
            else:
                err_open = False
        if out_fd in ready:
            chunk = os.read(out_fd, 65536)
            if not chunk:
                return b""
            buf.extend(chunk)


def normalize_responses(items: list[dict], *, timeout_sec: float = 300.0, chunk_size: int = 50) -> dict:
    if not items:
        return {}
    if chunk_size > 0 and len(items) > chunk_size:
        merged = {}
        for i in range(0, len(items), chunk_size):
            merged.update(normalize_responses(items[i:i + chunk_size], timeout_sec=timeout_sec, chunk_size=chunk_size))
        return merged
    payload = (json.dumps(items) + "\n").encode("utf-8")
    with _LOCK:
        for attempt in range(2):
            _, proc, buf, tail = _get_worker()
            try:
                if not (line := _exchange(proc, buf, tail, payload, timeout_sec)):
                    rc = proc.wait()
                    _close_worker(force=True)
                    if attempt == 0:
                        continue
                    raise subprocess.CalledProcessError(rc or 1, ["node", str(_SCRIPT)], output="", stderr="\n".join(tail))
                rows = json.loads(line.decode("utf-8"))
                if isinstance(rows, dict) and "error" in rows:
                    raise RuntimeError(f"normalize worker error: {rows['error']}")
                return {row["id"]: row for row in rows}
            except BrokenPipeError:
                _close_worker(force=True)
                if attempt == 1:
                    raise
            except Exception:
                _close_worker(force=True)
                raise
    return {}

def classify_call(index_row, pi_message, overflow, *, replay_error=None) -> str:
    if replay_error or (pi_message or {}).get("replay_error"):
        return "replay_error"
    if overflow:
        return "context_overflow"
    if index_row.get("outcome") == "throttled":
        return "throttled"
    if index_row.get("outcome") == "ok" and (stop := (pi_message or {}).get("stopReason")) in ("stop", "toolUse", "length"):
        return "truncated" if stop == "length" else "completed"
    return "provider_error"
