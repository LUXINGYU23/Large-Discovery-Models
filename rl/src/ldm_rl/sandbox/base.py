"""Provider protocol and process-local sandbox cleanup."""
import atexit
import math
import signal
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import make_dataclass
from pathlib import Path
from typing import Protocol


def _from_profile(cls, profile: dict, image: str, *, min_life_min: int = 0, shared_workspace: bool = False, key: str = ""):
    gm = profile.get("gpu_mem")
    return cls(image, int(profile.get("cpu", 4)), str(profile.get("memory", "8Gi")), int(profile.get("gpu", 0)),
               int(gm) if gm is not None else None, profile.get("gpu_type"),
               max(int(profile.get("max_life_min", 60)), math.ceil(min_life_min)),
               int(profile.get("ready_timeout_sec", 600)), shared_workspace, key)

SandboxSpec = make_dataclass("SandboxSpec", [
    ("image", str), ("cpu", int), ("memory", str), ("gpu", int, 0), ("gpu_mem", int | None, None),
    ("gpu_type", str | None, None), ("max_life_min", int, 60), ("ready_timeout_sec", int, 600),
    ("shared_workspace", bool, False), ("key", str, ""),
], frozen=True, namespace={"__module__": __name__, "from_profile": classmethod(_from_profile)})
ExecResult = make_dataclass("ExecResult", [
    ("exit_code", int | None), ("stdout", bytes), ("stderr", bytes), ("timed_out", bool), ("duration_sec", float),
], namespace={"__module__": __name__})

class SandboxError(Exception):
    pass

class SandboxCreateError(SandboxError):
    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable

class SandboxGone(SandboxError):
    pass

class SandboxUnknownState(SandboxError):
    pass

class SandboxTransferError(SandboxError):
    pass

class SandboxProvider(Protocol):
    def create(self, spec: SandboxSpec) -> str: ...
    def working_dir(self, sandbox_id: str) -> str: ...
    def exec(self, sandbox_id: str, command: str, *, timeout_sec: float, cancel: threading.Event | None = None) -> ExecResult: ...
    def write(self, sandbox_id: str, path: str, source: Path) -> None: ...
    def read(self, sandbox_id: str, path: str, target: Path) -> None: ...
    def upload(self, sandbox_id: str, source_dir: Path, target_dir: str) -> None: ...
    def pull(self, sandbox_id: str, source: str, target: Path) -> None: ...
    def expose(self, sandbox_id: str, port: int) -> str: ...
    def kill(self, sandbox_id: str) -> None: ...

_lock, _live, _installed, _previous, _in_signal = threading.RLock(), {}, False, {}, False

def _kill_one(provider: SandboxProvider, sid: str) -> bool:
    try:
        provider.kill(sid)
    except Exception:
        return False
    acquired = _lock.acquire(timeout=0.5)
    if acquired:
        try:
            _live.pop((id(provider), sid), None)
        finally:
            _lock.release()
    return True


def cleanup(*, parallel: bool = True) -> None:
    acquired = _lock.acquire(timeout=0.5)
    try:
        entries = list(_live.values())
    finally:
        if acquired:
            _lock.release()
    if not entries:
        return
    if not parallel or len(entries) <= 1 or sys.is_finalizing():
        for provider, sid in entries:
            _kill_one(provider, sid)
        return
    done: set[int] = set()
    try:
        with ThreadPoolExecutor(max_workers=min(8, len(entries))) as pool:
            futures = {pool.submit(_kill_one, provider, sid): idx for idx, (provider, sid) in enumerate(entries)}
            for fut, idx in futures.items():
                try:
                    fut.result()
                except Exception:
                    pass
                done.add(idx)
    except RuntimeError:
        for idx, (provider, sid) in enumerate(entries):
            if idx not in done:
                _kill_one(provider, sid)


def _atexit_cleanup() -> None:
    cleanup(parallel=False)


def _signal_handler(signum, frame):
    global _in_signal
    if _in_signal:
        signal.signal(signum, signal.SIG_DFL)
        signal.raise_signal(signum)
        return
    _in_signal = True
    try:
        cleanup(parallel=False)
    finally:
        _in_signal = False
    if callable(prev := _previous.get(signum)):
        prev(signum, frame)
    elif prev == signal.SIG_DFL:
        signal.signal(signum, signal.SIG_DFL)
        signal.raise_signal(signum)

def install_cleanup() -> None:
    global _installed
    with _lock:
        if not _installed:
            atexit.register(_atexit_cleanup)
            _installed = True
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                if (cur := signal.getsignal(sig)) is not _signal_handler:
                    _previous[sig] = cur
                    signal.signal(sig, _signal_handler)

def register(provider: SandboxProvider, sid: str) -> None:
    install_cleanup()
    with _lock:
        _live[(id(provider), sid)] = (provider, sid)

def unregister(provider: SandboxProvider, sid: str) -> None:
    with _lock:
        _live.pop((id(provider), sid), None)

def reset_cleanup() -> None:
    global _installed, _in_signal
    with _lock:
        _live.clear()
        _in_signal = False
        if threading.current_thread() is threading.main_thread():
            for sig, handler in _previous.items():
                if signal.getsignal(sig) is _signal_handler:
                    signal.signal(sig, handler)
            _previous.clear()
        if _installed:
            atexit.unregister(_atexit_cleanup)
            _installed = False

install_cleanup()
