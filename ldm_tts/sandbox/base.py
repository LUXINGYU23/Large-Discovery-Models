"""Provider protocol, exceptions, and process-local sandbox cleanup."""

from __future__ import annotations

import atexit
import contextlib
import signal
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class SandboxSpec:
    image: str
    cpu: int
    memory: str
    gpu: int = 0
    gpu_mem: int | None = None
    gpu_type: str | None = None
    max_life_min: int = 60
    ready_timeout_sec: int = 600
    shared_workspace: bool = False
    key: str = ""


@dataclass
class ExecResult:
    exit_code: int | None
    stdout: bytes
    stderr: bytes
    timed_out: bool
    duration_sec: float


class SandboxError(Exception):
    pass


class SandboxCreateError(SandboxError):
    def __init__(self, message: str, retryable: bool = False) -> None:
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
    def exec(
        self,
        sandbox_id: str,
        command: str,
        *,
        timeout_sec: float,
        cancel: threading.Event | None = None,
    ) -> ExecResult: ...
    def write(self, sandbox_id: str, path: str, source: Path) -> None: ...
    def read(self, sandbox_id: str, path: str, target: Path) -> None: ...
    def upload(self, sandbox_id: str, source_dir: Path, target_dir: str) -> None: ...
    def pull(self, sandbox_id: str, source: str, target: Path) -> None: ...
    def expose(self, sandbox_id: str, port: int) -> str: ...
    def kill(self, sandbox_id: str) -> None: ...


_lock = threading.RLock()
_cond = threading.Condition(_lock)
_live: dict[tuple[int, str], tuple[SandboxProvider, str]] = {}
_installed = False
_previous: dict[int, Any] = {}
_shutting_down = False
_inflight_creates: dict[int, int] = {}


def is_shutting_down() -> bool:
    with _lock:
        return _shutting_down


def begin_create() -> bool:
    """Record an in-flight create; return False if process shutdown has begun."""
    tid = threading.get_ident()
    with _cond:
        if _shutting_down:
            return False
        _inflight_creates[tid] = _inflight_creates.get(tid, 0) + 1
        return True


def end_create() -> None:
    """Release an in-flight create slot and wake any waiting shutdown cleanup."""
    tid = threading.get_ident()
    with _cond:
        remaining = _inflight_creates.get(tid, 0) - 1
        if remaining > 0:
            _inflight_creates[tid] = remaining
        else:
            _inflight_creates.pop(tid, None)
        _cond.notify_all()


def register_if_active(provider: SandboxProvider, sid: str, *, install: bool = True) -> bool:
    """Register a newly created sandbox unless shutdown has already started."""
    with _cond:
        if _shutting_down:
            return False
        if install:
            install_cleanup()
        _live[(id(provider), sid)] = (provider, sid)
        return True


def _drain_live() -> None:
    with _lock:
        entries = list(_live.values())
    for provider, sid in entries:
        with contextlib.suppress(Exception):
            provider.kill(sid)
            unregister(provider, sid)


def cleanup(*, shutdown: bool = False, wait_timeout: float = 60.0) -> None:
    global _shutting_down
    if shutdown:
        with _cond:
            _shutting_down = True
    _drain_live()
    if shutdown:
        cur_tid = threading.get_ident()
        deadline = time.monotonic() + max(0.0, wait_timeout)
        with _cond:
            while any(tid != cur_tid for tid in _inflight_creates):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                _cond.wait(timeout=remaining)
        _drain_live()


def _atexit_cleanup() -> None:
    cleanup(shutdown=True)


def _signal_handler(signum: int, frame: Any) -> None:
    cleanup(shutdown=True)
    previous = _previous.get(signum)
    if callable(previous):
        previous(signum, frame)
    elif previous == signal.SIG_DFL:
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
                if signal.getsignal(sig) is not _signal_handler:
                    _previous[sig] = signal.getsignal(sig)
                    signal.signal(sig, _signal_handler)


def register(provider: SandboxProvider, sid: str) -> None:
    install_cleanup()
    with _lock:
        _live[(id(provider), sid)] = (provider, sid)


def unregister(provider: SandboxProvider, sid: str) -> None:
    with _lock:
        _live.pop((id(provider), sid), None)


def reset_cleanup() -> None:
    global _installed, _shutting_down
    with _cond:
        _live.clear()
        _shutting_down = False
        _inflight_creates.clear()
        if threading.current_thread() is threading.main_thread():
            for sig, handler in _previous.items():
                if signal.getsignal(sig) is _signal_handler:
                    signal.signal(sig, handler)
            _previous.clear()
        if _installed:
            atexit.unregister(_atexit_cleanup)
            _installed = False
        _cond.notify_all()


install_cleanup()

__all__ = [
    "ExecResult",
    "SandboxCreateError",
    "SandboxError",
    "SandboxGone",
    "SandboxProvider",
    "SandboxSpec",
    "SandboxTransferError",
    "SandboxUnknownState",
    "begin_create",
    "cleanup",
    "end_create",
    "install_cleanup",
    "is_shutting_down",
    "register",
    "register_if_active",
    "reset_cleanup",
    "unregister",
]
