"""Provider protocol and process-local sandbox cleanup."""

import atexit
import signal
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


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
    def exec(self, sandbox_id: str, command: str, *, timeout_sec: float,
             cancel: threading.Event | None = None) -> ExecResult: ...
    def write(self, sandbox_id: str, path: str, source: Path) -> None: ...
    def read(self, sandbox_id: str, path: str, target: Path) -> None: ...
    def upload(self, sandbox_id: str, source_dir: Path, target_dir: str) -> None: ...
    def pull(self, sandbox_id: str, source: str, target: Path) -> None: ...
    def expose(self, sandbox_id: str, port: int) -> str: ...
    def kill(self, sandbox_id: str) -> None: ...


_lock = threading.RLock()
_live: dict[tuple[int, str], tuple[SandboxProvider, str]] = {}
_installed = False
_previous = {}


def cleanup() -> None:
    with _lock:
        entries = list(_live.values())
    for provider, sid in entries:
        try:
            provider.kill(sid)
        except Exception:
            pass


def _signal_handler(signum, frame):
    cleanup()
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
            atexit.register(cleanup)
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
    global _installed
    with _lock:
        _live.clear()
        if threading.current_thread() is threading.main_thread():
            for sig, handler in _previous.items():
                if signal.getsignal(sig) is _signal_handler:
                    signal.signal(sig, handler)
            _previous.clear()
        if _installed:
            atexit.unregister(cleanup)
            _installed = False


install_cleanup()
