"""Warm HTTP scorer sandbox pool and ScorerRunner implementation."""
from __future__ import annotations

import atexit
import base64
import http.client
import json
import logging
import math
import os
import random
import secrets
import select
import tempfile
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ldm_rl.cases.scorer import (
    Mount,
    SandboxScorerRunner,
    ScorerInfraError,
    _max_memory,
    notify_scorer_dispatch,
)
from ldm_rl.sandbox import scorer_daemon
from ldm_rl.sandbox.base import SandboxCreateError, SandboxProvider, SandboxSpec
from ldm_rl.sandbox.config import build_provider, load_scorer_pool_config, map_image
from ldm_rl.sandbox.docker import DockerSandbox

logger = logging.getLogger(__name__)

WorkerKey = tuple[str, int, str, int, int | None, str | None]
_DAEMON_SCRIPT_PATH = Path(scorer_daemon.__file__).resolve()
_DB36_GRADE_SCRIPT_PATH = Path(__file__).resolve().parents[3] / "docker" / "db36" / "ldm_grade.py"


def _bootstrap_retry_delay(attempt: int) -> float:
    return min(30.0, 5.0 * (2 ** attempt))


class _PreSendError(OSError):
    """Transport failure confirmed before any request bytes were sent."""


class _PostSendError(OSError):
    """Transport failure after connecting/sending where server receipt is unknown."""


class _WarmBootstrapError(RuntimeError):
    """Warm sandbox bootstrap/expose/health failure before any job dispatch."""

    def __init__(self, message: str, *, fallback_ephemeral: bool = True, immediate_fallback: bool = False) -> None:
        super().__init__(message)
        self.fallback_ephemeral = bool(fallback_ephemeral)
        self.immediate_fallback = bool(immediate_fallback)


class _NotReceivedRetryError(RuntimeError):
    """Same live daemon process (matching boot_id) proved the job was never received."""


class _DaemonHttpClient:
    """Direct no-proxy HTTP/1.1 Keep-Alive client with HMAC-SHA256 request signing."""

    def __init__(self, base_url: str, secret: str, *, idle_keepalive_sec: float = 25.0) -> None:
        parts = urlsplit(base_url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"invalid warm scorer URL: {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self.scheme = parts.scheme
        self.host = parts.hostname
        self.port = parts.port or (443 if parts.scheme == "https" else 80)
        self.base_path = parts.path.rstrip("/")
        self.secret = secret
        self.idle_keepalive_sec = max(0.0, float(idle_keepalive_sec))
        self._conn: http.client.HTTPConnection | None = None
        self._last_activity_at: float = 0.0

    def close(self) -> None:
        conn = self._conn
        self._conn = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _new_connection(self, timeout: float) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=timeout)
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def _is_idle_socket_stale(self, conn: http.client.HTTPConnection) -> bool:
        sock = getattr(conn, "sock", None)
        if sock is None:
            return True
        try:
            rlist, _, _ = select.select([sock], [], [], 0.0)
            return bool(rlist)
        except (OSError, ValueError):
            return True

    def _ensure_connected(self, timeout: float) -> http.client.HTTPConnection:
        if self._conn is not None and (
            (self.idle_keepalive_sec > 0.0 and time.monotonic() - self._last_activity_at > self.idle_keepalive_sec)
            or self._is_idle_socket_stale(self._conn)
        ):
            self.close()
        if self._conn is None:
            conn = self._new_connection(timeout)
            try:
                conn.connect()
            except (OSError, http.client.HTTPException) as exc:
                try:
                    conn.close()
                except Exception:
                    pass
                raise _PreSendError(f"connect to {self.host}:{self.port} failed: {exc}") from exc
            self._conn = conn
        else:
            self._conn.timeout = timeout
            if self._conn.sock is not None:
                try:
                    self._conn.sock.settimeout(timeout)
                except OSError as exc:
                    self.close()
                    raise _PreSendError(f"stale socket reset failed: {exc}") from exc
        return self._conn

    def request(
        self,
        method: str,
        path: str,
        payload: Any = None,
        *,
        raw_body: bytes | None = None,
        timeout: float = 30.0,
    ) -> tuple[int, dict[str, Any]]:
        if raw_body is not None:
            body_bytes = raw_body
        elif payload is not None:
            body_bytes = json.dumps(payload).encode("utf-8")
        else:
            body_bytes = b""

        req_path = f"{self.base_path}{path}" if self.base_path else path
        headers: dict[str, str] = {"Connection": "keep-alive"}
        if payload is not None or raw_body is not None:
            headers["Content-Type"] = "application/json"
        headers.update(scorer_daemon.sign_request(self.secret, method, req_path, body_bytes))

        conn = self._ensure_connected(timeout)
        try:
            conn.request(
                method,
                req_path,
                body=body_bytes if body_bytes else None,
                headers=headers,
            )
            resp = conn.getresponse()
            raw = resp.read()
            status = int(resp.status)
            should_close = (resp.getheader("Connection") or "").lower() == "close"
        except (OSError, http.client.HTTPException) as exc:
            self.close()
            raise _PostSendError(f"{method} {req_path} transport error: {exc}") from exc

        if should_close:
            self.close()
        else:
            self._last_activity_at = time.monotonic()

        if not raw:
            return status, {}
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            self.close()
            raise _PostSendError(f"{method} {req_path} returned invalid JSON (HTTP {status})") from exc
        if not isinstance(data, dict):
            return status, {"data": data}
        return status, data


@dataclass(eq=False)
class _WarmWorker:
    provider_name: str
    key: WorkerKey
    sid: str
    provider: SandboxProvider
    base_url: str
    secret: str
    client: Any
    born_at: float
    last_used_at: float
    max_life_min: int
    capabilities: dict[str, Any] = field(default_factory=dict)
    boot_id: str | None = None
    jobs_done: int = 0
    dirty: bool = False

    def remaining_life(self, now: float) -> float:
        return (self.born_at + float(self.max_life_min) * 60.0) - now


def _encode_mounts(mounts: list[Mount]) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    for local_path, remote_path, readonly in mounts:
        lp = Path(local_path)
        is_dir = lp.is_dir()
        files: dict[str, str] = {}
        if is_dir:
            for item in sorted(lp.rglob("*")):
                if item.is_file() and not item.is_symlink():
                    rel = item.relative_to(lp).as_posix()
                    files[rel] = base64.b64encode(item.read_bytes()).decode("ascii")
        elif lp.is_file():
            files[""] = base64.b64encode(lp.read_bytes()).decode("ascii")
        encoded.append({
            "target": remote_path,
            "readonly": bool(readonly),
            "is_dir": is_dir,
            "files": files,
        })
    return encoded


def _restore_outputs(mounts: list[Mount], output_files: dict[str, Any]) -> None:
    if not isinstance(output_files, dict):
        return
    for local_path, remote_path, readonly in mounts:
        if readonly:
            continue
        collected = output_files.get(remote_path)
        if not isinstance(collected, dict):
            continue
        lp = Path(local_path)
        if lp.is_dir():
            for rel, b64_data in collected.items():
                if not isinstance(rel, str) or not isinstance(b64_data, str):
                    continue
                safe_rel = scorer_daemon._safe_relpath(rel)
                dest = lp / safe_rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(base64.b64decode(b64_data.encode("ascii")))
        elif "" in collected and isinstance(collected[""], str):
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_bytes(base64.b64decode(collected[""].encode("ascii")))


class WarmScorerPool:
    """Process-level pool of exclusive single-job warm HTTP scorer sandboxes.

    Tracks all physical scorer sandboxes (busy warm, idle warm, bootstrapping,
    and active ephemeral fallbacks) under one global ``max_total_sandboxes`` cap,
    reaps idle sandboxes after ``idle_ttl_sec``, and destroys every sandbox via
    the exact creating ``SandboxProvider`` / ``LedgerProvider`` wrapper.
    """

    def __init__(
        self,
        deploy: dict[str, Any] | None = None,
        *,
        max_total_sandboxes: int | None = None,
        idle_ttl_sec: float | None = None,
        max_jobs_per_sandbox: int | None = None,
        life_margin_sec: float | None = None,
        ephemeral_memory_threshold_gb: float | None = None,
        daemon_port: int | None = None,
        max_body_bytes: int | None = None,
        bootstrap_timeout_sec: float | None = None,
        fallback_ephemeral_max_timeout_sec: float | None = None,
        poll_wait_sec: float | None = None,
        reaper_interval_sec: float | None = None,
        provider_factory: Callable[[str, dict[str, Any]], SandboxProvider] | None = None,
        client_factory: Callable[[str, str], Any] = _DaemonHttpClient,
        clock: Callable[[], float] = time.monotonic,
        register_atexit: bool = True,
    ) -> None:
        self.deploy = deploy or {}
        cfg = load_scorer_pool_config(self.deploy)
        self.max_total_sandboxes = max(
            1, int(cfg["max_total_sandboxes"] if max_total_sandboxes is None else max_total_sandboxes)
        )
        self.idle_ttl_sec = max(
            0.05, float(cfg["idle_ttl_sec"] if idle_ttl_sec is None else idle_ttl_sec)
        )
        self.max_jobs_per_sandbox = max(
            1, int(cfg["max_jobs_per_sandbox"] if max_jobs_per_sandbox is None else max_jobs_per_sandbox)
        )
        self.life_margin_sec = max(
            0.0, float(cfg["life_margin_sec"] if life_margin_sec is None else life_margin_sec)
        )
        self.ephemeral_memory_threshold_gb = max(
            1.0,
            float(
                cfg["ephemeral_memory_threshold_gb"]
                if ephemeral_memory_threshold_gb is None
                else ephemeral_memory_threshold_gb
            ),
        )
        self.daemon_port = int(cfg["daemon_port"] if daemon_port is None else daemon_port)
        self.max_body_bytes = max(
            1024, int(cfg["max_body_bytes"] if max_body_bytes is None else max_body_bytes)
        )
        self.bootstrap_timeout_sec = max(
            0.5,
            float(cfg["bootstrap_timeout_sec"] if bootstrap_timeout_sec is None else bootstrap_timeout_sec),
        )
        self.fallback_ephemeral_max_timeout_sec = max(
            0.0,
            float(
                cfg["fallback_ephemeral_max_timeout_sec"]
                if fallback_ephemeral_max_timeout_sec is None
                else fallback_ephemeral_max_timeout_sec
            ),
        )
        self.poll_wait_sec = max(
            0.05, min(15.0, float(cfg["poll_wait_sec"] if poll_wait_sec is None else poll_wait_sec))
        )
        self.reaper_interval_sec = max(
            0.02, float(cfg["reaper_interval_sec"] if reaper_interval_sec is None else reaper_interval_sec)
        )
        self._provider_factory = provider_factory or (lambda name, cfg: build_provider(name, cfg, load_env=False))
        self._client_factory = client_factory
        self._clock = clock

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._close_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._closed = False

        self._idle: dict[tuple[str, WorkerKey], deque[_WarmWorker]] = {}
        self._busy: set[_WarmWorker] = set()
        self._creating = 0
        self._ephemeral_active = 0
        self._destroying: set[_WarmWorker] = set()
        self._reaper_thread: threading.Thread | None = None

        self._stats: dict[str, int] = {
            "warm_hits": 0,
            "warm_misses": 0,
            "bootstrapped": 0,
            "ephemeral_fallbacks": 0,
            "evicted_idle": 0,
            "evicted_dirty": 0,
            "evicted_max_jobs": 0,
            "evicted_life": 0,
            "killed": 0,
        }

        self._atexit_registered = False
        if register_atexit:
            atexit.register(self.close)
            self._atexit_registered = True

    def __enter__(self) -> WarmScorerPool:
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.close()
        return False

    def make_provider(self, provider_name: str) -> SandboxProvider:
        return self._provider_factory(provider_name, self.deploy)

    def record_ephemeral_fallback(self) -> None:
        with self._lock:
            self._stats["ephemeral_fallbacks"] += 1

    def _live_count_locked(self) -> int:
        return (
            sum(len(q) for q in self._idle.values())
            + len(self._busy)
            + self._creating
            + self._ephemeral_active
            + len(self._destroying)
        )

    def _pop_lru_idle_locked(self) -> _WarmWorker | None:
        oldest_key = None
        oldest_worker: _WarmWorker | None = None
        for full_key, q in self._idle.items():
            if not q:
                continue
            cand = q[0]
            if oldest_worker is None or cand.last_used_at < oldest_worker.last_used_at:
                oldest_worker = cand
                oldest_key = full_key
        if oldest_key is None or oldest_worker is None:
            return None
        q = self._idle[oldest_key]
        worker = q.popleft()
        if not q:
            self._idle.pop(oldest_key, None)
        return worker

    @contextmanager
    def ephemeral_slot(self):
        """Acquire a physical sandbox slot for an ephemeral fallback run."""
        victim: _WarmWorker | None = None
        with self._lock:
            while not self._closed:
                if self._live_count_locked() < self.max_total_sandboxes:
                    self._ephemeral_active += 1
                    break
                victim = self._pop_lru_idle_locked()
                if victim is not None:
                    self._ephemeral_active += 1
                    break
                self._cond.wait()
            else:
                raise ScorerInfraError("warm scorer pool is closed", ambiguous=False)
        if victim is not None:
            self._kill_worker(victim, reason="evicted_idle")
        try:
            yield
        finally:
            with self._lock:
                self._ephemeral_active -= 1
                self._cond.notify_all()

    def _worker_usable(self, worker: _WarmWorker, now: float, min_remaining_sec: float) -> str | None:
        if worker.dirty:
            return "evicted_dirty"
        if worker.jobs_done >= self.max_jobs_per_sandbox:
            return "evicted_max_jobs"
        if now - worker.last_used_at >= self.idle_ttl_sec:
            return "evicted_idle"
        if worker.remaining_life(now) < min_remaining_sec:
            return "evicted_life"
        return None

    def acquire_worker(
        self,
        provider_name: str,
        key: WorkerKey,
        spec: SandboxSpec,
        *,
        min_remaining_sec: float,
    ) -> _WarmWorker:
        """Lease an exclusive warm worker for ``key`` or bootstrap a new one."""
        full_key = (provider_name, key)
        while True:
            to_kill: list[tuple[_WarmWorker, str]] = []
            leased: _WarmWorker | None = None
            reserved = False

            with self._lock:
                if self._closed:
                    raise ScorerInfraError("warm scorer pool is closed", ambiguous=False)
                now = self._clock()
                q = self._idle.get(full_key)
                if q:
                    while q:
                        cand = q.pop()
                        reason = self._worker_usable(cand, now, min_remaining_sec)
                        if reason is not None:
                            to_kill.append((cand, reason))
                            continue
                        leased = cand
                        self._busy.add(leased)
                        self._stats["warm_hits"] += 1
                        break
                    if not q:
                        self._idle.pop(full_key, None)

                if leased is None:
                    if self._live_count_locked() < self.max_total_sandboxes:
                        self._creating += 1
                        self._stats["warm_misses"] += 1
                        self._ensure_reaper_locked()
                        reserved = True
                    else:
                        victim = self._pop_lru_idle_locked()
                        if victim is not None:
                            to_kill.append((victim, "evicted_idle"))
                            self._creating += 1
                            self._stats["warm_misses"] += 1
                            self._ensure_reaper_locked()
                            reserved = True
                        elif not to_kill:
                            self._cond.wait()

                if to_kill:
                    for dead_worker, _ in to_kill:
                        self._destroying.add(dead_worker)

            for dead_worker, reason in to_kill:
                try:
                    self._kill_worker(dead_worker, reason=reason)
                finally:
                    with self._lock:
                        self._destroying.discard(dead_worker)
                        self._cond.notify_all()

            if leased is not None:
                return leased
            if not reserved:
                continue

            try:
                worker = self._bootstrap_worker(provider_name, key, spec)
            except BaseException:
                with self._lock:
                    self._creating -= 1
                    self._cond.notify_all()
                raise

            kill_now = False
            with self._lock:
                self._creating -= 1
                if self._closed:
                    kill_now = True
                else:
                    self._busy.add(worker)
                    self._stats["bootstrapped"] += 1
                self._cond.notify_all()

            if kill_now:
                self._kill_worker(worker, reason="closed")
                raise ScorerInfraError("warm scorer pool is closed", ambiguous=False)
            return worker

    def release_worker(
        self,
        worker: _WarmWorker,
        *,
        destroy: bool = False,
        reason: str = "",
    ) -> None:
        """Return an exclusively leased worker to the idle pool or destroy it."""
        do_kill = False
        with self._lock:
            self._busy.discard(worker)
            if destroy or self._closed or worker.dirty:
                do_kill = True
                self._destroying.add(worker)
            else:
                worker.last_used_at = self._clock()
                self._idle.setdefault((worker.provider_name, worker.key), deque()).append(worker)
                self._cond.notify_all()
        if do_kill:
            try:
                self._kill_worker(worker, reason=reason or ("evicted_dirty" if worker.dirty else "destroyed"))
            finally:
                with self._lock:
                    self._destroying.discard(worker)
                    self._cond.notify_all()

    def _bootstrap_worker(
        self,
        provider_name: str,
        key: WorkerKey,
        spec: SandboxSpec,
    ) -> _WarmWorker:
        provider = self.make_provider(provider_name)
        inner = getattr(provider, "provider", provider)
        if isinstance(inner, DockerSandbox) and inner.network == "none":
            raise _WarmBootstrapError(
                "DockerSandbox network='none' cannot expose warm_http scorer daemon; falling back to ephemeral",
                fallback_ephemeral=True,
                immediate_fallback=True,
            )
        born_at = self._clock()
        try:
            sid = provider.create(spec)
        except SandboxCreateError as exc:
            raise _WarmBootstrapError(
                f"warm scorer create failed: {exc}",
                fallback_ephemeral=bool(exc.retryable),
            ) from exc
        except Exception as exc:
            raise _WarmBootstrapError(f"warm scorer create failed: {exc}", fallback_ephemeral=True) from exc

        client: Any = None
        try:
            secret = secrets.token_hex(32)
            provider.write(sid, "/ldm/scorer_daemon.py", _DAEMON_SCRIPT_PATH)
            sync_grade = ""
            if _DB36_GRADE_SCRIPT_PATH.is_file():
                provider.write(sid, "/ldm/ldm_grade.py", _DB36_GRADE_SCRIPT_PATH)
                sync_grade = (
                    "if [ -f /opt/bench/scorer_manifest.json ] && [ -f /ldm/ldm_grade.py ]; then "
                    "cp /ldm/ldm_grade.py /opt/bench/ldm_grade.py && chmod 0755 /opt/bench/ldm_grade.py; fi && "
                )
            with tempfile.TemporaryDirectory() as tmpdir:
                secret_file = Path(tmpdir) / "daemon.secret"
                fd = os.open(secret_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                try:
                    os.write(fd, (secret + "\n").encode("utf-8"))
                finally:
                    os.close(fd)
                provider.write(sid, "/ldm/daemon.secret", secret_file)

            launch_cmd = (
                f"{sync_grade}"
                'if [ "$(id -u)" = 0 ]; then chown 0:0 /ldm/daemon.secret; fi && '
                "chmod 0600 /ldm/daemon.secret && chmod 0755 /ldm/scorer_daemon.py && "
                "PY=$(command -v python3 || command -v /opt/mm/bin/python3 || echo python3) && "
                f'nohup "$PY" /ldm/scorer_daemon.py --host 0.0.0.0 --port {int(self.daemon_port)} '
                f"--secret-file /ldm/daemon.secret --max-body-bytes {int(self.max_body_bytes)} "
                "</dev/null >/tmp/ldm-scorer-daemon.log 2>&1 &"
            )
            setup = provider.exec(sid, launch_cmd, timeout_sec=30)
            if setup.timed_out or setup.exit_code != 0:
                detail = setup.stderr.decode(errors="replace").strip() or f"exit={setup.exit_code}"
                raise _WarmBootstrapError(f"failed to start scorer daemon in {sid}: {detail}")

            base_url = provider.expose(sid, self.daemon_port)
            client = self._client_factory(base_url, secret)

            health = self._wait_for_health(client, sid)
            capabilities = dict(health.get("capabilities") or {})
            raw_boot_id = health.get("boot_id")
            boot_id = str(raw_boot_id) if isinstance(raw_boot_id, str) and raw_boot_id else None
            now = self._clock()
            return _WarmWorker(
                provider_name=provider_name,
                key=key,
                sid=sid,
                provider=provider,
                base_url=base_url,
                secret=secret,
                client=client,
                born_at=born_at,
                last_used_at=now,
                max_life_min=spec.max_life_min,
                capabilities=capabilities,
                boot_id=boot_id,
            )
        except BaseException as exc:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
            try:
                provider.kill(sid)
            except Exception as kill_exc:
                logger.warning("failed to kill partially bootstrapped warm scorer %s: %s", sid, kill_exc)
            with self._lock:
                self._stats["killed"] += 1
            if isinstance(exc, _WarmBootstrapError):
                raise
            raise _WarmBootstrapError(f"warm scorer bootstrap failed for {sid}: {exc}") from exc

    def _wait_for_health(self, client: Any, sid: str) -> dict[str, Any]:
        deadline = time.monotonic() + self.bootstrap_timeout_sec
        delay = 0.05
        last_err = "health check timed out"
        while True:
            try:
                status, data = client.request("GET", "/v1/health", timeout=min(5.0, self.bootstrap_timeout_sec))
                if status == 200 and data.get("ok") is True:
                    return data
                if status == 401:
                    raise _WarmBootstrapError(f"warm scorer {sid} rejected authenticated /v1/health (401)")
                last_err = f"HTTP {status}: {data}"
            except _WarmBootstrapError:
                raise
            except Exception as exc:
                last_err = str(exc)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _WarmBootstrapError(f"warm scorer {sid} failed to become healthy: {last_err}")
            time.sleep(min(delay, remaining))
            delay = min(0.5, delay * 1.5)

    def _ensure_reaper_locked(self) -> None:
        if self._reaper_thread is not None or self._closed:
            return
        t = threading.Thread(target=self._reaper_loop, name="warm-scorer-reaper", daemon=True)
        self._reaper_thread = t
        t.start()

    def _reaper_loop(self) -> None:
        while not self._stop_event.wait(self.reaper_interval_sec):
            try:
                self.reap_idle()
            except Exception as exc:
                logger.warning("warm scorer reaper iteration failed: %s", exc)

    def reap_idle(self) -> int:
        """Kill all idle warm sandboxes past idle_ttl_sec or remaining life margin."""
        now = self._clock()
        expired: list[tuple[_WarmWorker, str]] = []
        with self._lock:
            for full_key in list(self._idle):
                q = self._idle[full_key]
                kept: deque[_WarmWorker] = deque()
                while q:
                    w = q.popleft()
                    reason = self._worker_usable(w, now, self.life_margin_sec)
                    if reason is not None:
                        expired.append((w, reason))
                    else:
                        kept.append(w)
                if kept:
                    self._idle[full_key] = kept
                else:
                    self._idle.pop(full_key, None)
            if expired:
                for w, _ in expired:
                    self._destroying.add(w)
        for w, reason in expired:
            try:
                self._kill_worker(w, reason=reason)
            finally:
                with self._lock:
                    self._destroying.discard(w)
                    self._cond.notify_all()
        return len(expired)

    def _kill_worker(self, worker: _WarmWorker, *, reason: str = "") -> None:
        try:
            worker.client.close()
        except Exception:
            pass
        try:
            worker.provider.kill(worker.sid)
        except Exception as exc:
            logger.warning("failed to kill warm scorer sandbox %s: %s", worker.sid, exc)
        with self._lock:
            self._stats["killed"] += 1
            if reason in self._stats:
                self._stats[reason] += 1

    def stats(self) -> dict[str, int | bool]:
        """Return a thread-safe snapshot of pool counters and live state."""
        with self._lock:
            return {
                **self._stats,
                "idle": sum(len(q) for q in self._idle.values()),
                "busy": len(self._busy),
                "creating": self._creating,
                "ephemeral_active": self._ephemeral_active,
                "live_total": self._live_count_locked(),
                "closed": self._closed,
            }

    def close(self) -> None:
        """Stop the reaper and kill all warm scorer sandboxes via their creating providers."""
        with self._lock:
            self._closed = True
            self._stop_event.set()
            self._cond.notify_all()

        with self._close_lock:
            with self._lock:
                cur = threading.current_thread()
                reaper = self._reaper_thread if self._reaper_thread is not cur else None
                if reaper is not None:
                    self._reaper_thread = None
            if reaper is not None:
                reaper.join(timeout=5.0)

            with self._lock:
                leftovers = [w for q in self._idle.values() for w in q]
                leftovers.extend(self._busy)
                self._idle.clear()
                self._busy.clear()
                self._cond.notify_all()

            for w in leftovers:
                self._kill_worker(w, reason="closed")

            if self._atexit_registered:
                try:
                    atexit.unregister(self.close)
                except Exception:
                    pass
                self._atexit_registered = False


def _inspect_ro_mounts_size(mounts: list[Mount], max_bytes: int) -> tuple[bool, str | None]:
    """Walk read-only mounts with stat() only before reading any file content.

    Checks every read-only directory mount completely before checking the aggregate
    limit across all mounts, so an earlier oversized file cannot mask an oversized
    directory and route it to ephemeral transfer.
    """
    # Base64 inflates payloads by ~4/3; checking raw bytes fails fast on multi-GB mounts.
    total = 0
    file_paths: list[Path] = []
    for src, target, readonly in mounts:
        if not readonly:
            continue
        path = Path(src)
        try:
            if path.is_dir():
                dir_total = 0
                for root, _dirs, files in os.walk(path):
                    for name in files:
                        fp = Path(root) / name
                        try:
                            dir_total += fp.stat().st_size
                        except OSError:
                            continue
                        if dir_total > max_bytes:
                            return True, target
                total += dir_total
            elif path.is_file():
                file_paths.append(path)
        except OSError:
            continue
    if total > max_bytes:
        return True, None
    for path in file_paths:
        try:
            total += path.stat().st_size
            if total > max_bytes:
                return True, None
        except OSError:
            continue
    return False, None


class WarmServiceScorerRunner:
    """ScorerRunner dispatching jobs to WarmScorerPool with safe ephemeral fallback."""

    name = "warm_http"
    supports_resources = True

    def __init__(
        self,
        pool: WarmScorerPool,
        profile: dict[str, Any],
        provider_name: str,
        deploy: dict[str, Any],
        *,
        max_retries: int = 2,
    ) -> None:
        self.pool = pool
        self.profile = dict(profile)
        self.provider_name = provider_name
        self.deploy = deploy
        self.max_retries = max(0, int(max_retries))

    def descriptor(self, image: str) -> dict[str, str]:
        return {
            "runner": self.name,
            "image": map_image(image, self.provider_name, self.deploy),
        }

    def _run_ephemeral(
        self,
        image: str,
        mounts: list[Mount],
        command: list[str],
        seconds: float,
        env: dict[str, str],
        *,
        resources: dict[str, Any] | None = None,
    ) -> int:
        with self.pool.ephemeral_slot():
            self.pool.record_ephemeral_fallback()
            provider = self.pool.make_provider(self.provider_name)
            runner = SandboxScorerRunner(
                provider,
                self.profile,
                self.provider_name,
                self.deploy,
                max_retries=self.max_retries,
            )
            return runner.run(image, mounts, command, seconds, env, resources=resources)

    def _check_worker_capabilities(
        self,
        worker: _WarmWorker,
        resources: dict[str, Any] | None,
    ) -> None:
        if not resources:
            return
        req_shm = int(resources.get("shm_mb") or 0)
        req_tmp_exec = bool(resources.get("tmpfs_exec", False))
        if req_shm <= 0 and not req_tmp_exec:
            return
        caps = worker.capabilities or {}
        if req_shm > 0:
            avail_shm = int(caps.get("shm_mb") or 0)
            if avail_shm < req_shm:
                raise ScorerInfraError(
                    f"warm sandbox {worker.sid} /dev/shm {avail_shm} MiB < required {req_shm} MiB",
                    ambiguous=False,
                    sandbox_id=worker.sid,
                )
        if req_tmp_exec and not bool(caps.get("tmp_exec", False)):
            raise ScorerInfraError(
                f"warm sandbox {worker.sid} /tmp is not executable",
                ambiguous=False,
                sandbox_id=worker.sid,
            )

    def _poll_until_terminal(
        self,
        worker: _WarmWorker,
        job_id: str,
        *,
        timeout_sec: float,
        initial_transport_fail: bool = False,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + float(timeout_sec) + 60.0
        consecutive_errors = 0
        max_transport_retries = 6
        first_try = True
        last_transport_error: str | None = None

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                cancel_status = 0
                cancel_data: dict[str, Any] = {}
                cancel_exc: Exception | None = None
                try:
                    cancel_status, cancel_data = worker.client.request(
                        "POST",
                        f"/v1/jobs/{job_id}/cancel",
                        timeout=10.0,
                    )
                except Exception as exc:
                    cancel_exc = exc

                # If the job had already finished before cancel, try one immediate poll to recover it.
                if cancel_exc is None and cancel_status == 200 and cancel_data.get("state") in ("done", "error"):
                    try:
                        p_st, p_data = worker.client.request(
                            "POST",
                            "/v1/jobs/poll",
                            payload={"job_ids": [job_id], "wait_sec": 0.0},
                            timeout=10.0,
                        )
                        if p_st == 200:
                            recovered = (p_data.get("jobs") or {}).get(job_id)
                            if isinstance(recovered, dict) and recovered.get("state") in ("done", "timeout", "error"):
                                return recovered
                    except Exception:
                        pass

                worker.dirty = True
                # Only report grader TimeoutError when transport was healthy and daemon confirmed running/timed_out.
                confirmed_timeout = (
                    cancel_exc is None
                    and cancel_status == 200
                    and last_transport_error is None
                    and (bool(cancel_data.get("cancelled")) or cancel_data.get("state") == "timeout")
                )
                if confirmed_timeout:
                    raise TimeoutError("scorer timed out")
                detail = str(cancel_exc) if cancel_exc is not None else (
                    last_transport_error or f"cancel status={cancel_status} data={cancel_data}"
                )
                raise ScorerInfraError(
                    f"warm scorer {worker.sid} stalled across deadline for job {job_id}: {detail}",
                    ambiguous=True,
                    sandbox_id=worker.sid,
                    job_id=job_id,
                )

            wait_sec = 0.0 if (initial_transport_fail and first_try) else min(self.pool.poll_wait_sec, remaining)
            first_try = False
            http_timeout = max(5.0, wait_sec + 15.0)
            try:
                status, data = worker.client.request(
                    "POST",
                    "/v1/jobs/poll",
                    payload={"job_ids": [job_id], "wait_sec": wait_sec},
                    timeout=http_timeout,
                )
            except (_PreSendError, _PostSendError) as exc:
                last_transport_error = str(exc)
                consecutive_errors += 1
                if consecutive_errors >= max_transport_retries:
                    worker.dirty = True
                    raise ScorerInfraError(
                        f"lost contact with warm scorer {worker.sid} while polling job {job_id}: {exc}",
                        ambiguous=True,
                        sandbox_id=worker.sid,
                        job_id=job_id,
                    ) from exc
                backoff = min(5.0, 0.5 * (2 ** (consecutive_errors - 1))) * random.uniform(0.8, 1.2)
                time.sleep(min(backoff, max(0.0, deadline - time.monotonic())))
                continue

            if status in (502, 503, 504):
                last_transport_error = f"HTTP {status}"
                consecutive_errors += 1
                if consecutive_errors >= max_transport_retries:
                    worker.dirty = True
                    raise ScorerInfraError(
                        f"warm scorer {worker.sid} returned HTTP {status} polling job {job_id}",
                        ambiguous=True,
                        sandbox_id=worker.sid,
                        job_id=job_id,
                    )
                backoff = min(5.0, 0.5 * (2 ** (consecutive_errors - 1))) * random.uniform(0.8, 1.2)
                time.sleep(min(backoff, max(0.0, deadline - time.monotonic())))
                continue

            if status != 200:
                worker.dirty = True
                raise ScorerInfraError(
                    f"warm scorer {worker.sid} poll failed with HTTP {status}: {data}",
                    ambiguous=True,
                    sandbox_id=worker.sid,
                    job_id=job_id,
                )

            last_transport_error = None
            consecutive_errors = 0
            jobs_map = data.get("jobs") or {}
            job = jobs_map.get(job_id)
            if not isinstance(job, dict):
                worker.dirty = True
                raise ScorerInfraError(
                    f"warm scorer {worker.sid} poll omitted job {job_id}",
                    ambiguous=True,
                    sandbox_id=worker.sid,
                    job_id=job_id,
                )
            state = job.get("state")
            if state == "running":
                continue
            if state in scorer_daemon.TERMINAL_STATES:
                return job
            # If POST reply was lost, but the EXACT SAME live daemon process (matching boot_id)
            # confirms job_id is not_found, it mathematically never entered submit() -> safe to retry!
            if (
                initial_transport_fail
                and state == "not_found"
                and worker.boot_id
                and data.get("boot_id") == worker.boot_id
            ):
                raise _NotReceivedRetryError(
                    f"warm scorer {worker.sid} (boot_id={worker.boot_id}) confirmed job {job_id} was never received"
                )
            # Otherwise (daemon restarted or missing boot_id) -> never replay!
            worker.dirty = True
            raise ScorerInfraError(
                f"warm scorer {worker.sid} could not recover job {job_id} (state={state!r})",
                ambiguous=True,
                sandbox_id=worker.sid,
                job_id=job_id,
            )

    def run(
        self,
        image: str,
        mounts: list[Mount],
        command: list[str],
        seconds: float,
        env: dict[str, str],
        *,
        resources: dict[str, Any] | None = None,
    ) -> int:
        # Pre-read stat-only guard: reject oversized read-only directory mounts before any
        # base64 encoding or multi-GB ephemeral transfer.
        exceeds_limit, oversized_dir = _inspect_ro_mounts_size(mounts, self.pool.max_body_bytes)
        if oversized_dir is not None:
            raise ScorerInfraError(
                f"read-only directory mount {oversized_dir!r} exceeds warm_http transfer limit "
                f"({self.pool.max_body_bytes} bytes); configure execution.scorer='local_docker' "
                "or a resident scorer pool",
                ambiguous=False,
            )

        # Fallback 1: any mount target not matched as a standalone argv path/prefix (e.g. dev_d085 shell).
        if not scorer_daemon.mounts_covered_by_argv(command, mounts):
            return self._run_ephemeral(image, mounts, command, seconds, env, resources=resources)

        # Fallback 3: high-memory cases (e.g. D669 24 GB) stay ephemeral under the same global cap.
        if (
            resources
            and resources.get("memory_gb") is not None
            and float(resources["memory_gb"]) >= self.pool.ephemeral_memory_threshold_gb
        ):
            return self._run_ephemeral(image, mounts, command, seconds, env, resources=resources)

        # Fallback 2 (pre-read guard): oversized raw read-only files skip base64 encoding entirely.
        if exceeds_limit:
            return self._run_ephemeral(image, mounts, command, seconds, env, resources=resources)

        # Fallback 0 (pre-create guard): offline Docker providers cannot expose daemon ports.
        try:
            prov_check = self.pool.make_provider(self.provider_name)
        except Exception:
            prov_check = None
        if prov_check is not None:
            inner_prov = getattr(prov_check, "provider", prov_check)
            if isinstance(inner_prov, DockerSandbox) and inner_prov.network == "none":
                return self._run_ephemeral(image, mounts, command, seconds, env, resources=resources)

        job_id = f"j-{uuid.uuid4().hex}"
        payload = {
            "job_id": job_id,
            "command": [str(tok) for tok in command],
            "env": {str(k): str(v) for k, v in env.items()},
            "timeout_sec": float(seconds),
            "drop_uid_gid": True,
            "mounts": _encode_mounts(mounts),
        }
        payload_bytes = json.dumps(payload).encode("utf-8")

        # Fallback 2: encoded request body exceeds daemon max_body_bytes (default 16 MiB).
        if len(payload_bytes) > self.pool.max_body_bytes:
            return self._run_ephemeral(image, mounts, command, seconds, env, resources=resources)

        profile = self.profile
        cpu = (
            max(int(profile["cpu"]), int(resources["threads"]))
            if resources and resources.get("threads")
            else int(profile["cpu"])
        )
        memory = _max_memory(profile["memory"], resources.get("memory_gb") if resources else None)
        mapped_image = map_image(image, self.provider_name, self.deploy)
        gpu = int(profile.get("gpu", 0))
        gpu_mem = profile.get("gpu_mem")
        gpu_type = profile.get("gpu_type")
        key: WorkerKey = (mapped_image, cpu, memory, gpu, gpu_mem, gpu_type)
        min_remaining_sec = float(seconds) + self.pool.life_margin_sec
        max_life_min = max(
            int(profile.get("max_life_min", 60)),
            math.ceil((min_remaining_sec + 120.0) / 60.0),
        )
        ready_timeout_sec = int(profile.get("ready_timeout_sec", 600))

        for attempt in range(self.max_retries + 1):
            spec = SandboxSpec(
                image=mapped_image,
                cpu=cpu,
                memory=memory,
                gpu=gpu,
                gpu_mem=gpu_mem,
                gpu_type=gpu_type,
                max_life_min=max_life_min,
                ready_timeout_sec=ready_timeout_sec,
                shared_workspace=False,
                key=f"warm-scorer-{uuid.uuid4().hex[:16]}",
            )
            try:
                worker = self.pool.acquire_worker(
                    self.provider_name,
                    key,
                    spec,
                    min_remaining_sec=min_remaining_sec,
                )
            except _WarmBootstrapError as exc:
                if exc.immediate_fallback or (exc.fallback_ephemeral and float(seconds) <= self.pool.fallback_ephemeral_max_timeout_sec):
                    logger.warning("warm scorer bootstrap failed before dispatch; falling back to ephemeral: %s", exc)
                    return self._run_ephemeral(image, mounts, command, seconds, env, resources=resources)
                if attempt < self.max_retries:
                    delay = _bootstrap_retry_delay(attempt)
                    logger.warning(
                        "warm scorer bootstrap failed (ephemeral fallback disabled for timeout=%ss > %ss or disallowed); retrying in %.1fs (%d/%d): %s",
                        seconds,
                        self.pool.fallback_ephemeral_max_timeout_sec,
                        delay,
                        attempt + 1,
                        self.max_retries,
                        exc,
                    )
                    time.sleep(delay)
                    continue
                if exc.fallback_ephemeral:
                    raise ScorerInfraError(
                        f"warm scorer bootstrap failed (ephemeral fallback disabled for timeout={seconds}s > {self.pool.fallback_ephemeral_max_timeout_sec}s): {exc}",
                        ambiguous=False,
                    ) from exc
                raise ScorerInfraError(str(exc), ambiguous=False) from exc

            destroy_worker = False
            destroy_reason = ""
            try:
                # Capability preflight BEFORE grading (never misclassify MPI /dev/shm failures as invalid).
                self._check_worker_capabilities(worker, resources)

                notify_scorer_dispatch({"sandbox_id": worker.sid, "job_id": job_id})
                post_ambiguous = False
                try:
                    status, resp = worker.client.request(
                        "POST",
                        "/v1/jobs",
                        raw_body=payload_bytes,
                        timeout=30.0,
                    )
                except _PreSendError as exc:
                    # Confirmed before-send connection failure: destroy broken worker and retry fresh.
                    destroy_worker = True
                    destroy_reason = "destroyed"
                    if attempt < self.max_retries:
                        continue
                    raise ScorerInfraError(
                        f"warm scorer {worker.sid} pre-send connection error: {exc}",
                        ambiguous=False,
                        sandbox_id=worker.sid,
                        job_id=job_id,
                    ) from exc
                except _PostSendError:
                    # POST was sent but reply was lost -> MUST recover via same sid, NEVER replay!
                    post_ambiguous = True
                    status, resp = 0, {}

                if not post_ambiguous:
                    if status == 429:
                        destroy_worker = True
                        destroy_reason = "evicted_dirty"
                        if attempt < self.max_retries:
                            continue
                        raise ScorerInfraError(
                            f"warm scorer {worker.sid} rejected job {job_id} with HTTP 429: {resp}",
                            ambiguous=False,
                            sandbox_id=worker.sid,
                            job_id=job_id,
                        )
                    if status == 413:
                        # Body rejected before execution -> release healthy worker and use ephemeral.
                        self.pool.release_worker(worker, destroy=False)
                        worker = None  # type: ignore[assignment]
                        return self._run_ephemeral(image, mounts, command, seconds, env, resources=resources)
                    if status in (502, 503, 504):
                        post_ambiguous = True
                    elif status != 202:
                        destroy_worker = True
                        destroy_reason = "destroyed"
                        raise ScorerInfraError(
                            f"warm scorer {worker.sid} rejected job {job_id} with HTTP {status}: {resp}",
                            ambiguous=False,
                            sandbox_id=worker.sid,
                            job_id=job_id,
                        )

                try:
                    job = self._poll_until_terminal(
                        worker,
                        job_id,
                        timeout_sec=float(seconds),
                        initial_transport_fail=post_ambiguous,
                    )
                except _NotReceivedRetryError as exc:
                    if attempt < self.max_retries:
                        try:
                            worker.client.close()
                        except Exception:
                            pass
                        time.sleep(min(2.0, 0.3 * (2 ** attempt)) * random.uniform(0.8, 1.2))
                        continue
                    destroy_worker = True
                    destroy_reason = "destroyed"
                    raise ScorerInfraError(
                        str(exc),
                        ambiguous=False,
                        sandbox_id=worker.sid,
                        job_id=job_id,
                    ) from exc

                try:
                    _restore_outputs(mounts, job.get("output_files") or {})
                except OSError as exc:
                    raise ScorerInfraError(
                        f"failed to restore warm scorer outputs for {job_id}: {exc}",
                        ambiguous=True,
                        sandbox_id=worker.sid,
                        job_id=job_id,
                    ) from exc

                try:
                    worker.client.request("DELETE", f"/v1/jobs/{job_id}", timeout=10.0)
                except Exception:
                    pass

                worker.jobs_done += 1
                if job.get("dirty"):
                    worker.dirty = True
                    destroy_worker = True
                    destroy_reason = "evicted_dirty"
                elif worker.jobs_done >= self.pool.max_jobs_per_sandbox:
                    destroy_worker = True
                    destroy_reason = "evicted_max_jobs"
                elif worker.remaining_life(self.pool._clock()) < self.pool.life_margin_sec:
                    destroy_worker = True
                    destroy_reason = "evicted_life"

                if job.get("timed_out") or job.get("state") == "timeout":
                    raise TimeoutError("scorer timed out")
                if job.get("state") == "done" and job.get("exit_code") is not None:
                    return int(job["exit_code"])

                destroy_worker = True
                destroy_reason = destroy_reason or "evicted_dirty"
                raise ScorerInfraError(
                    f"warm scorer {worker.sid} job {job_id} ended in state {job.get('state')!r}: {job.get('error')}",
                    ambiguous=True,
                    sandbox_id=worker.sid,
                    job_id=job_id,
                )
            except ScorerInfraError:
                if worker is not None and worker.dirty:
                    destroy_worker = True
                    destroy_reason = destroy_reason or "evicted_dirty"
                raise
            finally:
                if worker is not None:
                    self.pool.release_worker(worker, destroy=destroy_worker, reason=destroy_reason)

        raise AssertionError("unreachable")


__all__ = [
    "WarmScorerPool",
    "WarmServiceScorerRunner",
    "WorkerKey",
]
