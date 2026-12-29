"""Single-use pre-warmed agent standby sandbox pool."""
from __future__ import annotations

import atexit
import logging
import math
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace

from .base import SandboxProvider, SandboxSpec
from .docker import redact_secrets

logger = logging.getLogger(__name__)


def _provider_fingerprint(provider: SandboxProvider | None) -> str:
    if provider is None:
        return ""
    fn = getattr(provider, "guest_env_fingerprint", None)
    return str(fn()) if callable(fn) else ""


def _redact_for_provider(text: str, provider: SandboxProvider | None) -> str:
    if provider is None:
        return text
    fn = getattr(provider, "guest_secret_values", None)
    secrets = fn() if callable(fn) else ()
    return redact_secrets(text, secrets) if secrets else text

StandbyKey = tuple[str, str, int, str, int, int | None, str | None, bool]


def standby_key(provider_name: str, spec: SandboxSpec) -> StandbyKey:
    """Return the exact pool lookup key for an agent sandbox specification."""
    return (
        str(provider_name),
        spec.image,
        int(spec.cpu),
        str(spec.memory),
        int(spec.gpu),
        spec.gpu_mem,
        spec.gpu_type,
        bool(spec.shared_workspace),
    )


@dataclass(frozen=True)
class _StandbyEntry:
    sid: str
    provider: SandboxProvider
    born_at: float
    ready_at: float
    max_life_min: int
    provider_fingerprint: str = ""


@dataclass(frozen=True)
class _Inflight:
    max_life_min: int


class StandbySandboxPool:
    """Single-use pre-warmed standby pool for untouched agent sandboxes.

    Sandboxes are handed out at most once via ``claim()`` together with the
    exact ``SandboxProvider`` wrapper (e.g. ``LedgerProvider``) that created
    them, and are never returned to the pool.
    """

    def __init__(
        self,
        *,
        target_standby: int = 2,
        standby_ttl_sec: float = 120.0,
        life_margin_min: int = 5,
        reaper_interval_sec: float = 5.0,
        default_prefetch: int = 0,
        max_total_standby: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        register_atexit: bool = True,
    ) -> None:
        self.target_standby = max(0, int(target_standby))
        self.standby_ttl_sec = max(0.0, float(standby_ttl_sec))
        self.life_margin_min = max(0, int(life_margin_min))
        self.reaper_interval_sec = max(0.01, float(reaper_interval_sec))
        self.default_prefetch = max(0, int(default_prefetch))
        self.max_total_standby = None if max_total_standby is None else max(0, int(max_total_standby))
        self._clock = clock

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._close_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._closed = False

        self._ready: dict[StandbyKey, deque[_StandbyEntry]] = {}
        self._inflight: dict[StandbyKey, list[_Inflight]] = {}
        self._waiters: dict[StandbyKey, int] = {}
        self._demand: dict[StandbyKey, int] = {}
        self._factories: dict[StandbyKey, Callable[[], SandboxProvider]] = {}
        self._templates: dict[StandbyKey, SandboxSpec] = {}
        self._bg_threads: set[threading.Thread] = set()
        self._reaper_thread: threading.Thread | None = None

        self._stats: dict[str, int] = {
            "hits": 0,
            "misses": 0,
            "created": 0,
            "expired": 0,
            "killed_unclaimed": 0,
        }

        self._atexit_registered = False
        if register_atexit:
            atexit.register(self.close)
            self._atexit_registered = True

    def __enter__(self) -> StandbySandboxPool:
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    def standby_max_life_min(self, requested_min_life: int) -> int:
        """Compute standby ``max_life_min`` with TTL + safety margin slack."""
        slack_min = math.ceil(self.standby_ttl_sec / 60.0) + self.life_margin_min
        return int(requested_min_life) + slack_min

    def _resolve_key(
        self,
        key_or_spec: StandbyKey | SandboxSpec,
        provider_name: str | None,
    ) -> tuple[StandbyKey, SandboxSpec | None]:
        if isinstance(key_or_spec, SandboxSpec):
            if not provider_name:
                raise ValueError("provider_name is required when key_or_spec is a SandboxSpec")
            return standby_key(provider_name, key_or_spec), key_or_spec
        return tuple(key_or_spec), None  # type: ignore[return-value]

    def set_demand(
        self,
        key_or_spec: StandbyKey | SandboxSpec,
        provider_name: str | int | None = None,
        remaining: int | None = None,
        *,
        provider_factory: Callable[[], SandboxProvider] | None = None,
        spec: SandboxSpec | None = None,
    ) -> None:
        """Declare remaining expected claims for a key and trigger bounded prefetch."""
        if (
            remaining is None
            and isinstance(provider_name, int)
            and not isinstance(provider_name, bool)
            and not isinstance(key_or_spec, SandboxSpec)
        ):
            remaining = provider_name
            provider_name = None
        if remaining is None:
            raise ValueError("remaining demand must be specified")
        prov_name_str = None if provider_name is None else str(provider_name)
        key, resolved_spec = self._resolve_key(key_or_spec, prov_name_str)
        tpl = spec if spec is not None else resolved_spec
        rem = max(0, int(remaining))

        with self._lock:
            if self._closed:
                return
            self._demand[key] = rem
            if provider_factory is not None:
                self._factories[key] = provider_factory
            if tpl is not None:
                prev = self._templates.get(key)
                if prev is None or tpl.max_life_min > prev.max_life_min:
                    self._templates[key] = tpl
            if rem > 0:
                self._replenish_locked(key)

    notify_demand = set_demand

    def claim(
        self,
        provider_name: str,
        provider_factory: Callable[[], SandboxProvider],
        spec: SandboxSpec,
        *,
        remaining_after: int | None = None,
    ) -> tuple[str, SandboxProvider]:
        """Claim a single-use untouched sandbox and its creating provider."""
        key = standby_key(provider_name, spec)
        req_life_sec = float(spec.max_life_min) * 60.0
        hit: _StandbyEntry | None = None
        stale: list[_StandbyEntry] = []
        probe_prov: SandboxProvider | None = None
        expected_fp: str | None = None

        for _probe_attempt in range(2):
            need_probe = False
            with self._lock:
                if not self._closed and self.target_standby > 0:
                    has_candidates = bool(self._ready.get(key) or self._inflight.get(key))
                    if has_candidates and expected_fp is None:
                        need_probe = True
                    else:
                        self._factories[key] = provider_factory
                        prev_tpl = self._templates.get(key)
                        if prev_tpl is None or spec.max_life_min > prev_tpl.max_life_min:
                            self._templates[key] = spec

                        if remaining_after is not None:
                            self._demand[key] = max(0, int(remaining_after))
                        elif key in self._demand:
                            self._demand[key] = max(0, self._demand[key] - 1)

                        hit, stale = self._pop_valid_locked(key, req_life_sec, expected_fp=expected_fp)

                        if hit is None:
                            inflight_compat = self._compat_inflight_locked(key, spec.max_life_min)
                            waiters = self._waiters.get(key, 0)
                            if waiters < inflight_compat:
                                self._waiters[key] = waiters + 1
                                try:
                                    while not self._closed:
                                        hit, more_stale = self._pop_valid_locked(key, req_life_sec, expected_fp=expected_fp)
                                        stale.extend(more_stale)
                                        if hit is not None:
                                            break
                                        inflight_compat = self._compat_inflight_locked(key, spec.max_life_min)
                                        if inflight_compat == 0 or self._waiters.get(key, 0) > inflight_compat:
                                            break
                                        self._cond.wait()
                                finally:
                                    left = self._waiters.get(key, 1) - 1
                                    if left > 0:
                                        self._waiters[key] = left
                                    else:
                                        self._waiters.pop(key, None)

                        if not self._closed:
                            self._replenish_locked(key)
            if need_probe:
                probe_prov = provider_factory()
                expected_fp = _provider_fingerprint(probe_prov)
                continue
            break

        for entry in stale:
            self._safe_kill(entry.provider, entry.sid, expired=True)

        if hit is not None:
            with self._lock:
                self._stats["hits"] += 1
            return hit.sid, hit.provider

        with self._lock:
            self._stats["misses"] += 1
        prov = probe_prov if probe_prov is not None else provider_factory()
        sid = prov.create(spec)
        return sid, prov

    def _compat_inflight_locked(self, key: StandbyKey, req_max_life_min: int) -> int:
        return sum(1 for tok in self._inflight.get(key, ()) if tok.max_life_min >= req_max_life_min)

    def _pop_valid_locked(
        self,
        key: StandbyKey,
        req_life_sec: float,
        *,
        expected_fp: str | None = None,
    ) -> tuple[_StandbyEntry | None, list[_StandbyEntry]]:
        q = self._ready.get(key)
        if not q:
            return None, []
        now = self._clock()
        stale: list[_StandbyEntry] = []
        while q:
            entry = q.popleft()
            age = now - entry.ready_at
            remaining_life = (entry.born_at + entry.max_life_min * 60.0) - now
            fp_mismatch = expected_fp is not None and entry.provider_fingerprint != expected_fp
            if fp_mismatch or age >= self.standby_ttl_sec or remaining_life < req_life_sec:
                stale.append(entry)
                continue
            if not q:
                self._ready.pop(key, None)
            return entry, stale
        self._ready.pop(key, None)
        return None, stale

    def _desired_standby_locked(self, key: StandbyKey) -> int:
        if self._closed or self.target_standby <= 0:
            return 0
        if key in self._demand:
            return min(self.target_standby, max(0, self._demand[key]))
        return min(self.target_standby, self.default_prefetch)

    def _replenish_locked(self, key: StandbyKey) -> None:
        if self._closed or self.target_standby <= 0:
            return
        factory = self._factories.get(key)
        tpl = self._templates.get(key)
        if factory is None or tpl is None:
            return
        desired = self._desired_standby_locked(key)
        current = len(self._ready.get(key, ())) + len(self._inflight.get(key, ()))
        needed = desired - current
        if needed <= 0:
            return
        if self.max_total_standby is not None:
            total_cur = sum(len(q) for q in self._ready.values()) + sum(len(v) for v in self._inflight.values())
            needed = min(needed, max(0, self.max_total_standby - total_cur))
        if needed <= 0:
            return
        self._ensure_reaper_locked()
        standby_life = self.standby_max_life_min(tpl.max_life_min)
        for _ in range(needed):
            standby_spec = replace(
                tpl,
                max_life_min=standby_life,
                key=f"standby-{uuid.uuid4().hex[:16]}",
            )
            tok = _Inflight(max_life_min=standby_life)
            self._inflight.setdefault(key, []).append(tok)
            t = threading.Thread(
                target=self._bg_create,
                args=(key, factory, standby_spec, tok),
                name=f"standby-create-{key[0]}",
                daemon=True,
            )
            self._bg_threads.add(t)
            try:
                t.start()
            except Exception:
                self._bg_threads.discard(t)
                self._remove_inflight_locked(key, tok)
                raise

    def _remove_inflight_locked(self, key: StandbyKey, tok: _Inflight) -> None:
        items = self._inflight.get(key)
        if items:
            try:
                items.remove(tok)
            except ValueError:
                pass
            if not items:
                self._inflight.pop(key, None)

    def _bg_create(
        self,
        key: StandbyKey,
        provider_factory: Callable[[], SandboxProvider],
        standby_spec: SandboxSpec,
        tok: _Inflight,
    ) -> None:
        sid: str | None = None
        prov: SandboxProvider | None = None
        try:
            born_at = self._clock()
            try:
                prov = provider_factory()
                sid = prov.create(standby_spec)
                ready_at = self._clock()
            except Exception as exc:
                logger.warning("standby prefetch create failed for %s: %s", key[1], _redact_for_provider(str(exc), prov))
                with self._lock:
                    self._remove_inflight_locked(key, tok)
                    self._cond.notify_all()
                return
            kill_now = False
            with self._lock:
                self._remove_inflight_locked(key, tok)
                self._stats["created"] += 1
                if self._closed:
                    kill_now = True
                else:
                    entry = _StandbyEntry(
                        sid=sid,
                        provider=prov,
                        born_at=born_at,
                        ready_at=ready_at,
                        max_life_min=standby_spec.max_life_min,
                        provider_fingerprint=_provider_fingerprint(prov),
                    )
                    self._ready.setdefault(key, deque()).append(entry)
                self._cond.notify_all()
            if kill_now and sid is not None and prov is not None:
                self._safe_kill(prov, sid, expired=False)
        finally:
            with self._lock:
                self._bg_threads.discard(threading.current_thread())

    def _ensure_reaper_locked(self) -> None:
        if self._reaper_thread is not None or self._closed:
            return
        t = threading.Thread(target=self._reaper_loop, name="standby-reaper", daemon=True)
        self._reaper_thread = t
        t.start()

    def _reaper_loop(self) -> None:
        while not self._stop_event.wait(self.reaper_interval_sec):
            try:
                self.reap_expired()
            except Exception as exc:
                logger.warning("standby reaper iteration failed: %s", exc)

    def reap_expired(self) -> int:
        """Kill all ready standbys that have reached or exceeded ``standby_ttl_sec``."""
        now = self._clock()
        expired: list[_StandbyEntry] = []
        with self._lock:
            for key in list(self._ready):
                q = self._ready[key]
                kept: deque[_StandbyEntry] = deque()
                while q:
                    entry = q.popleft()
                    if now - entry.ready_at >= self.standby_ttl_sec or now >= entry.born_at + entry.max_life_min * 60.0:
                        expired.append(entry)
                    else:
                        kept.append(entry)
                if kept:
                    self._ready[key] = kept
                else:
                    self._ready.pop(key, None)
        for entry in expired:
            self._safe_kill(entry.provider, entry.sid, expired=True)
        return len(expired)

    def _safe_kill(self, provider: SandboxProvider, sid: str, *, expired: bool) -> None:
        try:
            provider.kill(sid)
        except Exception as exc:
            logger.warning("failed to kill standby sandbox %s: %s", sid, exc)
        with self._lock:
            self._stats["killed_unclaimed"] += 1
            if expired:
                self._stats["expired"] += 1

    def stats(self) -> dict[str, int | bool]:
        """Return a thread-safe snapshot of pool counters and live state."""
        with self._lock:
            return {
                **self._stats,
                "ready": sum(len(q) for q in self._ready.values()),
                "inflight": sum(len(v) for v in self._inflight.values()),
                "closed": self._closed,
            }

    def close(self) -> None:
        """Stop prefetching, join all in-flight creates, and kill all unclaimed sandboxes."""
        with self._lock:
            self._closed = True
            self._stop_event.set()
            self._cond.notify_all()

        with self._close_lock:
            while True:
                with self._lock:
                    cur = threading.current_thread()
                    threads = [t for t in self._bg_threads if t is not cur]
                    reaper = self._reaper_thread if self._reaper_thread is not cur else None
                if not threads and reaper is None:
                    break
                for t in threads:
                    t.join()
                if reaper is not None:
                    reaper.join()
                    with self._lock:
                        if self._reaper_thread is reaper:
                            self._reaper_thread = None

            with self._lock:
                leftovers = [entry for q in self._ready.values() for entry in q]
                self._ready.clear()

            for entry in leftovers:
                self._safe_kill(entry.provider, entry.sid, expired=False)

            if self._atexit_registered:
                try:
                    atexit.unregister(self.close)
                except Exception:
                    pass
                self._atexit_registered = False


__all__ = ["StandbyKey", "StandbySandboxPool", "standby_key"]
