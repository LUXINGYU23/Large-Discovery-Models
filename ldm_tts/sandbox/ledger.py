"""Append sandbox lifecycle events and reap abandoned instances."""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from .base import SandboxProvider, SandboxSpec, register, unregister

_append_lock = threading.Lock()


def _current_host() -> str:
    return os.environ.get("OPENSANDBOX_ID") or socket.gethostname()


def append(
    ledger: Path | str,
    event: str,
    sandbox_id: str,
    provider: str,
    *,
    key: str = "",
    owner: str = "",
    pid: int | None = None,
) -> None:
    path = Path(ledger)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "event": event,
        "sandbox_id": sandbox_id,
        "provider": provider,
        "key": key,
        "owner": owner,
        "pid": os.getpid() if pid is None else pid,
        "t": time.time(),
        "host": _current_host(),
    }
    line = json.dumps(record) + "\n"
    with _append_lock, path.open("a", encoding="utf-8") as stream:
        stream.write(line)


def reap(
    ledger: Path | str,
    providers: Mapping[str, SandboxProvider],
    *,
    all_hosts: bool = False,
) -> list[str]:
    path = Path(ledger)
    if not path.exists():
        return []
    live: dict[tuple[str, str], dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        identity = (str(event["provider"]), str(event["sandbox_id"]))
        if event["event"] == "create":
            live[identity] = event
        elif event["event"] == "kill":
            live.pop(identity, None)
    killed: list[str] = []
    host = _current_host()
    for (name, sid), event in live.items():
        entry_host = event.get("host", host)
        same_host = entry_host == host
        if not all_hosts and not same_host:
            continue
        if same_host:
            try:
                os.kill(int(event["pid"]), 0)
            except ProcessLookupError:
                pass
            except PermissionError:
                continue
            else:
                continue
        providers[name].kill(sid)
        append(
            path,
            "kill",
            sid,
            name,
            key=str(event.get("key", "")),
            owner=str(event.get("owner", "")),
            pid=int(event["pid"]),
        )
        killed.append(sid)
    return killed


class LedgerProvider:
    """Record lifecycle events for one named provider."""

    def __init__(
        self,
        provider: SandboxProvider,
        name: str,
        ledger: Path | str,
        owner: str = "",
    ) -> None:
        self.provider = provider
        self.name = name
        self.ledger = Path(ledger)
        self.owner = owner
        self._lock = threading.Lock()
        self.keys: dict[str, str] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self.provider, name)

    def create(self, spec: SandboxSpec) -> str:
        if not spec.key:
            spec = replace(spec, key=uuid4().hex)
        sid = self.provider.create(spec)
        with self._lock:
            self.keys[sid] = spec.key
        register(self, sid)
        unregister(self.provider, sid)
        append(self.ledger, "create", sid, self.name, key=spec.key, owner=self.owner)
        return sid

    def kill(self, sid: str) -> None:
        self.provider.kill(sid)
        with self._lock:
            key = self.keys.pop(sid, None)
        if key is not None:
            append(self.ledger, "kill", sid, self.name, key=key, owner=self.owner)
        unregister(self, sid)


__all__ = ["LedgerProvider", "append", "reap"]
