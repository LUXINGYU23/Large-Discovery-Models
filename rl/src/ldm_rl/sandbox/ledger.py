"""Append sandbox lifecycle events and reap abandoned instances."""

import json
import os
import socket
import time
from pathlib import Path


def append(ledger, event, sandbox_id, provider, *, key="", owner="", pid=None):
    path = Path(ledger)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"event": event, "sandbox_id": sandbox_id, "provider": provider, "key": key,
              "owner": owner, "pid": os.getpid() if pid is None else pid, "t": time.time(),
              "host": os.environ.get("OPENSANDBOX_ID") or socket.gethostname()}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")


def reap(ledger, providers, *, all_hosts=False):
    path = Path(ledger)
    if not path.exists():
        return []
    live = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        identity = (event["provider"], event["sandbox_id"])
        if event["event"] == "create":
            live[identity] = event
        elif event["event"] == "kill":
            live.pop(identity, None)
    killed = []
    host = os.environ.get("OPENSANDBOX_ID") or socket.gethostname()
    for (name, sid), event in live.items():
        if not all_hosts and event.get("host", host) != host:
            continue
        try:
            os.kill(event["pid"], 0)
        except ProcessLookupError:
            providers[name].kill(sid)
            append(path, "kill", sid, name, key=event.get("key", ""), owner=event.get("owner", ""),
                   pid=event["pid"])
            killed.append(sid)
        except PermissionError:
            continue
    return killed


class LedgerProvider:
    """Record lifecycle events for one named provider."""

    def __init__(self, provider, name, ledger, owner=""):
        self.provider = provider
        self.name = name
        self.ledger = ledger
        self.owner = owner
        self.keys = {}

    def __getattr__(self, name):
        return getattr(self.provider, name)

    def create(self, spec):
        from dataclasses import replace
        from uuid import uuid4

        from .base import register, unregister

        if not spec.key:
            spec = replace(spec, key=uuid4().hex)
        sid = self.provider.create(spec)
        self.keys[sid] = spec.key
        register(self, sid)
        unregister(self.provider, sid)
        append(self.ledger, "create", sid, self.name, key=spec.key, owner=self.owner)
        return sid

    def kill(self, sid):
        from .base import unregister

        self.provider.kill(sid)
        if sid in self.keys:
            append(self.ledger, "kill", sid, self.name, key=self.keys.pop(sid), owner=self.owner)
        unregister(self, sid)
