"""Append sandbox lifecycle events and reap abandoned instances."""

import json
import os
import socket
import time
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from ldm_rl._util import read_jsonl

from .base import register, unregister

_host = lambda: os.environ.get("OPENSANDBOX_ID") or socket.gethostname()
def append(ledger, event, sandbox_id, provider, *, key="", owner="", pid=None):
    (path := Path(ledger)).parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"event": event, "sandbox_id": sandbox_id, "provider": provider, "key": key, "owner": owner, "pid": os.getpid() if pid is None else pid, "t": time.time(), "host": _host()}) + "\n")
def reap(ledger, providers, *, all_hosts=False):
    path, live, killed, host = Path(ledger), {}, [], _host()
    for ev in read_jsonl(path):
        if ev["event"] == "create":
            live[(ev["provider"], ev["sandbox_id"])] = ev
        elif ev["event"] == "kill":
            live.pop((ev["provider"], ev["sandbox_id"]), None)
    for (name, sid), ev in live.items():
        if (not all_hosts and ev.get("host", host) != host) or isinstance(pid := ev.get("pid"), bool) or not isinstance(pid, int) or pid <= 0:
            continue
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            providers[name].kill(sid)
            append(path, "kill", sid, name, key=ev.get("key", ""), owner=ev.get("owner", ""), pid=pid)
            killed.append(sid)
        except PermissionError:
            pass
    return killed
class LedgerProvider:
    def __init__(self, provider, name, ledger, owner=""):
        self.provider, self.name, self.ledger, self.owner, self.keys = provider, name, ledger, owner, {}
    __getattr__ = lambda self, name: getattr(self.provider, name)
    def create(self, spec):
        spec = spec if spec.key else replace(spec, key=uuid4().hex)
        self.keys[(sid := self.provider.create(spec))] = spec.key
        return (register(self, sid), unregister(self.provider, sid), append(self.ledger, "create", sid, self.name, key=spec.key, owner=self.owner)) and sid
    def kill(self, sid):
        self.provider.kill(sid)
        sid in self.keys and append(self.ledger, "kill", sid, self.name, key=self.keys.pop(sid), owner=self.owner)
        unregister(self, sid)
