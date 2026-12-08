"""Append sandbox lifecycle events and reap abandoned instances."""

import json
import os
import time
from pathlib import Path


def append(ledger, event, sandbox_id, provider, *, key="", owner="", pid=None):
    path = Path(ledger)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"event": event, "sandbox_id": sandbox_id, "provider": provider, "key": key,
              "owner": owner, "pid": os.getpid() if pid is None else pid, "t": time.time()}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")


def reap(ledger, providers):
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
    for (name, sid), event in live.items():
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
