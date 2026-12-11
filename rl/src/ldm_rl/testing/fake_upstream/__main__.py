import argparse
from pathlib import Path

import yaml
from aiohttp import web

from .server import APIS, create_app

p = argparse.ArgumentParser(description="Scripted or replay protocol-native upstream")
s = p.add_mutually_exclusive_group(required=True)
for t, n, kw in ((p, "--api", {"choices": APIS, "required": True}), (p, "--listen", {"required": True}),
                 (p, "--seed", {"type": int, "default": 0}), *((x, k, {"type": Path}) for x, k in (
                 (s, "--script"), (s, "--replay-dir"), (p, "--record-dir"), (p, "--faults")))):
    t.add_argument(n, **kw)
a, ld = p.parse_args(), lambda f: yaml.safe_load(f.read_text()) if f else None
host, port = a.listen.rsplit(":", 1)
web.run_app(create_app(a.api, ld(a.script), record_dir=a.record_dir, replay_dir=a.replay_dir,
                       faults=ld(a.faults), seed=a.seed), host=host, port=int(port))
