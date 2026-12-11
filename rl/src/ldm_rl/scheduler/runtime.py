"""Construct the scheduler's deployment resources."""

import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener

from ldm_rl._util import append_no_proxy, open_storage
from ldm_rl.gateway.client import resolve_gateway_url
from ldm_rl.index import PostgresIndex, PostgresQueue, SqliteIndex, SqliteQueue
from ldm_rl.providers import load_deploy, load_providers

from .backend import RunContext, build_backend
from .loop import Scheduler


def open_deployment(path):
    deploy = load_deploy(Path(path))
    if commit := os.environ.get("LDM_RL_COMMIT"):
        os.environ["LDMRL_CODE_COMMIT"] = commit
    root, db = Path(deploy["data_root"]).expanduser().resolve(), deploy["database"]
    if not (url := db["url"]).startswith(("sqlite:///", "postgresql://", "postgres://")):
        raise ValueError(f"unsupported database URL: {url}")
    index, queue = ((idx := SqliteIndex(url)), SqliteQueue(idx)) if url.startswith("sqlite:///") else ((idx := PostgresIndex(url, db.get("password_file"))), PostgresQueue(idx))
    gw_url = resolve_gateway_url(deploy, wait_sec=float((gw_cfg := deploy.get("gateway", {})).get("url_wait_sec", 0.0)))
    append_no_proxy([urlsplit(u).hostname for u in (gw_url, gw_cfg.get("local_url")) if u])
    return RunContext(root, open_storage(deploy["storage"], root), index, load_providers(Path(deploy["providers"])), gw_url, deploy), queue
def scheduler(ctx, queue):
    def status():
        with build_opener(ProxyHandler({})).open(ctx.gateway_url.rstrip("/") + "/_status", timeout=10) as resp:
            return json.load(resp)
    return Scheduler(queue, build_backend(ctx.deploy), ctx, status)
