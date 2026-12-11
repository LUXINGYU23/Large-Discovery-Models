"""Construct the scheduler's deployment resources."""

import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener

from ldm_rl.gateway.client import resolve_gateway_url
from ldm_rl.index import PostgresIndex, PostgresQueue, SqliteIndex, SqliteQueue
from ldm_rl.providers import load_deploy, load_providers
from ldm_rl.storage import LocalStorage, S3Storage

from .backend import RunContext, build_backend
from .loop import Scheduler


def open_deployment(path):
    deploy = load_deploy(Path(path))
    if os.environ.get("LDM_RL_COMMIT"):
        os.environ["LDMRL_CODE_COMMIT"] = os.environ["LDM_RL_COMMIT"]
    root = Path(deploy["data_root"]).expanduser().resolve()
    config = dict(deploy["storage"])
    backend = config.pop("backend")
    if backend == "local":
        storage = LocalStorage(root)
    elif backend == "s3":
        storage = S3Storage(**config)
    else:
        raise ValueError(f"unknown storage backend: {backend}")
    database = deploy["database"]
    url = database["url"]
    if url.startswith("sqlite:///"):
        index = SqliteIndex(url)
        queue = SqliteQueue(index)
    elif url.startswith(("postgresql://", "postgres://")):
        index = PostgresIndex(url, database.get("password_file"))
        queue = PostgresQueue(index)
    else:
        raise ValueError(f"unsupported database URL: {url}")
    gateway_url = resolve_gateway_url(deploy, wait_sec=float(deploy.get("gateway", {}).get("url_wait_sec", 0.0)))
    hosts = [urlsplit(gateway_url).hostname]
    if deploy["gateway"].get("local_url"):
        hosts.append(urlsplit(deploy["gateway"]["local_url"]).hostname)
    existing = (os.environ.get("NO_PROXY", "") + "," + os.environ.get("no_proxy", "")).split(",")
    merged = ",".join(dict.fromkeys(part.strip() for part in (*existing, *hosts) if part and part.strip()))
    for name in ("NO_PROXY", "no_proxy"):
        os.environ[name] = merged
    context = RunContext(root, storage, index, load_providers(Path(deploy["providers"])), gateway_url, deploy)
    return context, queue


def scheduler(ctx, queue):
    def status():
        with build_opener(ProxyHandler({})).open(ctx.gateway_url.rstrip("/") + "/_status", timeout=10) as response:
            return json.load(response)

    return Scheduler(queue, build_backend(ctx.deploy), ctx, status)
