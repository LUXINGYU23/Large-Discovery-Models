"""Construct the scheduler's deployment resources."""

import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener

from ldm_rl.index import PostgresIndex, PostgresQueue, SqliteIndex, SqliteQueue
from ldm_rl.providers import load_deploy, load_providers
from ldm_rl.storage import LocalStorage, S3Storage

from .backend import LocalDockerBackend, RunContext
from .loop import Scheduler


def open_deployment(path):
    deploy = load_deploy(Path(path))
    if os.environ.get("LDM_RL_COMMIT"):
        os.environ.setdefault("LDMRL_CODE_COMMIT", os.environ["LDM_RL_COMMIT"])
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
    gateway_url = deploy["gateway"]["url"]
    host = urlsplit(gateway_url).hostname
    for name in ("NO_PROXY", "no_proxy"):
        existing = os.environ.get(name, "")
        os.environ[name] = ",".join(part for part in (existing, host) if part)
    context = RunContext(root, storage, index, load_providers(Path(deploy["providers"])), gateway_url, deploy)
    return context, queue


def scheduler(ctx, queue):
    def status():
        with build_opener(ProxyHandler({})).open(ctx.gateway_url.rstrip("/") + "/_status", timeout=10) as response:
            return json.load(response)

    return Scheduler(queue, LocalDockerBackend(ctx.deploy["scheduler"]["slots"]), ctx, status)
