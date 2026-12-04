"""Construct the scheduler's deployment resources."""

import json
from pathlib import Path
from urllib.request import urlopen

from ldm_rl.index import PostgresIndex, PostgresQueue, SqliteIndex, SqliteQueue
from ldm_rl.providers import load_deploy, load_providers
from ldm_rl.storage import LocalStorage, S3Storage

from .backend import LocalDockerBackend, RunContext
from .loop import Scheduler


def open_deployment(path):
    deploy = load_deploy(Path(path))
    root = Path(deploy["data_root"]).expanduser().resolve()
    config = dict(deploy["storage"])
    backend = config.pop("backend")
    storage = LocalStorage(root) if backend == "local" else S3Storage(**config)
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
    context = RunContext(root, storage, index, load_providers(Path(deploy["providers"])),
                         deploy["gateway"]["url"], deploy)
    return context, queue


def scheduler(ctx, queue):
    def status():
        with urlopen(ctx.gateway_url.rstrip("/") + "/_status", timeout=10) as response:
            return json.load(response)

    return Scheduler(queue, LocalDockerBackend(ctx.deploy["scheduler"]["slots"]), ctx, status)
