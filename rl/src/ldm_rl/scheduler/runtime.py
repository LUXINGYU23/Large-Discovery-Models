"""Construct the scheduler's deployment resources."""

import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener

from ldm_rl._util import append_no_proxy, open_storage
from ldm_rl.gateway.client import resolve_gateway_url, resolve_local_gateway_url
from ldm_rl.index import PostgresIndex, PostgresQueue, SqliteIndex, SqliteQueue
from ldm_rl.providers import load_deploy, load_providers
from ldm_rl.sandbox.config import load_scorer_pool_config, load_standby_pool_config

from .backend import RunContext, build_backend
from .loop import Scheduler


def _build_pools(deploy: dict):
    scorer_cfg = load_scorer_pool_config(deploy)
    warm_pool = None
    if scorer_cfg["mode"] == "warm_http":
        from ldm_rl.cases.warm_scorer import WarmScorerPool

        warm_pool = WarmScorerPool(deploy)
    standby_cfg = load_standby_pool_config(deploy)
    standby_pool = None
    if standby_cfg["enabled"]:
        from ldm_rl.sandbox.standby_pool import StandbySandboxPool

        standby_pool = StandbySandboxPool(
            target_standby=standby_cfg["target_standby"],
            standby_ttl_sec=standby_cfg["standby_ttl_sec"],
            life_margin_min=standby_cfg["life_margin_min"],
            reaper_interval_sec=standby_cfg["reaper_interval_sec"],
            default_prefetch=standby_cfg["default_prefetch"],
            max_total_standby=standby_cfg["max_total_standby"],
        )
    from ldm_rl.cases.resident_scorer import build_resident_scorer_pool

    resident_scorer_pool = build_resident_scorer_pool(deploy)
    return warm_pool, standby_pool, resident_scorer_pool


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
    warm_pool, standby_pool, resident_scorer_pool = _build_pools(deploy)
    return RunContext(
        root,
        open_storage(deploy["storage"], root),
        index,
        load_providers(Path(deploy["providers"])),
        gw_url,
        deploy,
        warm_scorer_pool=warm_pool,
        standby_pool=standby_pool,
        resident_scorer_pool=resident_scorer_pool,
    ), queue
def scheduler(ctx, queue):
    def status():
        with build_opener(ProxyHandler({})).open(resolve_local_gateway_url(ctx.deploy, fallback=ctx.gateway_url).rstrip("/") + "/_status", timeout=10) as resp:
            return json.load(resp)
    return Scheduler(queue, build_backend(ctx.deploy), ctx, status)
