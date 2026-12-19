"""Resolve gateway addresses and optional path credentials."""

import time
from pathlib import Path
from urllib.parse import quote


def read_access_token(deploy: dict) -> str | None:
    if (path := deploy.get("gateway", {}).get("access_token_file")) and not (token := Path(path).read_text(encoding="utf-8").strip()):
        raise ValueError("gateway access token file is empty")
    return token if path else None
_with_token = lambda url, deploy: url.rstrip("/") + ("/k/" + quote(t, safe="") if (t := read_access_token(deploy)) else "")
def resolve_gateway_url(deploy: dict, *, wait_sec: float = 0.0) -> str:
    cfg, deadline = deploy["gateway"], time.monotonic() + wait_sec
    while path := cfg.get("url_file"):
        try:
            if url := next((ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()), None):
                return _with_token(url, deploy)
        except FileNotFoundError:
            pass
        if (rem := deadline - time.monotonic()) <= 0:
            break
        time.sleep(min(0.05, rem))
    return _with_token(cfg["url"], deploy)
def resolve_local_gateway_url(deploy: dict | None, *, fallback: str | None = None) -> str:
    if u := ((deploy or {}).get("gateway") or {}).get("local_url"):
        return _with_token(u, deploy)
    return fallback if fallback is not None else resolve_gateway_url(deploy)
