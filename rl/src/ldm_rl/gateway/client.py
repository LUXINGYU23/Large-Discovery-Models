"""Resolve gateway addresses and optional path credentials."""

import re
import time
from pathlib import Path
from urllib.parse import quote, urlsplit

_CREDENTIAL_PATH_RE = re.compile(r"(?:^|/)k/[^/]+")


def has_gateway_credential(url: str) -> bool:
    """Return True if ``url`` contains a legacy ``/k/<token>`` credential path segment."""
    return bool(url and _CREDENTIAL_PATH_RE.search(urlsplit(url).path))


def assert_no_gateway_credential(url: str, *, label: str = "gateway URL") -> str:
    """Reject credential-bearing (``/k/<token>``) gateway URLs before persistence or reuse."""
    if has_gateway_credential(url):
        raise ValueError(f"legacy credential-bearing {label} containing '/k/<token>' is forbidden")
    return url


def read_access_token(deploy: dict) -> str | None:
    if (path := deploy.get("gateway", {}).get("access_token_file")) and not (token := Path(path).read_text(encoding="utf-8").strip()):
        raise ValueError("gateway access token file is empty")
    return token if path else None


_with_token = lambda url, deploy: url.rstrip("/") + ("/k/" + quote(t, safe="") if (t := read_access_token(deploy)) else "")


def resolve_gateway_url(deploy: dict, *, wait_sec: float = 0.0) -> str:
    """Return the credential-free public gateway base URL (never embeds admin tokens)."""
    cfg, deadline = deploy["gateway"], time.monotonic() + wait_sec
    while path := cfg.get("url_file"):
        try:
            if url := next((ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()), None):
                return assert_no_gateway_credential(url.rstrip("/"), label="published gateway url_file")
        except FileNotFoundError:
            pass
        if (rem := deadline - time.monotonic()) <= 0:
            break
        time.sleep(min(0.05, rem))
    return assert_no_gateway_credential(cfg["url"].rstrip("/"), label="gateway.url")


def resolve_local_gateway_url(deploy: dict | None, *, fallback: str | None = None) -> str:
    """Return the in-memory admin gateway URL with optional access token attached."""
    d = deploy or {}
    if u := (d.get("gateway") or {}).get("local_url"):
        return _with_token(u, d)
    if fallback is not None:
        return fallback if has_gateway_credential(fallback) else _with_token(fallback, d)
    return _with_token(resolve_gateway_url(d), d)


resolve_admin_gateway_url = resolve_local_gateway_url
