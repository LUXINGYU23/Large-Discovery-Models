"""Resolve gateway addresses and optional path credentials."""

import time
from pathlib import Path
from urllib.parse import quote


def read_access_token(deploy: dict) -> str | None:
    path = deploy.get('gateway', {}).get('access_token_file')
    if not path:
        return None
    token = Path(path).read_text(encoding='utf-8').strip()
    if not token:
        raise ValueError('gateway access token file is empty')
    return token


def _with_token(url, deploy):
    token = read_access_token(deploy)
    return url.rstrip('/') + ('/k/' + quote(token, safe='') if token else '')


def resolve_gateway_url(deploy: dict, *, wait_sec: float = 0.0) -> str:
    config = deploy['gateway']
    path = config.get('url_file')
    if path:
        deadline = time.monotonic() + wait_sec
        while True:
            try:
                lines = Path(path).read_text(encoding='utf-8').splitlines()
            except FileNotFoundError:
                lines = []
            url = next((line.strip() for line in lines if line.strip()), None)
            if url:
                return _with_token(url, deploy)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(0.05, remaining))
    return _with_token(config['url'], deploy)


def resolve_local_gateway_url(deploy: dict) -> str:
    url = deploy['gateway'].get('local_url')
    return _with_token(url, deploy) if url else resolve_gateway_url(deploy)
