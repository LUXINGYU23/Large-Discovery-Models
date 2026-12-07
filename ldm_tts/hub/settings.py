"""Deployment settings shared by the service and on-device administration CLI."""
import os
from pathlib import Path
from urllib.parse import urlsplit


def access_token(token_file=None):
    """Read the configured credential without putting it in process arguments."""
    filename = token_file or os.environ.get("LDM_HUB_TOKEN_FILE")
    if filename:
        value = Path(filename).read_text(encoding="utf-8").strip()
        if not value:
            raise ValueError("Hub credential file is empty")
        return value
    return os.environ.get("LDM_HUB_TOKEN") or None


def public_origin(value):
    if not value:
        return None
    parts = urlsplit(value)
    if (parts.scheme not in {"http", "https"} or not parts.hostname or
            parts.username is not None or parts.password is not None or
            parts.path not in {"", "/"} or parts.query or parts.fragment):
        raise ValueError("public origin must be an HTTP(S) scheme, host and optional port, without a path")
    port = parts.port  # Validate the port before creating the server or database.
    host = parts.hostname
    if ":" in host:
        host = f"[{host}]"
    suffix = f":{port}" if port and port != (443 if parts.scheme == "https" else 80) else ""
    return f"{parts.scheme}://{host}{suffix}"
