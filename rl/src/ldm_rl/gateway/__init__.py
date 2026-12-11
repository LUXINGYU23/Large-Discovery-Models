"""Protocol-neutral recording gateway."""

from .client import read_access_token, resolve_gateway_url, resolve_local_gateway_url
from .server import create_app

__all__ = ['create_app', 'read_access_token', 'resolve_gateway_url', 'resolve_local_gateway_url']
