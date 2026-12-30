"""Protocol-neutral recording gateway."""

from .client import (
    assert_no_gateway_credential,
    has_gateway_credential,
    read_access_token,
    resolve_admin_gateway_url,
    resolve_gateway_url,
    resolve_local_gateway_url,
)
from .server import create_app

__all__ = [
    'assert_no_gateway_credential',
    'create_app',
    'has_gateway_credential',
    'read_access_token',
    'resolve_admin_gateway_url',
    'resolve_gateway_url',
    'resolve_local_gateway_url',
]
