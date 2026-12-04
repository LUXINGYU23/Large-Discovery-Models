"""Scripted protocol-native test upstream."""

from .server import FakeUpstream, create_app

__all__ = ["FakeUpstream", "create_app"]
