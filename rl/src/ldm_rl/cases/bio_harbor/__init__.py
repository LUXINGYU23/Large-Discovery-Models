"""Bio-Harbor suite importer materializing LDM-RL discovery_bench cases."""

from __future__ import annotations

__all__ = [
    "import_bio_harbor_suite",
    "import_bio_harbor_task",
]


def __getattr__(name: str):
    if name in __all__:
        from . import importer

        return getattr(importer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
