"""Compatibility import; standalone scoring is implemented once in feedback.fast_cache.

Hub-connected sessions instead use ldm_tts.hub.client.SimulationTools.
"""
from ..feedback.fast_cache import SimulationTools

__all__ = ["SimulationTools"]
