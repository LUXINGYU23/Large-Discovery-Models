"""Alias to shared ldm_tts.sandbox.delta."""

import sys

import ldm_tts.sandbox.delta as _shared

sys.modules[__name__] = _shared
