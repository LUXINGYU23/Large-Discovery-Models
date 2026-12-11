"""Alias to shared ldm_tts.sandbox.layout."""

import sys

import ldm_tts.sandbox.layout as _shared

sys.modules[__name__] = _shared
