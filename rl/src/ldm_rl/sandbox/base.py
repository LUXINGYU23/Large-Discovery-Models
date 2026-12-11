"""Alias to shared ldm_tts.sandbox.base."""

import sys

import ldm_tts.sandbox.base as _shared

sys.modules[__name__] = _shared
