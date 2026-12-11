"""Alias to shared ldm_tts.sandbox.docker."""

import sys

import ldm_tts.sandbox.docker as _shared

sys.modules[__name__] = _shared
