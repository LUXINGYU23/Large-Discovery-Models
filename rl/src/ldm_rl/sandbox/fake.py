"""Alias to shared ldm_tts.sandbox.fake."""

import sys

import ldm_tts.sandbox.fake as _shared

sys.modules[__name__] = _shared
