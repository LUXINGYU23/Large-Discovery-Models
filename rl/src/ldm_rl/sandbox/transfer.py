"""Alias to shared ldm_tts.sandbox.transfer."""

import sys

import ldm_tts.sandbox.transfer as _shared

sys.modules[__name__] = _shared
