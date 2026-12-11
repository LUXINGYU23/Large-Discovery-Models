"""Alias to shared ldm_tts.sandbox.ledger."""

import sys

import ldm_tts.sandbox.ledger as _shared

sys.modules[__name__] = _shared
