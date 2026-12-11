"""Stable C/B/Q channel IDs. Q is absolute pKd = -log10(Kd in M)."""
import math
COMPUTE, BINARY, TARGET = range(3)
CHANNEL_NAMES = ("compute.score", "supernatant_binding", "purified_affinity")
def kd_nm_to_pkd(value):
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Kd must be positive and finite")
    return 9. - math.log10(value)
def pkd_to_kd_nm(value):
    return 10. ** (9. - value)
