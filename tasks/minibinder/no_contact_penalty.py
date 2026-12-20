"""Explicit benchmark penalty, never a predicted PRODIGY binding energy."""
import math

FIELD = "no_contact_delta_g_kcal_mol"
VERSION = "no-contact-delta-g-v1"
R_KCAL = 0.00198720425864083


def parameters(config, temperature_c):
    if FIELD not in config:
        return None  # Preserve historical protocols and cache identities.
    value = config[FIELD]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{FIELD} must be finite")
    temperature_k = temperature_c + 273.15
    exponent = value / (R_KCAL * temperature_k)
    try:
        kd = math.exp(exponent)
    except OverflowError:
        raise ValueError(f"{FIELD} produces an unrepresentable Kd") from None
    if not math.isfinite(kd) or kd <= 0:
        raise ValueError(f"{FIELD} produces an unrepresentable Kd")
    return {"version": VERSION, FIELD: float(value), "temperature_c": temperature_c,
            "effective_kd_molar": kd, "effective_pkd": -exponent / math.log(10)}


def prediction(policy):
    return {"method": "benchmark_no_contact_penalty", "version": VERSION,
            "status": "no_contact", "delta_g_kcal_mol": None,
            "kd_source": "configured_penalty", "penalty": policy,
            "kd_molar": policy["effective_kd_molar"]}
