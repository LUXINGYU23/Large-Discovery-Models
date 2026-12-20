"""Public C-channel units. Tool-only scores never become C observations implicitly."""
import math

LEGACY = 'ipsae'
AFFINITY = 'esmfold2_prodigy'
PROTOCOLS = {
    LEGACY: dict(unit='ipSAE', version='esmfold2-ipsae-v1', label='ESMFold2 + ipSAE'),
    AFFINITY: dict(unit='pKd', version='esmfold2-prodigy-pkd-v1', label='ESMFold2 + PRODIGY pKd'),
}


def protocol(args):
    return getattr(args, 'compute_score_protocol', LEGACY) or LEGACY


def pkd(kd_molar):
    if isinstance(kd_molar, bool) or not isinstance(kd_molar, (int, float)) or not math.isfinite(kd_molar) or kd_molar <= 0:
        raise ValueError('PRODIGY kd_molar must be a finite positive concentration in M')
    return -math.log10(kd_molar)


def check_route(args, route):
    expected = protocol(args)
    if expected not in PROTOCOLS:
        raise ValueError('unknown compute_score_protocol; expected ipsae or esmfold2_prodigy')
    actual = AFFINITY if route['provider'] == 'local.esmfold2_prodigy' else LEGACY
    if expected != actual or route.get('result_unit', PROTOCOLS[actual]['unit']) != PROTOCOLS[expected]['unit']:
        raise ValueError('compute route/protocol mismatch; use a new session and matching --compute-score-protocol')


def public_description(args):
    return PROTOCOLS[protocol(args)]['label']
