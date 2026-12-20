"""Explicit runtime deadline override, independent of model and frozen prompts."""
import os


TURN_TIMEOUT_ENV = 'LDM_HARNESS_TURN_TIMEOUT'


def turn_timeout_mode():
    mode = os.environ.get(TURN_TIMEOUT_ENV, 'configured')
    if mode not in {'configured', 'off'}:
        raise ValueError(f'{TURN_TIMEOUT_ENV} must be configured or off')
    return mode


def response_deadline_seconds(frame_type, configured_seconds):
    # Startup, close, provider transport and individual tools keep their limits.
    if turn_timeout_mode() == 'off' and frame_type == 'run_turn':
        return None
    return configured_seconds
