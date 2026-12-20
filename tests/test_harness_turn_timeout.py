import json
from types import SimpleNamespace

import pytest

from ldm_tts.harness.client import HarnessClient
from ldm_tts.harness.container import pi_sidecar_command
from ldm_tts.harness.turn_timeout import response_deadline_seconds, TURN_TIMEOUT_ENV


@pytest.mark.parametrize('mode,expected', [('configured', 0.01), ('off', None)])
def test_actual_exchange_uses_optional_turn_deadline(monkeypatch, mode, expected):
    monkeypatch.setenv(TURN_TIMEOUT_ENV, mode)
    client = object.__new__(HarnessClient)
    client._process = SimpleNamespace(stdin=object(), poll=lambda: None)
    client.response_timeout_seconds = 0.01
    client._protocol_version = 'test'
    client.config = SimpleNamespace(campaign_id='campaign')
    client._send_frame = lambda frame: None
    def get(timeout):
        if expected is None:
            assert timeout is None
        else:
            assert 0 < timeout <= expected + 1e-8
        return json.dumps(dict(type='turn_committed', requestId='request',
                               protocolVersion='test', campaignId='campaign', turns=[]))
    client._responses = SimpleNamespace(get=get)
    assert client._exchange(dict(type='run_turn', requestId='request'),
                            'turn_committed', None, None, None)['turns'] == []


def test_off_preserves_control_plane_deadlines(monkeypatch):
    monkeypatch.setenv(TURN_TIMEOUT_ENV, 'off')
    for frame in ['initialize', 'close', 'bootstrap_secret']:
        assert response_deadline_seconds(frame, 30) == 30
    monkeypatch.setenv(TURN_TIMEOUT_ENV, 'typo')
    with pytest.raises(ValueError, match='configured or off'):
        response_deadline_seconds('run_turn', 30)


def test_runtime_policy_is_forwarded_and_audited(tmp_path, monkeypatch):
    monkeypatch.setenv(TURN_TIMEOUT_ENV, 'off')
    command = pi_sidecar_command(tmp_path/'artifacts', 'test-image', cache_root=tmp_path/'cache')
    assert TURN_TIMEOUT_ENV+'=off' in command
    assert json.loads((tmp_path/'artifacts/turn-timeout-policy.json').read_text())['mode'] == 'off'
