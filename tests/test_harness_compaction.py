import json
from dataclasses import replace

import pytest

from ldm_tts.harness.compaction import CompactionConfig, load_compaction_profile


def test_reference_resolves_relative_and_only_extracts_provider_settings(tmp_path):
    (tmp_path/'secret').write_text('fixture-secret')
    (tmp_path/'summary.json').write_text(json.dumps(dict(base_url='https://summary.invalid/v1',
        model='fixture-summary', context_window=262144, api_key_file='secret',
        tools=['not inherited'], task_description='not inherited', thinking='max')))
    config, secrets = load_compaction_profile({'compaction_profile':'summary.json'}, tmp_path/'main.json')
    assert config.model == 'fixture-summary'
    assert config.thinking == 'max'
    assert secrets == {'LDM_COMPACTION_API_KEY':'fixture-secret'}
    assert 'fixture-secret' not in json.dumps(config.to_dict())
    assert 'tools' not in config.to_dict()
    assert load_compaction_profile({}, tmp_path/'main.json') == (None, {})


@pytest.mark.parametrize('changes', [dict(context_window=32768), dict(timeout_seconds=0),
    dict(thinking='invalid'), dict(provider_auth='oauth-guess'), dict(base_url='https://user:secret@example.com'),
    dict(provider_request_body={'model':'override'}), dict(provider_request_body={'reasoning_effort':'low'}),
    dict(provider_request_body={'tools':[]}), dict(wire_api='unsupported')])
def test_invalid_settings_rejected(changes):
    config = CompactionConfig(base_url='https://example.com/v1', model='summary', context_window=262144)
    with pytest.raises(ValueError):
        replace(config, **changes)


@pytest.mark.parametrize('extra', [dict(compaction_profile='again.json'), dict(api_key='inline')])
def test_recursive_and_inline_secrets_rejected(tmp_path, extra):
    (tmp_path/'s.json').write_text(json.dumps(dict(base_url='https://example.com', model='s',
        context_window=262144, **extra)))
    with pytest.raises(ValueError):
        load_compaction_profile({'compaction_profile':'s.json'}, tmp_path/'main.json')


def test_frozen_reference_and_identity_survive_moving_snapshot(tmp_path):
    import shutil
    from ldm_tts.harness.compaction import freeze_compaction_reference, pin_provider_configuration
    original = tmp_path/'source'
    original.mkdir()
    (original/'key').write_text('fixture-key')
    (original/'summary.json').write_text(json.dumps(dict(base_url='https://example.com/v1',model='s',
        context_window=262144,api_key_file='key')))
    profile = dict(model='main', base_url='https://main.invalid', compaction_profile='summary.json')
    frozen = freeze_compaction_reference(profile, original/'main.json', tmp_path/'snapshot')
    shutil.copytree(tmp_path/'snapshot',tmp_path/'child')
    config, secrets = load_compaction_profile(frozen,tmp_path/'child/main.json')
    assert secrets['LDM_COMPACTION_API_KEY']=='fixture-key'
    pin_provider_configuration(tmp_path/'child',profile,config)
    pin_provider_configuration(tmp_path/'child',profile,config)
    with pytest.raises(ValueError,match='changed on resume'):
        pin_provider_configuration(tmp_path/'child',profile,replace(config,model='changed'))
