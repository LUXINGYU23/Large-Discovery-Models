import sys

import pytest
import yaml

from ldm_rl.gateway import __main__
from ldm_rl.providers.config import load_providers


def test_main_uses_deploy_and_providers(tmp_path, monkeypatch):
    provider = {'providers': {'p': {'api': 'openai-completions', 'base_url': 'http://localhost:1',
                                   'auth': {'scheme': 'none'}, 'models': {'m': {
                                       'context_window': 1000, 'max_output_tokens': 100,
                                       'thinking': 'off', 'reasoning_visibility': 'none',
                                       'capabilities': {}, 'pi': {}}}}}}
    provider_path = tmp_path / 'providers.yaml'
    provider_path.write_text(yaml.safe_dump(provider))
    deploy = {'data_root': str(tmp_path), 'providers': str(provider_path), 'storage': {'backend': 'local'},
              'gateway': {'listen': '127.0.0.1:8900', 'url': 'http://gateway:8900',
                          'state_dir': '{data_root}/gateway'}}
    deploy_path = tmp_path / 'deploy.yaml'
    deploy_path.write_text(yaml.safe_dump(deploy))
    calls = []
    monkeypatch.setattr(sys, 'argv', ['ldm_rl.gateway', '--deploy', str(deploy_path)])
    monkeypatch.setattr(__main__.web, 'run_app', lambda app, **kwargs: calls.append((app, kwargs)))
    __main__.main()
    assert calls[0][1]['host'] == '127.0.0.1'
    assert calls[0][1]['port'] == 8900
    assert (tmp_path / 'gateway').is_dir()
    provider['providers']['p']['auth']['scheme'] = 'session'
    provider['providers']['p']['retry'] = {'max': 1}
    provider_path.write_text(yaml.safe_dump(provider))
    with pytest.raises(ValueError, match='session requires retry'):
        load_providers(provider_path)
