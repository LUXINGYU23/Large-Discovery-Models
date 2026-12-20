"""Optional summarization provider; credentials stay in the sidecar secret channel."""
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

COMPACTION_SECRET = 'LDM_COMPACTION_API_KEY'
MAIN_CONTEXT_WINDOW = 262144
MIN_SUMMARY_INPUT = MAIN_CONTEXT_WINDOW - 65536 + 8192


@dataclass(frozen=True)
class CompactionConfig:
    base_url: str
    model: str
    context_window: int
    max_output_tokens: int = 16384
    thinking: str = 'high'
    timeout_seconds: int = 300
    wire_api: str = 'responses'
    provider_auth: str = 'bearer'
    provider_request_body: dict = field(default_factory=dict)

    def __post_init__(self):
        url = urlsplit(self.base_url)
        if (url.scheme not in {'http', 'https'} or not url.hostname or url.username
                or url.password or url.query or url.fragment):
            raise ValueError('compaction base_url must be a credential-free HTTP(S) URL')
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError('compaction model is required')
        if self.wire_api not in {'responses', 'chat_completions'}:
            raise ValueError('unsupported compaction wire_api')
        if self.provider_auth not in {'bearer', 'google_api_key'}:
            raise ValueError('unsupported compaction provider_auth')
        if self.thinking not in {'off','minimal','low','medium','high','xhigh','max'}:
            raise ValueError('unsupported compaction thinking')
        for key in ('context_window', 'max_output_tokens', 'timeout_seconds'):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f'compaction {key} must be a positive integer')
        if self.context_window < MIN_SUMMARY_INPUT + self.max_output_tokens:
            raise ValueError('compaction context_window cannot accommodate the main model history and output reserve')
        forbidden = {'model','input','messages','stream','tools','instructions','tool_choice',
                     'max_tokens','max_output_tokens','max_completion_tokens','reasoning','reasoning_effort'}
        if not isinstance(self.provider_request_body, dict) or forbidden & self.provider_request_body.keys():
            raise ValueError('compaction provider_request_body cannot override protocol, thinking or output settings')

    def to_dict(self):
        return dict(baseUrl=self.base_url, model=self.model, contextWindow=self.context_window,
                    maxOutputTokens=self.max_output_tokens, thinking=self.thinking,
                    timeoutSeconds=self.timeout_seconds, wireApi=self.wire_api,
                    providerAuth=self.provider_auth, providerRequestBody=self.provider_request_body)


def load_compaction_profile(profile, profile_path, *, require_secret=True):
    """Resolve a single explicit profile reference; never import tools or recurse."""
    reference = profile.get('compaction_profile')
    if reference is None:
        return None, {}
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError('compaction_profile must be a profile path')
    path = Path(reference)
    if not path.is_absolute():
        path = Path(profile_path).resolve().parent / path
    data = json.loads(path.read_text(encoding='utf-8'))
    if 'compaction_profile' in data:
        raise ValueError('recursive compaction_profile is not supported')
    if 'api_key' in data:
        raise ValueError('use api_key_file or api_key_env for compaction credentials')
    config = CompactionConfig(**{name: data[name] for name in CompactionConfig.__dataclass_fields__ if name in data})
    if not require_secret:
        return config, {}
    if data.get('api_key_file'):
        keypath = Path(data['api_key_file'])
        if not keypath.is_absolute():
            keypath = path.parent / keypath
        key = keypath.read_text().strip()
    else:
        key = os.environ.get(data.get('api_key_env', 'LLM_API_KEY'), '').strip()
    if not key:
        raise ValueError('compaction model credential is not configured')
    return config, {COMPACTION_SECRET: key}


def pin_provider_configuration(root, profile, compaction):
    """Public effective settings, also inherited by checkpoints; never store secrets."""
    from ldm_tts.engine.run_store import atomic_json_write
    record = dict(main={k: profile.get(k, default) for k, default in (
        ('model', None), ('base_url', None), ('wire_api', 'responses'), ('provider_auth', 'bearer'),
        ('thinking', 'off'), ('max_output_tokens', None), ('provider_request_body', {}))},
        compaction=compaction.to_dict() if compaction else None)
    path = Path(root)/'provider-configuration.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != record:
        raise ValueError('provider configuration changed on resume; start a new session')
    atomic_json_write(path, record)


def freeze_compaction_reference(profile, original_path, directory):
    """Copy the effective summary profile next to the checkpointed main profile."""
    from dataclasses import asdict
    from ldm_tts.engine.run_store import atomic_json_write
    config, _ = load_compaction_profile(profile, original_path, require_secret=False)
    if config is None:
        return profile
    reference = Path(profile['compaction_profile'])
    if not reference.is_absolute():
        reference = Path(original_path).resolve().parent/reference
    data = json.loads(reference.read_text(encoding='utf-8'))
    frozen = asdict(config)
    if data.get('api_key_file'):
        keypath = Path(data['api_key_file'])
        frozen['api_key_file'] = str((reference.parent/keypath).resolve() if not keypath.is_absolute() else keypath)
    else:
        frozen['api_key_env'] = data.get('api_key_env', 'LLM_API_KEY')
    atomic_json_write(Path(directory)/'compaction-profile.json', frozen)
    return dict(profile, compaction_profile='compaction-profile.json')
