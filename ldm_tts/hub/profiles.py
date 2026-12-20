"""Administrator-installed runtime profiles, never executable browser input."""
import json
import os
import re
import subprocess
from pathlib import Path

from ldm_tts.harness.pi_guest import PiGuestRuntime


def read_profile(directory, name, *, preflight=False):
    if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',name):
        raise ValueError('choose an installed runtime profile')
    path = Path(directory)/'profiles'/f'{name}.json'
    if not path.is_file():
        raise ValueError('runtime profile is not installed on Hub')
    data=json.loads(path.read_text(encoding='utf-8'))
    for key in ('base_url','model','sidecar_image','task_description','target','cache_root'):
        if not isinstance(data.get(key),str) or not data[key].strip():
            raise ValueError(f'profile requires {key}')
    if data.get('wire_api', 'responses') not in {'responses', 'chat_completions'}:
        raise ValueError('unsupported profile wire_api')
    if data.get('provider_auth', 'bearer') not in {'bearer', 'google_api_key'}:
        raise ValueError('unsupported profile provider_auth')
    options = data.get('provider_request_body', {})
    if not isinstance(options, dict) or set(options) & {'model', 'messages', 'input', 'tools', 'stream', 'instructions'}:
        raise ValueError('provider_request_body cannot override protocol fields')
    PiGuestRuntime(**data['guest_runtime'])
    from ldm_tts.harness.compaction import load_compaction_profile
    load_compaction_profile(data, path, require_secret=preflight)
    from ldm_tts.harness.container import provider_network_options
    provider_network_options(data)
    for key,default in [('max_provider_calls',32),('max_output_tokens',4096),('wall_time_seconds',2700),('turn_seconds',600),('candidates_per_branch',2)]:
        data.setdefault(key,default)
        if type(data[key]) is not int or data[key]<1:
            raise ValueError(f'profile {key} must be a positive integer')
    if data.get('max_calls_per_turn') is not None and (type(data['max_calls_per_turn']) is not int or data['max_calls_per_turn']<1):
        raise ValueError('max_calls_per_turn must be a positive integer')
    budget = data.get("compute_screen_budget")
    if budget is not None and (type(budget) is not int or budget < 1):
        raise ValueError("compute_screen_budget must be a positive integer")
    if "screened_handoff" in data:
        from tasks.minibinder.feedback.contracts import validate_method_name
        handoff = data["screened_handoff"]
        if (budget is None or not isinstance(handoff, dict) or set(handoff) != {"directory", "methods"}
                or not isinstance(handoff["directory"], str) or not Path(handoff["directory"]).is_absolute()
                or not isinstance(handoff["methods"], list) or len(handoff["methods"]) != 3
                or len({validate_method_name(method) for method in handoff["methods"]}) != 3):
            raise ValueError("screened_handoff requires an absolute directory, three methods and a compute budget")
    if data.get('api_key'):
        raise ValueError('use api_key_env or api_key_file, not inline credentials')
    if preflight:
        credential(data)
        metadata=Path(data['cache_root'])/'task-builds/minibinder'/data['guest_runtime']['recipe_sha256']/'build.json'
        if not metadata.is_file():
            raise ValueError('minibinder guest is not built in the configured cache')
        installed=json.loads(metadata.read_text())
        if installed.get('taskId')!='minibinder' or installed.get('imageRef')!=data['guest_runtime']['image_ref']:
            raise ValueError('guest metadata does not match the runtime profile')
        subprocess.run(['docker','image','inspect',data['sidecar_image']],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=20)
        if not Path('/dev/kvm').exists():
            raise ValueError('Pi isolation requires /dev/kvm on the LDM device')
    return data


def credential(profile):
    value=Path(profile['api_key_file']).read_text().strip() if profile.get('api_key_file') else os.environ.get(profile.get('api_key_env','LLM_API_KEY'),'').strip()
    if not value:
        raise ValueError('model credential is not configured on the LDM device')
    return value


def list_profiles(hub):
    items=[]
    for path in sorted((hub.data_dir/'profiles').glob('*.json')):
        try:
            p=read_profile(hub.data_dir,path.stem)
            items.append({'id':path.stem,'model':p['model'],'target':p['target'],'description':p.get('description',path.stem)})
        except (ValueError,KeyError,OSError):
            items.append({'id':path.stem,'error':'invalid runtime profile'})
    return items
