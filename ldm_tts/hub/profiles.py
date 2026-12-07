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
    PiGuestRuntime(**data['guest_runtime'])
    for key,default in [('max_provider_calls',32),('max_output_tokens',4096),('wall_time_seconds',2700),('turn_seconds',600),('candidates_per_branch',2)]:
        data.setdefault(key,default)
        if type(data[key]) is not int or data[key]<1:
            raise ValueError(f'profile {key} must be a positive integer')
    if data.get('max_calls_per_turn') is not None and (type(data['max_calls_per_turn']) is not int or data['max_calls_per_turn']<1):
        raise ValueError('max_calls_per_turn must be a positive integer')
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
