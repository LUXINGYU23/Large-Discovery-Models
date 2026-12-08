"""Run the recording gateway from a deployment configuration."""

import argparse
import asyncio
from pathlib import Path

from aiohttp import web


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deploy', type=Path, required=True)
    args = parser.parse_args()
    from ldm_rl.providers.config import load_deploy, load_providers

    from .server import create_app

    deploy = load_deploy(args.deploy)
    providers = load_providers(Path(deploy['providers']))
    storage_config = dict(deploy['storage'])
    backend = storage_config.pop('backend')
    if backend == 'local':
        try:
            from ldm_rl.storage import LocalStorage
        except ModuleNotFoundError as exc:
            if exc.name != 'ldm_rl.storage':
                raise
            # The local backend's put_tree is a no-op for this directory.
            storage = None
        else:
            storage = LocalStorage(Path(deploy['data_root']))
    elif backend == 's3':
        from ldm_rl.storage import S3Storage

        storage = S3Storage(**storage_config)
    else:
        raise ValueError(f'Unknown storage backend: {backend}')
    host, port = deploy['gateway']['listen'].rsplit(':', 1)
    config = deploy['gateway']
    mode = (config.get('advertise') or {}).get('mode', 'static')
    url = config['url'] if mode == 'static' else config.get('url') or config.get('local_url') or ''
    app = create_app(providers, deploy['data_root'], config['state_dir'], url, storage,
                     access_token_file=config.get('access_token_file'))
    if config.get('url_file') or mode != 'static':
        from .advertise import serve

        try:
            asyncio.run(serve(app, deploy, host.strip('[]'), int(port)))
        except KeyboardInterrupt:
            pass
    else:
        web.run_app(app, host=host.strip('[]'), port=int(port), access_log=None)


if __name__ == '__main__':
    main()
