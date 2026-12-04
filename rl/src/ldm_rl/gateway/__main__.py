"""Run the recording gateway from a deployment configuration."""

import argparse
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
    web.run_app(create_app(providers, deploy['data_root'], deploy['gateway']['state_dir'],
                           deploy['gateway']['url'], storage), host=host.strip('[]'),
                port=int(port), access_log=None)


if __name__ == '__main__':
    main()
