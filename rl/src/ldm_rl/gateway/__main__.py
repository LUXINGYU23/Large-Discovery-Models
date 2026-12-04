"""Run the recording gateway from a deployment configuration."""

import argparse
from pathlib import Path

from aiohttp import web


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deploy', type=Path, required=True)
    args = parser.parse_args()
    from ldm_rl.providers.config import load_deploy, load_providers
    from ldm_rl.storage import LocalStorage, S3Storage
    from .server import create_app

    deploy = load_deploy(args.deploy)
    providers = load_providers(Path(deploy['providers']))
    storage_config = dict(deploy['storage'])
    backend = storage_config.pop('backend')
    storage = LocalStorage(Path(deploy['data_root'])) if backend == 'local' else S3Storage(**storage_config)
    host, port = deploy['gateway']['listen'].rsplit(':', 1)
    web.run_app(create_app(providers, deploy['data_root'], deploy['gateway']['state_dir'],
                           deploy['gateway']['url'], storage), host=host.strip('[]'),
                port=int(port), access_log=None)


if __name__ == '__main__':
    main()
