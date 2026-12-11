"""Publish the gateway address after its listener is ready."""

import asyncio
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from aiohttp import web


def expose(cli_bin, sandbox_id, port, *, attempts=3):
    for attempt in range(attempts):
        try:
            result = subprocess.run(
                [cli_bin, 'sandbox', 'expose', sandbox_id, '--port', str(port)],
                check=True, capture_output=True, text=True,
            )
            return json.loads(result.stdout)['data']['public_url']
        except (subprocess.CalledProcessError, ValueError, KeyError):
            if attempt == attempts - 1:
                raise
            time.sleep(0.5 * (attempt + 1))


def publish_url(app, deploy, port, expose_callback=expose):
    config = deploy['gateway']
    advertise = config.get('advertise') or {'mode': 'static'}
    mode = advertise.get('mode', 'static')
    if mode == 'static':
        url = config['url']
    elif mode == 'sandbox_expose':
        if not config.get('access_token_file'):
            raise ValueError('sandbox_expose requires an access token file')
        provider = deploy.get('sandbox', {}).get('providers', {}).get(advertise.get('provider'), {})
        cli = advertise.get('cli_bin') or provider.get('cli_bin') or 'delta-cli'
        sandbox_id = os.environ[advertise.get('sandbox_id_env', 'OPENSANDBOX_ID')]
        url = expose_callback(cli, sandbox_id, advertise.get('port', port))
    else:
        raise ValueError(f'Unknown gateway advertise mode: {mode}')
    app['gateway'].url = url.rstrip('/')
    if config.get('url_file'):
        path = Path(config['url_file'])
        path.parent.mkdir(parents=True, exist_ok=True)
        name = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as f:
                name = f.name
                f.write(app['gateway'].url + '\n')
            os.replace(name, path)
        finally:
            if name and os.path.exists(name):
                os.unlink(name)


async def serve(app, deploy, host, port, *, expose_callback=expose, ready=None):
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    try:
        site = web.TCPSite(runner, host, port)
        await site.start()
        await asyncio.to_thread(publish_url, app, deploy, port, expose_callback)
        if ready is not None:
            ready.set()
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()
