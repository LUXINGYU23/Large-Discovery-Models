"""Publish the gateway address after its listener is ready."""

import asyncio
import json
import os
import random
import subprocess
import time

from aiohttp import web

from ldm_rl._util import atomic_write


def expose(cli_bin, sandbox_id, port, *, attempts=4):
    for i in range(attempts):
        try:
            return json.loads(subprocess.run([cli_bin, "sandbox", "expose", sandbox_id, "--port", str(port)], check=True, capture_output=True, text=True).stdout)["data"]["public_url"]
        except (subprocess.CalledProcessError, ValueError, KeyError):
            if i == attempts - 1:
                raise
            time.sleep(min(5.0, 0.5 * (2 ** i)) * random.uniform(0.75, 1.25))
def publish_url(app, deploy, port, expose_callback=expose):
    cfg, adv = deploy["gateway"], deploy["gateway"].get("advertise") or {"mode": "static"}
    if (mode := adv.get("mode", "static")) not in ("static", "sandbox_expose") or (mode == "sandbox_expose" and not cfg.get("access_token_file")):
        raise ValueError("sandbox_expose requires an access token file" if mode == "sandbox_expose" else f"Unknown gateway advertise mode: {mode}")
    prov = deploy.get("sandbox", {}).get("providers", {}).get(adv.get("provider"), {})
    app["gateway"].url = (cfg["url"] if mode == "static" else expose_callback(adv.get("cli_bin") or prov.get("cli_bin") or "delta-cli", os.environ[adv.get("sandbox_id_env", "OPENSANDBOX_ID")], adv.get("port", port))).rstrip("/")
    cfg.get("url_file") and atomic_write(cfg["url_file"], app["gateway"].url + "\n")
async def serve(app, deploy, host, port, *, expose_callback=expose, ready=None):
    await (runner := web.AppRunner(app, access_log=None)).setup()
    try:
        await web.TCPSite(runner, host, port).start()
        await asyncio.to_thread(publish_url, app, deploy, port, expose_callback)
        await (ready.set() or asyncio.Event().wait() if ready is not None else asyncio.Event().wait())
    finally:
        await runner.cleanup()
