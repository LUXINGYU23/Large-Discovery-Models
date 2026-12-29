"""Run the recording gateway from a deployment configuration."""

import argparse
import asyncio
from pathlib import Path

from aiohttp import web

from ldm_rl._util import open_storage
from ldm_rl.providers import config as provider_config

from . import advertise
from .server import create_app


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deploy", type=Path, required=True)
    p.add_argument("--allow-unauthenticated", action="store_true", help="Testing only: allow running without gateway.access_token_file")
    args = p.parse_args()
    deploy = provider_config.load_deploy(args.deploy)
    cfg, (host, port), mode = deploy["gateway"], deploy["gateway"]["listen"].rsplit(":", 1), (deploy["gateway"].get("advertise") or {}).get("mode", "static")
    if not cfg.get("access_token_file") and not args.allow_unauthenticated:
        raise SystemExit("FATAL: gateway.access_token_file is required (pass --allow-unauthenticated only for isolated local tests)")
    app = create_app(provider_config.load_providers(Path(deploy["providers"])), deploy["data_root"], cfg["state_dir"], cfg["url"] if mode == "static" else cfg.get("url") or cfg.get("local_url") or "", open_storage(deploy["storage"], Path(deploy["data_root"])), access_token_file=cfg.get("access_token_file"))
    try:
        asyncio.run(advertise.serve(app, deploy, host.strip("[]"), int(port))) if (cfg.get("url_file") or mode != "static") else web.run_app(app, host=host.strip("[]"), port=int(port), access_log=None)
    except KeyboardInterrupt:
        pass
if __name__ == "__main__":
    main()
