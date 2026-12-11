import argparse
from pathlib import Path

import yaml
from aiohttp import web

from .server import APIS, create_app

parser = argparse.ArgumentParser(description="Scripted or replay protocol-native upstream")
parser.add_argument("--api", choices=APIS, required=True)
parser.add_argument("--listen", required=True, help="HOST:PORT")
source = parser.add_mutually_exclusive_group(required=True)
source.add_argument("--script", type=Path)
source.add_argument("--replay-dir", type=Path)
parser.add_argument("--record-dir", type=Path)
parser.add_argument("--faults", type=Path, help="YAML fault configuration")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
script = yaml.safe_load(args.script.read_text()) if args.script else None
faults = yaml.safe_load(args.faults.read_text()) if args.faults else None
host, port = args.listen.rsplit(":", 1)
web.run_app(create_app(args.api, script, record_dir=args.record_dir, replay_dir=args.replay_dir,
                       faults=faults, seed=args.seed), host=host, port=int(port))
