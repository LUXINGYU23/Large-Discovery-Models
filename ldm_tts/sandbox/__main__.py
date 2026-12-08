"""CLI entry point for sandbox maintenance commands (e.g. reaping abandoned sandboxes)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from .config import _build_raw_provider, load_runtime_config
from .ledger import reap


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ldm_tts.sandbox",
        description="Manage LDM sandbox lifecycles.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    reap_parser = subparsers.add_parser("reap", help="Reap abandoned sandboxes recorded in a ledger.")
    reap_parser.add_argument("--ledger", type=Path, help="Path to sandbox_ledger.jsonl.")
    reap_parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to runtime YAML or JSON configuration file.",
    )
    reap_parser.add_argument(
        "--all-hosts",
        action="store_true",
        help="Also reap entries recorded by other hosts/containers.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "reap":
        cfg = load_runtime_config(args.config)
        ledger_path = args.ledger
        if ledger_path is None:
            if not cfg.sandbox.ledger:
                parser.error("--ledger is required when sandbox.ledger is not configured")
            if "{" in cfg.sandbox.ledger or "}" in cfg.sandbox.ledger:
                parser.error("--ledger is required when sandbox.ledger contains unexpanded placeholders")
            ledger_path = Path(cfg.sandbox.ledger)
        providers = {name: _build_raw_provider(name, cfg) for name in cfg.sandbox.providers}
        reaped = reap(ledger_path, providers, all_hosts=args.all_hosts)
        print(json.dumps({"reaped": reaped, "count": len(reaped)}))
        return 0
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
