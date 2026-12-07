"""Standalone CLI for WP03 oracle worker and CRO 96-well reconciliation/export/import."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from pathlib import Path
from threading import Event

from .client import LabClientError, resolve_lab_url
from .contracts import SLOTS, TOKEN_VAR, OracleConfig, load_factory
from .cro import load_manifest_prior, publish_reconciled_panels
from .oracle import OraclePermanentError, OracleWorker


def add_subcommands(sub) -> None:
    oracle_cmd = sub.add_parser("run-oracle")
    oracle_src = oracle_cmd.add_mutually_exclusive_group(required=True)
    oracle_src.add_argument("--run-dir", type=Path)
    oracle_src.add_argument("--lab-url")
    oracle_cmd.add_argument("--campaign-id", required=True)
    oracle_cmd.add_argument("--provider", required=True, help="private WP02 oracle factory in MODULE:FACTORY format")
    oracle_cmd.add_argument("--oracle-config", required=True, type=Path)
    oracle_cmd.add_argument("--state-dir", type=Path, help="private 0700 directory for worker lock and WP02 score cache")
    oracle_cmd.add_argument("--poll-interval", type=float, default=0.1)
    oracle_cmd.add_argument("--once", action="store_true")

    reconcile_cro = sub.add_parser("reconcile-cro")
    reconcile_cro.add_argument("--round", dest="round_number", required=True, type=int)
    reconcile_cro.add_argument("--panel", nargs=2, action="append", required=True, metavar=("METHOD", "SHORTLIST_JSON"))
    reconcile_cro.add_argument("--prior-manifest", action="append", type=Path, default=[])
    reconcile_cro.add_argument("--out-dir", required=True, type=Path)

    export_cro = sub.add_parser("export-cro")
    export_cro.add_argument("--hub-url", default=os.environ.get("LDM_HUB_URL", "http://127.0.0.1:52400"))
    export_cro.add_argument("--batch-id", "--plate-id", dest="batch_id", required=True)
    export_cro.add_argument("--experiment-id", action="append", required=True)
    export_cro.add_argument("--out-dir", type=Path)
    export_cro.add_argument("--dedup", action=argparse.BooleanOptionalAction, default=True)
    export_cro.add_argument("--plate96", action="store_true")
    export_cro.add_argument("--preview", action="store_true")

    import_cro = sub.add_parser("import-cro")
    import_cro.add_argument("--hub-url", default=os.environ.get("LDM_HUB_URL", "http://127.0.0.1:52400"))
    import_cro.add_argument("--batch-id", required=True)
    import_cro.add_argument("--column-map", type=Path)
    import_cro.add_argument("--report-ref", default="CRO import")
    mode = import_cro.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--commit", action="store_true")
    import_cro.add_argument("file", type=Path)


def dispatch(args) -> int | None:
    if args.command == "run-oracle":
        lab_url = resolve_lab_url(args.lab_url or args.run_dir)
        config = OracleConfig.load(args.oracle_config)
        reference_score = load_factory(args.provider)(config.provider_config)
        stopped = Event()
        signal.signal(signal.SIGTERM, lambda _signal, _frame: stopped.set())
        worker = OracleWorker(
            lab_url, args.campaign_id,
            reference_score=reference_score, config=config,
            token=os.environ.get(TOKEN_VAR), poll_interval=args.poll_interval,
            state_dir=args.state_dir, provider_id=args.provider,
        )
        try:
            stats = worker.run(stopped, once=args.once)
        except KeyboardInterrupt:
            stats = dict(worker.stats)
        except (OraclePermanentError, LabClientError, ValueError) as exc:
            err = {"error": str(exc), "stats": dict(worker.stats)}
            if isinstance(exc, OraclePermanentError) and exc.experiment_id:
                err["experiment_id"] = exc.experiment_id
            print(json.dumps(err, ensure_ascii=False), file=sys.stderr, flush=True)
            return 1
        print(json.dumps(stats), flush=True)
        return 0

    if args.command == "reconcile-cro":
        method_panels = {}
        for method, path in args.panel:
            if method in method_panels:
                raise ValueError(f"duplicate --panel method: {method}")
            method_panels[method] = json.loads(Path(path).read_text(encoding="utf-8"))
        prior_seqs: set[str] = set()
        prior_ids: dict[str, set[str]] = {}
        for mpath in args.prior_manifest:
            m_seqs, m_ids = load_manifest_prior(mpath)
            prior_seqs.update(m_seqs)
            for method, cids in m_ids.items():
                prior_ids.setdefault(method, set()).update(cids)
        summary = publish_reconciled_panels(
            round_number=args.round_number, method_panels=method_panels,
            out_dir=args.out_dir, prior_sequences=prior_seqs,
            prior_candidate_ids=prior_ids,
            expected_methods=3, quota=SLOTS,
        )
        print(json.dumps(summary, ensure_ascii=False))
        return 0

    if args.command == "export-cro":
        from ldm_tts.hub.__main__ import main as hub_main
        argv = ["--url", args.hub_url, "export", "--batch-id", args.batch_id,
                "--dedup" if args.dedup else "--no-dedup"]
        for eid in args.experiment_id:
            argv += ["--experiment-id", eid]
        if args.out_dir:
            argv += ["--out-dir", str(args.out_dir)]
        if args.plate96:
            argv += ["--plate96"]
        if args.preview:
            argv += ["--preview"]
        return hub_main(argv)

    if args.command == "import-cro":
        from ldm_tts.hub.__main__ import main as hub_main
        argv = ["--url", args.hub_url, "import", str(args.file), "--batch-id", args.batch_id,
                "--report-ref", args.report_ref, "--check-only" if args.check_only else "--commit"]
        if args.column_map:
            argv += ["--column-map", str(args.column_map)]
        return hub_main(argv)

    return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    add_subcommands(sub)
    args = parser.parse_args(argv)
    return dispatch(args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
