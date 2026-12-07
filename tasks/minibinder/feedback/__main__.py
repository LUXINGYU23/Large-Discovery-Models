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
from .cro import export_cro_plate, import_cro_results, load_manifest_prior, publish_reconciled_panels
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
    export_cro.add_argument("--round", dest="round_number", required=True, type=int)
    export_cro.add_argument("--plate-id", required=True)
    export_cro.add_argument("--campaign", nargs=3, action="append", required=True,
                            metavar=("METHOD", "CAMPAIGN_ID", "RUN_DIR_OR_URL"))
    export_cro.add_argument("--out-dir", required=True, type=Path)
    export_cro.add_argument("--prior-manifest", action="append", type=Path, default=[])

    import_cro = sub.add_parser("import-cro")
    import_cro.add_argument("--manifest", required=True, type=Path)
    import_cro.add_argument("--campaign", nargs=3, action="append", required=True,
                            metavar=("METHOD", "CAMPAIGN_ID", "RUN_DIR_OR_URL"))
    import_cro.add_argument("--column-map", required=True, type=Path)
    import_cro.add_argument("--report-ref", required=True)
    import_cro.add_argument("--audit-out", type=Path, help="optional path to write durable JSON import audit report")
    import_cro.add_argument("--check-only", action="store_true")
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
        summary = export_cro_plate(
            round_number=args.round_number, plate_id=args.plate_id,
            campaigns=args.campaign, out_dir=args.out_dir,
            expected_campaigns=3, per_campaign=SLOTS, prior_manifests=tuple(args.prior_manifest),
            require_wet=True,
        )
        print(json.dumps(summary, ensure_ascii=False))
        return 0

    if args.command == "import-cro":
        rows, has_error = import_cro_results(
            manifest_path=args.manifest, campaigns=args.campaign,
            column_map_path=args.column_map, report_ref=args.report_ref,
            csv_path=args.file, check_only=args.check_only,
            audit_out=args.audit_out, require_wet=True,
        )
        for row in rows:
            print(json.dumps(row, ensure_ascii=False))
        return int(has_error)

    return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    add_subcommands(sub)
    args = parser.parse_args(argv)
    return dispatch(args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
