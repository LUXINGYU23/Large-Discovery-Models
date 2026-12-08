"""Shared runner interface for the AlphaBench T3 campaign."""

import argparse
import json
import os
from pathlib import Path

from ldm_tts.contracts import (AcquisitionSpec, CandidateDomainSpec, LDMTaskSpec, ObjectiveSpec,
    ProposalSearchSpec, ReservoirExpansionSpec, ReservoirSpec, ResponseSpaceSpec, SurrogateSpaceSpec)
from ldm_tts.harness.runtime import (
    RUNTIME_CONFIG_ENV,
    YAML_SANDBOX_ENV,
    HarnessRuntime,
    add_runtime_cli_args,
)
from tasks.alphabench.core.protocol import LDM_METHODS, METHODS, PROFILES, T3Protocol
from tasks.alphabench.core.selection import FactorEncoder, FactorSelector
from tasks.alphabench.core.workflow import run

DEFAULT_SIDECAR_IMAGE = "ldm-pi-t3:local"


def _active_runtime_config_source(args) -> Path | str | None:
    cli_source = getattr(args, "harness_runtime_config", None)
    if cli_source is not None:
        if isinstance(cli_source, str):
            return cli_source.strip() or None
        return cli_source
    for key in (YAML_SANDBOX_ENV, RUNTIME_CONFIG_ENV):
        raw = (os.environ.get(key) or "").strip()
        if raw:
            return raw
    return None


def _config_specifies_sidecar_image(args) -> bool:
    source = _active_runtime_config_source(args)
    if source is None:
        return False
    if isinstance(source, str):
        stripped = source.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError:
                return False
            return isinstance(data, dict) and isinstance(data.get("sidecar"), dict) and data["sidecar"].get("image") is not None
        path = Path(stripped).expanduser()
    else:
        path = Path(source).expanduser()
    if not path.is_file():
        return False
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix == ".json":
        data = json.loads(text)
    elif suffix in {".yaml", ".yml"}:
        import yaml

        data = yaml.safe_load(text)
    else:
        return False
    return isinstance(data, dict) and isinstance(data.get("sidecar"), dict) and data["sidecar"].get("image") is not None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Complete AlphaBench T3 task")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--protocol-profile", choices=PROFILES)
    parser.add_argument("--backend", choices=("qlib", "assay"))
    parser.add_argument("--market")
    parser.add_argument("--init-mode", choices=("cold", "alpha158", "file", "import_pool"))
    for name in ("iterations", "evaluations", "batch-size", "sessions", "candidates-per-session", "random-seed"):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--resume-run", type=Path)
    for name in ("seed-file", "import-pool", "initialization-bundle", "upstream-root", "data-manifest", "protocol-file"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--oracle-url")
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument("--harness-sidecar-image", default=None)
    parser.add_argument("--harness-research-strategy-config", type=Path)
    parser.add_argument("--harness-surrogate-query", action="store_true")
    add_runtime_cli_args(parser)
    args = parser.parse_args(argv)
    if args.harness_sidecar_image is None:
        try:
            runtime = HarnessRuntime.from_args(args)
        except ValueError as exc:
            parser.error(str(exc))
        if _config_specifies_sidecar_image(args):
            args.harness_sidecar_image = runtime.config.sidecar.image
        else:
            args.harness_sidecar_image = DEFAULT_SIDECAR_IMAGE
    return args


def resolve_protocol(args):
    overrides = {key: getattr(args, key) for key in ("method", "backend", "market", "init_mode", "evaluations",
        "batch_size", "sessions", "candidates_per_session", "random_seed") if getattr(args, key) is not None}
    if args.harness_research_strategy_config:
        overrides["research_strategy_config"] = json.loads(args.harness_research_strategy_config.read_text(encoding="utf-8"))
    if args.iterations is not None:
        overrides["rounds"] = args.iterations
    if args.protocol_profile is not None:
        overrides["profile"] = args.protocol_profile
    if args.harness_surrogate_query:
        overrides["harness_surrogate_query"] = True
        if not args.protocol_file:
            overrides["budgets"] = {**T3Protocol().budgets, "surrogate_queries": 400}
    if args.protocol_file:
        payload = json.loads(args.protocol_file.read_text(encoding="utf-8"))
        if any(payload.get(key) != value for key, value in overrides.items()):
            raise ValueError("CLI overrides differ from the frozen protocol file")
        return T3Protocol(**payload)
    return T3Protocol(**overrides)


def describe_ldm_task(args):
    protocol = resolve_protocol(args)
    objective = ("mock_" if args.mock else "") + protocol.objective
    guided = protocol.method in LDM_METHODS
    native = protocol.method.startswith("alphabench_")
    return LDMTaskSpec(task="alphabench",
        candidate_domain=CandidateDomainSpec("factor_expression", "symbolic", None,
            "Full pinned T3 Qlib/Assay expressions; safe canonical AST identity"),
        objectives=(ObjectiveSpec(objective, "maximize", "Signed search-period cross-sectional daily correlation"),),
        response_spaces=(ResponseSpaceSpec("factors", "json", "Named expressions in a generated array" if native else "Named expressions in a candidates array"),),
        acquisition=FactorSelector(objective).describe() if guided else AcquisitionSpec(
            protocol.method if native else "reservoir_order", (objective,), "maximize",
            "Official native chain/tree/population decisions" if native else "Accepted response order"),
        reservoir=ReservoirSpec("factor_reservoir", (ReservoirExpansionSpec("factor_proposal", "emit_candidate", "factors", True,
            "Generate and repair complete causal factor expressions"),), "Static grammar followed by metered backend checks", "SHA256(grammar,dialect,canonical expression)"),
        surrogate=FactorEncoder().describe() if guided else SurrogateSpaceSpec("none", "No surrogate", "none"),
        proposal_search=ProposalSearchSpec(protocol.method), metadata={"mock": args.mock, "protocol_digest": protocol.identity,
            "execution": "native_reference" if native else "shared_campaign"})


def main(argv=None):
    args = parse_args(argv)
    protocol = resolve_protocol(args)
    spec = describe_ldm_task(args)
    if args.dry_run:
        report = {"task": "alphabench", "protocol": protocol.to_dict(), "ldm_task_spec": spec.to_dict()}
        if protocol.profile != "ldm_matched_v1":
            from tasks.alphabench.core.native_reference import prepare_native
            if not protocol.method.startswith("alphabench_"):
                raise ValueError("source profiles require the actual native algorithm entry")
            report["source_entry"] = prepare_native(protocol, args.upstream_root)
        print(json.dumps(report, indent=2))
        return 0
    return run(args, protocol, spec)


if __name__ == "__main__":
    raise SystemExit(main())
