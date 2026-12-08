"""Task resources, role contracts and Pi client assembly."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path

from ldm_tts.harness.research_runtime import ResearchCoordinator, main_research_profile, research_contract
from tasks.synthonbench.core.search import COMPILED_POLICY_METHOD
from tasks.synthonbench.core.optimization_policy import SynthonOptimizationPolicyAdapter
from tasks.synthonbench.core.policy_features import SynthonPolicyFeatureEncoder

from ldm_tts.engine.run_store import CampaignRuntime
from ldm_tts.harness import (
    HarnessClient, HarnessLimits, HarnessNetworkPolicy, DockerPolicyExecutor, PolicyResearchController,
    HarnessRuntime, parse_tool_call_budgets, policy_submission_contract,
)
from ldm_tts.harness.container import resolve_container_user
from ldm_tts.harness.pi import PiHarnessConfig
from ldm_tts.harness.protocol import file_sha256
from ldm_tts.harness.ucb_diagnostics import DIAGNOSTICS_PATH
from tasks.synthonbench.core.constants import FORBIDDEN_QUERY_PATTERNS, TASK_ID
from tasks.synthonbench.core.harness import (
    direct_harness_profile, harness_guest_runtime,
    harness_profiles, harness_submission_contract, harness_tool_extensions,
    write_harness_space_catalog,
)
from tasks.synthonbench.core.optimization_policy import policy_harness_profile
from tasks.synthonbench.core.research import MEASURED_HISTORY_FILE, write_measured_history
from tasks.synthonbench.core.search import PARALLEL_HARNESS_METHODS

TASK_ROOT = Path(__file__).resolve().parents[1]


def create_client(
    args, runtime: CampaignRuntime, provider, benchmark, mcp, *, policy: bool = False,
    artifact_root=None, profiles=None, contract=None, fork_sources=None,
) -> HarnessClient:
    runtime_cfg = HarnessRuntime.from_args(args)
    artifact_root = Path(artifact_root or runtime.run_dir / ("policy_harness" if policy else "harness")).resolve()
    harness_resources = (TASK_ROOT / "resources" / "harness").resolve()
    artifact_root.mkdir(parents=True, exist_ok=True)
    write_harness_space_catalog(
        benchmark.task.space,
        benchmark.task.allowed_reactions,
        artifact_root / "synthon_space.json",
        reactions_path=(
            benchmark.data_dir / "spaces" / "reactions.tsv"
            if benchmark.data_dir is not None
            else None
        ),
    )
    mounts = [(harness_resources, "/resources", True)]
    history_root = (
        runtime.run_dir / "harness" / MEASURED_HISTORY_FILE
    ).parent.resolve()
    if policy:
        mounts.append((DIAGNOSTICS_PATH, "/task_runtime/ucb_diagnostics.py", True))
        mounts.append((history_root, "/measured_history", True))
        mounts.extend(
            (
                ((TASK_ROOT / "README.md").resolve(), "/public/task_README.md", True),
                (
                    (TASK_ROOT / "resources" / "README.md").resolve(),
                    "/public/resources_README.md",
                    True,
                ),
                (
                    (TASK_ROOT / "resources" / "upstream_contract.json").resolve(),
                    "/public/upstream_contract.json",
                    True,
                ),
                (
                    (TASK_ROOT / "resources" / "verification_record.json").resolve(),
                    "/public/verification_record.json",
                    True,
                ),
            )
        )
        profiles = policy_harness_profile()
        submission_contract = policy_submission_contract(
            args.policy_max_submission_attempts
        )
        mcp_servers = (
            *mcp.servers,
            runtime_cfg.transport.policy_mcp_server(
                artifact_root,
                diagnostics_host_path=DIAGNOSTICS_PATH,
                diagnostics_container_path="/task_runtime/ucb_diagnostics.py",
                diagnostics_sha256=file_sha256(DIAGNOSTICS_PATH),
            ),
        )
        history_path = "/measured_history/observations.json"
    else:
        if not (artifact_root / MEASURED_HISTORY_FILE).exists():
            write_measured_history(artifact_root, (), benchmark.task.space)
        profiles = profiles or proposal_profiles(args)
        submission_contract = contract or harness_submission_contract(
            candidates_per_profile(args)
        )
        mcp_servers = mcp.servers
        history_path = "/artifacts/measured_history/observations.json"
    config = PiHarnessConfig(
        artifact_root=Path("/artifacts"),
        base_url=provider.base_url,
        model=provider.model,
        profiles=profiles,
        fork_sources=fork_sources or {},
        campaign_id=runtime.run_id,
        task_id=TASK_ID,
        case_id=f"{args.oracle_kind}:{args.scale}:{args.target}"
        + (":optimization_policy" if policy else ""),
        seed=args.campaign_index,
        submission_contract=submission_contract,
        guest_runtime=harness_guest_runtime(),
        tool_extensions=harness_tool_extensions(),
        mcp_servers=mcp_servers,
        thinking=args.harness_thinking,
        limits=HarnessLimits(
            wall_time_seconds=args.harness_wall_time_seconds,
            tool_call_budgets=parse_tool_call_budgets(
                args.policy_tool_budget if policy else args.harness_tool_budget,
                excluded_tools=(submission_contract.tool_name,),
            ),
        ),
        network_policy=HarnessNetworkPolicy(
            forbidden_query_patterns=FORBIDDEN_QUERY_PATTERNS
        ),
        context7_enabled=args.harness_context7,
    )
    return runtime_cfg.build_client(
        task_id=TASK_ID,
        artifact_root=artifact_root,
        config=config,
        api_key=provider.api_key,
        mounts=tuple(mounts),
        environment={
            "LDM_SYNTHON_SPACE_CATALOG": "/artifacts/synthon_space.json",
            "LDM_SYNTHONBENCH_HISTORY": history_path,
        },
        named_secrets=mcp.named_secrets,
        response_timeout_seconds=args.harness_response_timeout,
        cache_root=args.harness_cache_dir,
        sidecar_image=args.harness_sidecar_image,
        docker_host=args.harness_docker_host or "",
        container_user=args.harness_container_user,
        client_cls=HarnessClient,
    )


def proposal_profiles(args):
    if args.search_method in PARALLEL_HARNESS_METHODS:
        return harness_profiles()
    if args.search_method == "harness":
        return direct_harness_profile()
    return ()


def candidates_per_profile(args) -> int:
    if args.search_method in PARALLEL_HARNESS_METHODS:
        return args.harness_candidates_per_session
    if args.search_method == "harness":
        return args.evaluations_per_round
    return 0


def open_proposals(args, runtime, provider, benchmark, mcp, *, stack: ExitStack):
    runtime_cfg = HarnessRuntime.from_args(args)
    harness_client = create_client(args, runtime, provider, benchmark, mcp)
    stack.callback(harness_client.close)
    coordinator = branch_client = None
    if args._research_strategy.requires_main:
        root = runtime.run_dir / "harness"
        main_root = root / "main"
        def branch_client(branch_root, sources):
            return create_client(
                args,
                runtime,
                provider,
                benchmark,
                mcp,
                artifact_root=branch_root,
                fork_sources=sources,
            )
        coordinator = ResearchCoordinator(
            root, args._research_strategy, harness_client.config.profiles,
            lambda: create_client(
                args, runtime, provider, benchmark, mcp, artifact_root=main_root,
                profiles=main_research_profile(
                    main_root,
                    harness_client.config.profiles[0],
                    container_root=runtime_cfg.transport.sidecar_path(main_root, "/artifacts"),
                ),
                contract=research_contract(),
            ),
            account=runtime.consume_many,
        )
    else:
        harness_client.start()
    return harness_client, coordinator, branch_client


def open_policy(args, runtime, provider, benchmark, mcp, harness_client, *, stack: ExitStack):
    policy_controller = None
    policy_adapter = None
    if args.search_method == COMPILED_POLICY_METHOD:
        runtime_cfg = HarnessRuntime.from_args(args)
        policy_adapter = SynthonOptimizationPolicyAdapter(
            SynthonPolicyFeatureEncoder(
                benchmark.task.space,
                benchmark.task.allowed_reactions,
            ),
            target=benchmark.target,
            seed=args.campaign_index,
            acquisition_beta=args.acquisition_beta,
            gp_signal_std=args.gp_signal_std,
            gp_mean_std=args.gp_mean_std,
            gp_observation_noise_std=args.gp_observation_noise_std,
            gp_reaction_weight=args.gp_reaction_weight,
            fingerprint_bits=args.fingerprint_bits,
            gp_landmarks=args.gp_landmarks,
            gp_kernel_jitter=args.gp_kernel_jitter,
            default_alpha=args.alpha,
            default_eta=args.eta,
            enabled_capabilities=tuple(args.policy_capability),
            proposal_sampling={
                "session_count": len(harness_client.config.profiles),
                "candidates_per_session": candidates_per_profile(args),
                "within_session_repeats_allowed": False,
                "cross_session_agreement_allowed": True,
            },
        )
        policy_client = create_client(args, runtime, provider, benchmark, mcp, policy=True)
        stack.callback(policy_client.close)
        policy_client.start()
        policy_root = (runtime.run_dir / "policy_harness").resolve()
        effective_docker_host = (
            args.harness_docker_host or runtime_cfg.config.sidecar.docker_host
        )
        effective_container_user = resolve_container_user(
            args.harness_container_user
            if args.harness_container_user is not None
            else runtime_cfg.config.sidecar.container_user,
            effective_docker_host,
        )

        def _docker_policy_executor(image, docker_host, container_user, *rest):
            return DockerPolicyExecutor(
                image=image,
                docker_host=docker_host,
                container_user=container_user,
                **({"timeout_seconds": rest[0]} if rest else {}),
            )

        policy_controller = PolicyResearchController(
            client=policy_client,
            adapter=policy_adapter,
            executor=runtime_cfg.build_policy_executor(
                task_id=TASK_ID,
                image=args.harness_sidecar_image,
                docker_host=effective_docker_host,
                container_user=effective_container_user,
                ledger_root=policy_root,
                docker_executor_cls=_docker_policy_executor,
            ),
            root=policy_root,
            account=runtime.consume_many,
            recovery_budget=lambda: 2.0 * args.harness_wall_time_seconds,
        )
    return policy_controller, policy_adapter
