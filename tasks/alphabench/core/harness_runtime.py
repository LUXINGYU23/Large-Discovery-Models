"""Bind the AlphaBench research tools and persistent Pi sessions to a campaign."""

import hashlib
import os
import tempfile
from dataclasses import replace
from pathlib import Path
from contextlib import ExitStack

from ldm_tts.contracts.evaluation import EvaluationPaused
from ldm_tts.harness import HarnessError

from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.harness import (HarnessClient, HarnessLimits, HarnessMcpServer, HarnessMcpValue,
    HarnessNetworkPolicy, HarnessProfile, HarnessRuntime, DockerPolicyExecutor, PolicyResearchController,
    canonical_sha256, directory_sha256, file_sha256, policy_submission_contract)
from ldm_tts.harness.container import resolve_container_user
from ldm_tts.harness.pi import PiHarnessConfig, load_pi_guest_runtime, policy_mcp_server
from ldm_tts.harness.research_runtime import ResearchCoordinator, main_research_profile, research_contract
from ldm_tts.harness.research_strategy import load_research_strategy
from .harness import HarnessExpander, submission_contract
from .harness_tools import HarnessToolService


RESOURCE_ROOT = Path(__file__).resolve().parents[1] / "resources" / "harness"
TOOL_NAMES = ("get_contract", "validate_expression", "check_expression", "get_history", "get_observation")


def runtime_root():
    return Path(os.environ.get("ALPHABENCH_RUNTIME_ROOT") or tempfile.gettempdir()).expanduser().resolve()


def build_harness(protocol, gateway, collection, *, api_key, sidecar_image, harness_runtime=None):
    harness_runtime = harness_runtime or HarnessRuntime.from_args(None)
    runtime = gateway.runtime
    artifact_root = runtime.run_dir / "harness"
    artifact_root.mkdir(parents=True, exist_ok=True)
    query = protocol.harness_surrogate_query
    use_process = harness_runtime.transport.kind == "process"
    stable_socket_id = (
        hashlib.sha256(str(runtime.run_dir.resolve()).encode("utf-8")).hexdigest()[:16]
        if use_process
        else None
    )
    tools = HarnessToolService(
        protocol,
        gateway,
        runtime_root() / "sockets",
        surrogate_query=query,
        stable_socket_id=stable_socket_id,
    )
    try:
        names = TOOL_NAMES + (("query_surrogate",) if query else ())
        source = RESOURCE_ROOT / "tools" / "t3-mcp.mjs"
        fields = {"server_id": "t3", "transport": "stdio", "tools": names,
            "command": "node", "args": ("/app/t3-mcp.mjs", "stdio"),
            "script_sha256": file_sha256(source), "socket": "/t3-host/host.sock"}
        mcp = HarnessMcpServer(server_id="t3", transport="stdio", tools=names,
            config_sha256=canonical_sha256(fields), command="node", args=fields["args"],
            env=(("LDM_T3_HOST_SOCKET", HarnessMcpValue(value=fields["socket"])),))
        profile_source = RESOURCE_ROOT / "profiles" / "research" / "AGENTS.md"
        count = 1 if protocol.method == "harness" else protocol.sessions
        variant = "direct" if protocol.method == "harness" else "gp_query" if query else "no_query"
        profiles = tuple(HarnessProfile(
            f"{variant}_{index:02d}", Path("/resources/profiles/research/AGENTS.md"),
            agents_sha256=file_sha256(profile_source)) for index in range(count))
        budgets = {f"mcp__t3__{name}": limit for name, limit in (
            ("get_contract", 5), ("validate_expression", 100), ("check_expression", 30),
            ("get_history", 40), ("get_observation", 40), ("query_surrogate", 50)) if name in names}
        budgets.update({"web_search": 0, "web_fetch": 0})
        config = PiHarnessConfig(artifact_root=Path("/artifacts"), profiles=profiles,
            campaign_id=runtime.run_id, task_id="alphabench",
            case_id=f"{protocol.backend}:{protocol.market}:{variant}", seed=protocol.random_seed,
            submission_contract=submission_contract(max(protocol.batch_size, protocol.candidates_per_session)),
            limits=HarnessLimits(wall_time_seconds=1800, tool_call_budgets=budgets),
            base_url=protocol.endpoint.removesuffix("/responses"), model=protocol.model,
            thinking=protocol.reasoning_effort,
            guest_runtime=load_pi_guest_runtime("alphabench", RESOURCE_ROOT / "image"),
            mcp_servers=(mcp,), context7_enabled=False,
            network_policy=HarnessNetworkPolicy(allowed_hosts=("offline.invalid",)),
            force_first_tool_call=False,
            provider_request_body={"reasoning": {"effort": protocol.reasoning_effort}, "store": False})
        socket_mount = (
            (tools.socket_path, "/t3-host/host.sock", False)
            if use_process
            else (tools.socket_dir, "/t3-host", False)
        )

        def create(root, *, profiles=profiles, contract=config.submission_contract, sources=None):
            root.mkdir(parents=True, exist_ok=True)
            return harness_runtime.build_client(
                task_id="alphabench",
                artifact_root=root,
                config=replace(config, profiles=profiles, submission_contract=contract, fork_sources=sources or {}),
                api_key=api_key,
                mounts=((RESOURCE_ROOT, "/resources", True), (source, "/app/t3-mcp.mjs", True), socket_mount),
                response_timeout_seconds=protocol.request_timeout + 1800,
                cache_root=runtime_root() / "cache",
                sidecar_image=sidecar_image,
                client_cls=HarnessClient,
            )

        client = create(artifact_root)
        expander = HarnessExpander(client, protocol, gateway, artifact_root, tools=tools, collection=collection)
        strategy = load_research_strategy(protocol.research_strategy_config)
        if strategy.requires_main:
            def record_main_usage(turn, usage):
                accounting = expander.meter.reconcile(turn.profile_id, turn.turn_id, usage)
                gateway.host.call(lambda: atomic_json_write(
                    artifact_root / "main/usage" / f"{turn.turn_id}.json",
                    {"turn_id": turn.turn_id, "sidecar_usage": usage, **accounting}))

            main_root = artifact_root / "main"
            expander.coordinator = ResearchCoordinator(artifact_root, strategy, profiles,
                lambda: create(
                    main_root,
                    profiles=main_research_profile(
                        main_root,
                        profiles[0],
                        container_root=harness_runtime.transport.sidecar_path(main_root, "/artifacts"),
                    ),
                    contract=research_contract(),
                ),
                before_main=lambda turn: expander.meter.reserve_main(turn.turn_id),
                after_main=record_main_usage,
                provider_authorizer=expander.meter.authorize)
            expander.branch_client = lambda root, sources: create(root, sources=sources)
        return client, tools, expander
    except BaseException:
        tools.close()
        raise


def build_policy_harness(protocol, gateway, adapter, meter, *, api_key, sidecar_image, harness_runtime=None):
    harness_runtime = harness_runtime or HarnessRuntime.from_args(None)
    artifact_root = gateway.runtime.run_dir / "policy_harness"
    artifact_root.mkdir(parents=True, exist_ok=True)
    profile_source = RESOURCE_ROOT / "profiles" / "policy_architect" / "AGENTS.md"
    skill_source = RESOURCE_ROOT / "skills" / "compile-ldm-policy"
    profile = HarnessProfile("policy_architect", Path("/resources/profiles/policy_architect/AGENTS.md"),
        skill_dirs=(Path("/resources/skills/compile-ldm-policy"),),
        agents_sha256=file_sha256(profile_source),
        skill_dir_sha256=(directory_sha256(skill_source),))
    budgets = {"mcp__ldm_policy__inspect_policy_contract": 10,
        "mcp__ldm_policy__validate_policy_draft": 20,
        "read": 40, "write": 20, "bash": 20,
        "web_search": 0, "web_fetch": 0}
    config = PiHarnessConfig(artifact_root=Path("/artifacts"), profiles=(profile,),
        campaign_id=gateway.runtime.run_id, task_id="alphabench",
        case_id=f"{protocol.backend}:{protocol.market}:compiled_policy", seed=protocol.random_seed,
        submission_contract=policy_submission_contract(),
        limits=HarnessLimits(wall_time_seconds=1800, tool_call_budgets=budgets),
        base_url=protocol.endpoint.removesuffix("/responses"), model=protocol.model,
        thinking=protocol.reasoning_effort,
        guest_runtime=load_pi_guest_runtime("alphabench", RESOURCE_ROOT / "image"),
        mcp_servers=(policy_mcp_server(draft_execution_enabled=False),), context7_enabled=False,
        network_policy=HarnessNetworkPolicy(allowed_hosts=("offline.invalid",)),
        force_first_tool_call=False,
        provider_request_body={"reasoning": {"effort": protocol.reasoning_effort}, "store": False})
    client = harness_runtime.build_client(
        task_id="alphabench",
        artifact_root=artifact_root,
        config=config,
        api_key=api_key,
        mounts=((RESOURCE_ROOT, "/resources", True),),
        response_timeout_seconds=protocol.request_timeout + 1800,
        cache_root=runtime_root() / "cache",
        sidecar_image=sidecar_image,
        client_cls=HarnessClient,
    )

    def authorize(request):
        try:
            return meter.authorize(request)
        except ValueError as exc:
            raise EvaluationPaused("policy provider authorization identity mismatch", status="paused_provider") from exc

    effective_docker_host = harness_runtime.config.sidecar.docker_host
    effective_container_user = resolve_container_user(
        harness_runtime.config.sidecar.container_user,
        effective_docker_host,
    )
    executor = harness_runtime.build_policy_executor(
        task_id="alphabench",
        image=sidecar_image,
        docker_host=effective_docker_host,
        container_user=effective_container_user,
        ledger_root=artifact_root,
        docker_executor_cls=DockerPolicyExecutor,
    )
    controller = PolicyResearchController(client=client, adapter=adapter,
        executor=executor,
        root=artifact_root, account=None, recovery_budget=lambda: 3600.0,
        provider_authorizer=authorize)
    return client, controller


def open_proposals(protocol, gateway, collection, *, api_key, sidecar_image, stack: ExitStack, harness_runtime=None):
    client, tools, expander = build_harness(protocol, gateway, collection,
        api_key=api_key, sidecar_image=sidecar_image, harness_runtime=harness_runtime)
    stack.callback(tools.close)
    stack.callback(client.close)
    try:
        if expander.coordinator is None:
            client.start()
    except HarnessError as exc:
        raise EvaluationPaused("Harness startup failed: " + str(exc), status="paused_harness") from exc
    return expander


def open_policy(protocol, gateway, selector, meter, *, api_key, sidecar_image, stack: ExitStack, harness_runtime=None):
    client, controller = build_policy_harness(protocol, gateway, selector.adapter, meter,
        api_key=api_key, sidecar_image=sidecar_image, harness_runtime=harness_runtime)
    stack.callback(client.close)
    try:
        client.start()
    except HarnessError as exc:
        raise EvaluationPaused("policy Harness startup failed: " + str(exc), status="paused_policy") from exc
    selector.bind(controller, meter, gateway)
