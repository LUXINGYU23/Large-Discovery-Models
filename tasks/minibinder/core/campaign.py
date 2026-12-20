"""Scheduled minibinder campaign on the shared streaming controller."""

from __future__ import annotations

import json
import os
import random
import time
from collections import Counter
from contextlib import ExitStack, nullcontext
from dataclasses import asdict
from threading import Event

from ldm_tts.async_runtime import CampaignConfig, Controller, ESClient, FixedProposer, PacingDecision, RuntimeOptions
from ldm_tts.async_runtime.wire import digest
from ldm_tts.async_runtime.es_client import UrllibTransport
from ldm_tts.engine.run_store import atomic_json_write

from tasks.minibinder.core.lab_service import TOKEN_VAR, endpoints, serve
from tasks.minibinder.core.protocol import AMINO_ACIDS, MOLAR, AssayCodec, make_candidate
from tasks.minibinder.core.schedule import AFFINITY, Schedule


def candidate_panel(args, schedule=None):
    schedule = schedule or Schedule.load(args.schedule, args.per_round, wet=args.backend == "wet")
    modeled = args.model_config is not None or args.mock_agent is not None or getattr(args, "handoff_dir", None) is not None
    if args.candidates:
        rows = json.loads(args.candidates.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError("candidate panel must be a JSON array")
    elif getattr(args,'llm_agent',None):
        rows=[]
    elif args.backend != "wet":
        rng = random.Random(args.seed)
        rows = []
        for number, (_, quota) in enumerate(schedule.rounds, 1):
            for _ in range(quota * (2 if modeled else 1)):
                length = 40 + len(rows) % 61
                rows.append({"round": number, "sequence": "".join(rng.choices(sorted(AMINO_ACIDS), k=length))})
    else:
        raise ValueError("wet campaigns require an explicit candidate panel")
    candidates = []
    for index, item in enumerate(rows, 1):
        if not isinstance(item, dict) or not {"sequence", "round"} <= item.keys() or \
                item.keys() - {"candidate_id", "sequence", "round", "conditions", "repeat_id"}:
            raise ValueError(f"invalid candidate panel row {index}")
        number = item["round"]
        candidates.append(make_candidate(item.get("candidate_id", f"candidate-{index:03}"),
                                         item["sequence"], args.target_construct, number,
                                         assay=schedule.assay(number), conditions=item.get("conditions"),
                                         repeat_id=item.get("repeat_id")))
    counts = Counter(c.payload["round"] for c in candidates)
    for number, (_, quota) in enumerate(schedule.rounds, 1):
        if getattr(args,'llm_agent',None):
            continue
        if counts[number] < quota or (not modeled and counts[number] != quota):
            requirement = "at least" if modeled else "exactly"
            raise ValueError(f"round {number} panel requires {requirement} {quota} candidates")
    for attribute in ("candidate_id", "canonical_key"):
        if len({getattr(c, attribute) for c in candidates}) != len(candidates):
            raise ValueError(f"duplicate {attribute} in the candidate panel")
    return tuple(sorted(candidates, key=lambda c: c.payload["round"]))


class AssayRounds:
    name = "fixed_assay_rounds"
    version = "1"

    def __init__(self, schedule, *, round_panel_path=None, handoff=None):
        self.schedule = schedule
        self.round_panel_path = round_panel_path
        self.handoff = handoff

    def decide(self, view):
        if view.outstanding and view.budget.upper in self.schedule.boundaries:
            return PacingDecision("wait", "awaiting_round_settlement")
        if self.round_panel_path is not None:
            next_round = self.schedule.next_round(view.budget.upper)
            if next_round <= len(self.schedule.rounds) and not self.round_panel_path(next_round).is_file():
                return PacingDecision("wait", "awaiting_next_round_panel")
        if self.handoff is not None:
            next_round = self.schedule.next_round(view.budget.upper)
            if next_round <= len(self.schedule.rounds) and not self.handoff.ready(view, next_round):
                return PacingDecision("wait", "awaiting_method_shortlists")
        return PacingDecision("dispatch")


class AssayPanel(FixedProposer):
    def __init__(self, candidates, schedule):
        super().__init__(candidates, name="minibinder_fixed_panel")
        self.schedule = schedule

    def propose(self, view):
        round_number = self.schedule.next_round(view.budget.upper)
        return tuple(candidate for candidate in self.candidates if candidate.payload["round"] == round_number)


class RoundDirPanel:
    name = "minibinder_round_dir_panel"
    version = "1"

    def __init__(self, directory, panel_method, target_construct, schedule):
        self.directory = directory.resolve()
        self.panel_method = panel_method
        self.target_construct = target_construct
        self.schedule = schedule
        self._cache = {}

    def panel_path(self, round_number):
        return self.directory / f"round-{round_number}" / f"{self.panel_method}.json"

    def _load_round(self, round_number):
        if round_number in self._cache:
            return self._cache[round_number]
        path = self.panel_path(round_number)
        if not path.is_file():
            return ()
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError(f"{path} must contain a JSON array")
        assay, quota = self.schedule.rounds[round_number - 1]
        candidates = []
        for index, item in enumerate(rows, 1):
            if not isinstance(item, dict) or not {"sequence", "round"} <= item.keys() or \
                    item.keys() - {"candidate_id", "sequence", "round", "conditions", "repeat_id"}:
                raise ValueError(f"invalid round-{round_number} row {index}")
            if item["round"] != round_number:
                raise ValueError(f"{path} row {index} has round {item['round']} != {round_number}")
            candidates.append(make_candidate(
                item.get("candidate_id", f"r{round_number}-candidate-{index:03}"),
                item["sequence"], self.target_construct, round_number, assay=assay,
                conditions=item.get("conditions"), repeat_id=item.get("repeat_id"),
            ))
        if len(candidates) != quota:
            raise ValueError(f"{path} requires exactly {quota} candidates; got {len(candidates)}")
        for attr in ("candidate_id", "canonical_key"):
            if len({getattr(c, attr) for c in candidates}) != len(candidates):
                raise ValueError(f"duplicate {attr} in {path}")
        result = tuple(candidates)
        self._cache[round_number] = result
        return result

    def propose(self, view):
        round_number = self.schedule.next_round(view.budget.upper)
        if round_number > len(self.schedule.rounds):
            return ()
        return self._load_round(round_number)


def run(args, task_spec):
    real_agent=getattr(args,'llm_agent',None)
    if real_agent and (not args.hub_url or not args.agent_profile or args.mock_agent):
        raise ValueError('real Agent requires Hub and an installed runtime profile, without mock-agent')
    if real_agent=='pure' and args.model_config:
        raise ValueError('Pure Agent does not use GP selection')
    hub_url = getattr(args, "hub_url", None)
    screen_budget = getattr(args, "compute_screen_budget", None)
    handoff_dir = getattr(args, "handoff_dir", None)
    handoff_methods = getattr(args, "handoff_methods", None)
    if screen_budget is not None and (not hub_url or screen_budget <= 0):
        raise ValueError("--compute-screen-budget requires Hub and a positive number")
    if bool(handoff_dir) != bool(handoff_methods) or (handoff_dir and screen_budget is None):
        raise ValueError("screened handoff requires --handoff-dir, --handoff-methods and --compute-screen-budget")
    if args.dashboard_port is not None:
        raise ValueError("The live dashboard is independent: start python -m ldm_tts.hub serve")
    if hub_url and (args.fast_provider or args.embedded):
        raise ValueError("Hub owns providers and services; configure them on Hub instead")
    if args.backend == "wet" and args.target_construct == "mock-target-v1":
        raise ValueError("wet campaigns require an explicit target construct")
    if args.mock_agent and args.backend != "mock" and not hub_url:
        raise ValueError("the scripted agent requires the mock callback service")
    if args.mock_agent == "pure" and (args.fast_acquisition or args.model_config):
        raise ValueError("the pure agent submits its shortlist directly")
    fast_policy = args.fast_acquisition or ("positivity" if screen_budget and args.model_config else
                                            "kg" if args.mock_agent == "ldm" else None)
    if fast_policy and args.model_config is None:
        raise ValueError("scheduled acquisition requires --model-config")
    schedule = Schedule.load(args.schedule, args.per_round, wet=args.backend == "wet")
    from tasks.minibinder.session_adapter import initialize, branch, metadata, inherited_observations, capture
    checkpoints = initialize(args, 'minibinder_pure') if real_agent else None
    lineage = branch(args.out_dir)
    if lineage.get('completed_rounds', 0) >= len(schedule.rounds):
        atomic_json_write(args.out_dir/'hub-status.json', {
            'state':'completed', 'updated_at':time.time(), 'reason':'all rounds inherited; no new requests'})
        return 0
    if lineage:
        schedule = Schedule(schedule.rounds, sum(q for _, q in schedule.rounds[:lineage['completed_rounds']]))
    search_plan = getattr(args, "compute_search_plan", None)
    if search_plan:
        from tasks.minibinder.core.compute_search import read_search_plan

        if real_agent != 'pure' or not screen_budget or handoff_dir:
            raise ValueError("compute search requires a standalone Pure Harness with simulated assays and a compute budget")
        search_plan = read_search_plan(search_plan, schedule)
        if screen_budget != max(row["batches"] * row["size"] for row in search_plan):
            raise ValueError("compute-screen-budget must match the largest search phase")
        args.search_plan = search_plan
    if handoff_dir and screen_budget < max(quota for _, quota in schedule.rounds):
        raise ValueError("screened handoff compute budget must cover each assay quota")
    if screen_budget and getattr(args, "simulation_wait_seconds", None) is None:
        args.simulation_wait_seconds = max(300, screen_budget * 200)
    round_dir = args.candidates.resolve() if args.candidates and args.candidates.is_dir() else None
    panel_method = None
    if round_dir is not None:
        if args.model_config is not None or args.mock_agent is not None or handoff_dir is not None:
            raise ValueError("per-round --candidates directories are for externally reconciled fixed panels")
        if not args.panel_method:
            raise ValueError("per-round --candidates directories require --panel-method")
        from tasks.minibinder.feedback.contracts import validate_method_name

        panel_method = validate_method_name(args.panel_method, "panel_method")
        first_panel = round_dir / "round-1" / f"{panel_method}.json"
        if not first_panel.is_file():
            raise ValueError(f"round panel directory {round_dir} must contain {first_panel.relative_to(round_dir)}")
        panel = ()
        extra = {"backend": args.backend, "target_construct": args.target_construct,
                 "panel_mode": "round_dir", "panel_method": panel_method, "per_round": args.per_round}
    else:
        if getattr(args, "panel_method", None):
            raise ValueError("--panel-method requires a per-round --candidates directory")
        panel = candidate_panel(args, schedule)
        extra = {"backend": args.backend, "target_construct": args.target_construct,
                 "panel_digest": digest([c.to_dict() for c in panel]), "per_round": args.per_round}
    if args.schedule:
        extra["schedule"] = schedule.to_json()
    if screen_budget is not None:
        extra["compute_screen_budget"] = screen_budget
    if search_plan:
        extra["compute_search_plan"] = search_plan
    if handoff_dir:
        extra["handoff"] = {"directory": str(handoff_dir.resolve()), "methods": sorted(handoff_methods)}
    selector = None
    if args.features and not args.model_config:
        raise ValueError("--features requires --model-config")
    if args.model_config or args.fast_acquisition or args.mock_agent == 'ldm' or real_agent == 'ldm':
        raise ValueError("Laplace/Agent+GP online selection is retired; use sequence_bo or Pure Agent")
    if fast_policy:
        extra["fast_acquisition"] = fast_policy
    if args.fast_config and not args.fast_provider:
        raise ValueError("--fast-config requires --fast-provider")
    if args.fast_provider and not args.model_config and not args.mock_agent:
        raise ValueError("--fast-provider requires --model-config or --mock-agent")
    fast_provider = None
    if args.fast_provider:
        from tasks.minibinder.feedback.contracts import load_factory

        factory = load_factory(args.fast_provider)
        fast_cfg = json.loads(args.fast_config.read_text(encoding="utf-8")) if args.fast_config else {}
        if not isinstance(fast_cfg, dict):
            raise ValueError("--fast-config must contain a JSON object")
        fast_evaluate, fast_config_id = factory(fast_cfg)
        fast_provider = (fast_evaluate, fast_config_id)
        extra["simulation_config"] = fast_config_id
    elif args.mock_agent and not hub_url:
        from tasks.minibinder.simulation.world import MockOracle

        oracle = MockOracle(args.seed, args.mock_scenario)
        fast_provider = (oracle.fast_score, oracle.version)
        extra["simulation_config"] = oracle.version
    if args.mock_agent:
        extra["mock_agent"] = args.mock_agent
    if real_agent:
        extra['llm_agent']=real_agent
        extra['agent_profile_digest']=digest(json.loads(args.agent_profile.read_text()))
        from tasks.minibinder.bo.settings import hit_objective, DEFAULT_HIT_KD_NM
        extra.update(hit_objective(getattr(args,'bo_hit_kd_nm',DEFAULT_HIT_KD_NM)))
    from tasks.minibinder.compute_protocol import protocol, AFFINITY as COMPUTE_AFFINITY, PROTOCOLS
    if protocol(args) == COMPUTE_AFFINITY:
        extra.update(compute_score_protocol=COMPUTE_AFFINITY,
                     compute_protocol_version=PROTOCOLS[COMPUTE_AFFINITY]['version'], compute_unit='pKd')
    config = CampaignConfig(
        args.campaign_id, budget=schedule.boundaries[-1], concurrency=max(quota for _, quota in schedule.rounds),
        seed=args.seed, extra=extra,
    )
    if args.dry_run:
        print(json.dumps({"task": task_spec.to_dict(), "config": config.to_json()}, indent=2))
        return 0
    directory = args.out_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    hub_client = None
    if hub_url:
        from ldm_tts.hub.client import HubClient
        from tasks.minibinder.hub_adapter import requirements
        hub_client = HubClient(hub_url, reconnect_seconds=30)
        if search_plan:
            routes = hub_client.request("GET", "/api/v1/routes")
            allowed = {row["evaluation"]: row for row in routes["routes"]
                       if row["target"] == args.target_construct}
            synthetic = (args.target_construct.startswith("synthetic-search-")
                         and allowed.get("compute.score", {}).get("provider") == "mock.compute"
                         and all(allowed.get(assay, {}).get("provider") == "mock.lab" for assay, _ in schedule.rounds))
            score = allowed.get("compute.score", {})
            structural = score.get("provider") == "local.ipsae" and all(
                allowed.get(assay, {}).get("provider") == "mock.prodigy"
                and allowed[assay]["config"].get("require_cached_structure")
                and allowed[assay]["config"]["fingerprint"] == score["config"]["fingerprint"]
                for assay, _ in schedule.rounds
            )
            if not routes["mock_enabled"] or not (synthetic or structural):
                raise ValueError("compute search requires explicit synthetic routes or ipSAE with private PRODIGY assays")
            args.require_scored_search = structural
        extra.update(protein_design_backends=getattr(args,'protein_design_backends',[]),
                     protein_design_budget=getattr(args,'protein_design_budget',0),
                     compute_ceiling=getattr(args,'compute_ceiling',100000), **metadata(directory))
        from tasks.minibinder.compute_protocol import protocol, AFFINITY as COMPUTE_AFFINITY, check_route, PROTOCOLS
        if protocol(args) == COMPUTE_AFFINITY:
            routes = hub_client.request('GET', '/api/v1/routes')['routes']
            score_routes = [r for r in routes if r['evaluation'] == 'compute.score' and r['target'] == args.target_construct]
            if len(score_routes) != 1:
                raise ValueError('ESMFold2 + PRODIGY requires one named compute.score route')
            check_route(args, score_routes[0])
            extra.update(compute_score_protocol=COMPUTE_AFFINITY,
                         compute_protocol_version=PROTOCOLS[COMPUTE_AFFINITY]['version'], compute_unit='pKd')
        hub_client.request("POST", "/api/v1/sessions/register", {"id": args.campaign_id,
            "method": getattr(args, "method", "external"), "run_dir": str(directory), "config": extra,
            "requirements": requirements(args.target_construct, schedule, compute=bool(args.mock_agent or real_agent or screen_budget))})
        context = nullcontext({"es_url": hub_url, "backend": args.backend})
    else:
        context = serve(directory, args.backend) if args.embedded else nullcontext(endpoints(directory))
    dashboard = nullcontext()
    with ExitStack() as stack:
        urls = stack.enter_context(context)
        if urls["backend"] != args.backend:
            raise ValueError("the service backend does not match the campaign")
        agent = None
        simulation = None
        handoff = None
        round_panel = RoundDirPanel(round_dir, panel_method, args.target_construct, schedule) if round_dir is not None else None
        proposer = round_panel if round_panel is not None else AssayPanel(panel, schedule)
        if fast_provider is not None or (hub_url and (args.mock_agent or real_agent or screen_budget)):
            if hub_url:
                from ldm_tts.hub.client import SimulationTools
                simulation = stack.enter_context(SimulationTools(directory / "hub-tools.json", client=hub_client,
                    session_id=args.campaign_id, target=args.target_construct, schedule=schedule,
                    allow_shortlist=args.mock_agent == "pure" or real_agent=='pure', allow_backups=bool(handoff_dir)))
            else:
                from tasks.minibinder.feedback.fast_cache import SimulationTools
                fast_evaluate, fast_config_id = fast_provider
                simulation = stack.enter_context(SimulationTools(
                    directory / "simulation.sqlite3", target=args.target_construct,
                    schedule=schedule, config_id=fast_config_id,
                    evaluate=fast_evaluate, allow_shortlist=args.mock_agent == "pure",
                ))
            if real_agent:
                from tasks.minibinder.core.real_agent import RealAgentPanel
                if search_plan:
                    simulation.register([{"candidate_id": c.candidate_id, "sequence": c.payload["sequence"],
                                          "round": c.payload["round"]} for c in panel])
                agent=RealAgentPanel(args,simulation,directory,selector)
                agent.checkpoints = checkpoints
                stack.callback(agent.close)
                proposer=agent
            elif args.mock_agent:
                from tasks.minibinder.simulation.agent import MockAgentPanel
                if hub_url:
                    client = simulation.dispatch
                else:
                    from tasks.minibinder.core.simulation_bridge import simulation_socket
                    from tasks.minibinder.simulation.agent import scripted_tool_client
                    socket = stack.enter_context(simulation_socket(simulation))
                    client = stack.enter_context(scripted_tool_client(socket, args.mock_agent))
                agent = MockAgentPanel(panel, simulation, directory, args.seed, args.mock_agent, selector, client,
                                       simulation_wait_seconds=getattr(args, "simulation_wait_seconds", 300))
                proposer = agent
            elif screen_budget:
                simulation.register([{"candidate_id": c.candidate_id, "sequence": c.payload["sequence"],
                                      "round": c.payload["round"]} for c in panel])

                def score_round(number):
                    frozen = simulation.frozen(number)
                    if frozen is None:
                        unique = {}
                        for row in simulation.catalog(number):
                            unique.setdefault(row["sequence"], row["candidate_id"])
                        ids = list(unique.values())[:screen_budget]
                        if ids:
                            jobs = [row["job_id"] for row in simulation.submit(ids)["jobs"]]
                            deadline = time.monotonic() + args.simulation_wait_seconds
                            while any(row["status"] == "pending" for row in simulation.status(jobs)["jobs"]):
                                if time.monotonic() >= deadline:
                                    raise TimeoutError("compute queue still pending; resume to reuse requests")
                                time.sleep(0.1)
                        frozen = simulation.freeze(number)
                    return simulation.training_scores(number) if hub_url else frozen["scores"]

        if handoff_dir:
            from tasks.minibinder.core.screening import ScreenedHandoff

            def rank_handoff(candidates, number):
                assay = schedule.assay(number)
                scores = score_round(number) if agent is None else simulation.training_scores(number)
                diagnostics = {"round": number, "assay": assay, "compute_observations": len(scores),
                               "scoring_snapshot": simulation.frozen(number),
                               "assay_options": {c.candidate_id: {k: c.payload[k] for k in ("conditions", "repeat_id")
                                                                    if k in c.payload} for c in candidates}}
                return [{k: c.payload[k] for k in ("candidate_id", "sequence", "round")} for c in candidates], diagnostics

            approved = RoundDirPanel(handoff_dir / "approved", args.method, args.target_construct, schedule)
            handoff = ScreenedHandoff(handoff_dir, args.method, handoff_methods, args.target_construct,
                                     schedule, screen_budget, proposer.propose, rank_handoff, approved)
            proposer = handoff
        with Controller(
            directory / "controller.sqlite3", config,
            codec=AssayCodec(), client=ESClient(urls["es_url"],
                token=hub_client.token if hub_client else os.environ.get(TOKEN_VAR), timeout=3,
                transport=UrllibTransport(ca_file=os.environ.get("LDM_HUB_CA_FILE")) if hub_client else None),
            proposer=proposer,
            pacing=AssayRounds(schedule, round_panel_path=round_panel.panel_path if round_panel is not None else None,
                               handoff=handoff),
            selector=None if handoff else selector,
            options=RuntimeOptions(poll_interval=0.1, long_poll_seconds=0, anti_entropy_interval=3),
        ) as controller, dashboard:
            if agent is not None:
                prefix = inherited_observations(directory)
                agent.history = lambda: prefix + controller.observations()
            if screen_budget is not None:
                from tasks.minibinder.core.screening import frozen_round_history

                def round_history(number):
                    return frozen_round_history(directory, controller.observations, number)

                if agent is not None:
                    agent.round_history = round_history
            atomic_json_write(directory / "ldm_task_spec.json", task_spec.to_dict())
            deadline = None if args.wait_seconds is None else time.monotonic() + args.wait_seconds
            protection = directory / 'runtime-protection.json'
            if real_agent and args.wait_seconds is not None:
                if not protection.exists():
                    atomic_json_write(protection, {'deadline':time.time()+args.wait_seconds})
                deadline = time.monotonic() + max(0, json.loads(protection.read_text())['deadline']-time.time())
            next_heartbeat = 0
            while not controller.finished:
                if hub_url and (directory / "hub-stop.json").is_file():
                    atomic_json_write(directory / "hub-status.json", {"state": "stopped", "updated_at": time.time()})
                    return 0
                if deadline is not None and time.monotonic() >= deadline:
                    atomic_json_write(directory / 'hub-status.json', {
                        'state':'needs_recovery', 'reason':'total runtime protection exhausted',
                        'updated_at':time.time()})
                    return 0
                try:
                    progressed = controller.step()
                except (RuntimeError, TimeoutError) as exc:
                    if agent is None or not ((directory/'llm-budget-exhausted.json').exists()
                            or getattr(getattr(agent, 'budget', None), 'expired', False)):
                        raise
                    atomic_json_write(directory / 'hub-status.json', {
                        'state':'needs_recovery', 'reason':str(exc), 'updated_at':time.time()})
                    return 0
                view = controller.view()
                if checkpoints and controller.finished:
                    capture(checkpoints, len(schedule.rounds), 'feedback_ingested', observations=agent.history())
                if hub_url and time.monotonic() >= next_heartbeat:
                    atomic_json_write(directory / "hub-status.json", {"state": "running", "updated_at": time.time(),
                        "round": min(len(schedule.rounds), schedule.next_round(view.budget.consumed)),
                        "budget": view.budget.to_dict(),
                        "pending": view.outstanding, "pid": os.getpid()})
                    next_heartbeat = time.monotonic()+2
                if agent is not None:
                    agent.while_waiting(view)
                if view.paused:
                    raise RuntimeError(f"campaign paused: {', '.join(view.paused)}")
                if deadline is not None and time.monotonic() >= deadline and not controller.finished:
                    raise TimeoutError("campaign remains pending; resume with the same arguments")
                if not progressed:
                    time.sleep(0.1)
            view = controller.view()
            observations = controller.observations()
            summary = {
                "campaign_id": config.campaign_id, "source": args.backend,
                "budget": view.budget.to_dict(), "pending": view.outstanding, "observations": len(observations),
                "valid_measurements": sum(
                    obs.evaluation.metadata.get("receipt", {}).get("outcome") == "valid" for obs in observations
                ),
                "stop_reason": view.stop_reason,
            }
            if simulation is not None:
                summary["simulation_accounting"] = simulation.accounting()
            atomic_json_write(directory / "summary.json", summary)
            if hub_url:
                atomic_json_write(directory / "hub-status.json", {"state": "completed", "updated_at": time.time(),
                                                                "observations": len(observations)})
            print(json.dumps(summary), flush=True)
            if len(observations) != config.budget:
                raise RuntimeError("campaign ended before all planned assay receipts were ingested")
    return 0


def round_summary(schedule, observations):
    summaries = []
    affinity_seen = 0
    for number, (assay, quota) in enumerate(schedule.rounds, 1):
        receipts = [obs.evaluation.metadata.get("receipt", {}) for obs in observations
                    if obs.candidate.payload["round"] == number]
        measurements = [receipt["measurement"] for receipt in receipts if receipt.get("outcome") == "valid"]
        valid = len(measurements)
        summary = {"round": number, "assay": assay, "quota": quota, "observations": len(receipts), "valid": valid}
        if assay == AFFINITY:
            exact = [kd["value"] * MOLAR[kd["unit"]] for item in measurements
                     if (kd := item["kd"])["relation"] == "eq"]
            summary.update(prior_valid_affinity=affinity_seen, affinity_cold_start=affinity_seen == 0,
                           exact_affinity=len(exact), censored_affinity=valid - len(exact),
                           best_exact_kd_molar=min(exact, default=None))
            affinity_seen += valid
        else:
            summary["binding_detected"] = sum(item["binding_detected"] for item in measurements)
        summaries.append(summary)
    return summaries
