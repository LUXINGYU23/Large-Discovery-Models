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
from ldm_tts.engine.run_store import atomic_json_write

from .lab_service import TOKEN_VAR, endpoints, serve
from .live_dashboard import serve_dashboard
from .protocol import AMINO_ACIDS, MOLAR, AssayCodec, make_candidate
from .schedule import AFFINITY, Schedule


def candidate_panel(args, schedule=None):
    schedule = schedule or Schedule.load(args.schedule, args.per_round, wet=args.backend == "wet")
    modeled = args.model_config is not None or args.mock_agent is not None
    if args.candidates:
        rows = json.loads(args.candidates.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError("candidate panel must be a JSON array")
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
                item.keys() - {"candidate_id", "sequence", "round"}:
            raise ValueError(f"invalid candidate panel row {index}")
        number = item["round"]
        candidates.append(make_candidate(item.get("candidate_id", f"candidate-{index:03}"),
                                         item["sequence"], args.target_construct, number,
                                         assay=schedule.assay(number)))
    counts = Counter(c.payload["round"] for c in candidates)
    for number, (_, quota) in enumerate(schedule.rounds, 1):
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

    def __init__(self, schedule):
        self.schedule = schedule

    def decide(self, view):
        if view.outstanding and view.budget.upper in self.schedule.boundaries:
            return PacingDecision("wait", "awaiting_round_settlement")
        return PacingDecision("dispatch")


class AssayPanel(FixedProposer):
    def __init__(self, candidates, schedule):
        super().__init__(candidates, name="minibinder_fixed_panel")
        self.schedule = schedule

    def propose(self, view):
        round_number = self.schedule.next_round(view.budget.upper)
        return tuple(candidate for candidate in self.candidates if candidate.payload["round"] == round_number)


def run(args, task_spec):
    if args.backend == "wet" and args.target_construct == "mock-target-v1":
        raise ValueError("wet campaigns require an explicit target construct")
    if args.mock_agent and args.backend != "mock":
        raise ValueError("the scripted agent requires the mock callback service")
    if args.mock_agent == "pure" and (args.fast_acquisition or args.model_config):
        raise ValueError("the pure agent submits its shortlist directly")
    fast_policy = args.fast_acquisition or ("kg" if args.mock_agent == "ldm" else None)
    if fast_policy and args.model_config is None:
        raise ValueError("scheduled acquisition requires --model-config")
    schedule = Schedule.load(args.schedule, args.per_round, wet=args.backend == "wet")
    panel = candidate_panel(args, schedule)
    extra = {"backend": args.backend, "target_construct": args.target_construct,
             "panel_digest": digest([c.to_dict() for c in panel]), "per_round": args.per_round}
    if args.schedule:
        extra["schedule"] = schedule.to_json()
    selector = None
    if args.features and not args.model_config:
        raise ValueError("--features requires --model-config")
    if args.model_config:
        from .features import load_features
        from .model_selection import ModelSelector, ModelSettings

        settings = ModelSettings.load(args.model_config)
        features, source = load_features(args.features, {c.payload["sequence"] for c in panel},
                                         fixture=args.backend != "wet" and not args.mock_agent and args.candidates is None)
        selector = ModelSelector(settings, features, panel, schedule=schedule, fast_policy=fast_policy)
        extra.update(model=asdict(settings), features_source=source,
                     features_digest=digest({key: asdict(value) for key, value in features.items()}))
    if fast_policy:
        extra["fast_acquisition"] = fast_policy
    if args.mock_agent:
        from ..repro.synthetic_mf.world import MockOracle

        oracle = MockOracle(args.seed, args.mock_scenario)
        extra.update(mock_agent=args.mock_agent, simulation_config=oracle.version)
    config = CampaignConfig(
        args.campaign_id, budget=schedule.boundaries[-1], concurrency=max(quota for _, quota in schedule.rounds),
        seed=args.seed, extra=extra,
    )
    if args.dry_run:
        print(json.dumps({"task": task_spec.to_dict(), "config": config.to_json()}, indent=2))
        return 0
    directory = args.out_dir.resolve()
    context = serve(directory, args.backend) if args.embedded else nullcontext(endpoints(directory))
    dashboard = serve_dashboard(args, directory) if args.dashboard_port is not None else nullcontext()
    with ExitStack() as stack:
        urls = stack.enter_context(context)
        if urls["backend"] != args.backend:
            raise ValueError("the service backend does not match the campaign")
        agent = None
        proposer = AssayPanel(panel, schedule)
        if args.mock_agent:
            from .simulation_bridge import simulation_socket
            from .simulation_tools import SimulationTools
            from ..repro.synthetic_mf.agent import MockAgentPanel, scripted_tool_client

            simulation = stack.enter_context(SimulationTools(directory / "simulation.sqlite3", target=args.target_construct,
                                                             schedule=schedule, config_id=oracle.version,
                                                             evaluate=oracle.compute, allow_shortlist=args.mock_agent == "pure"))
            socket = stack.enter_context(simulation_socket(simulation))
            client = stack.enter_context(scripted_tool_client(socket, args.mock_agent))
            agent = MockAgentPanel(panel, simulation, directory, args.seed, args.mock_agent, selector, client)
            proposer = agent
            if selector is not None:
                selector.score_snapshot = lambda number: simulation.frozen(number)["scores"]
        with Controller(
            directory / "controller.sqlite3", config,
            codec=AssayCodec(), client=ESClient(urls["es_url"], token=os.environ.get(TOKEN_VAR), timeout=3),
            proposer=proposer, pacing=AssayRounds(schedule), selector=selector,
            options=RuntimeOptions(poll_interval=0.1, long_poll_seconds=0, anti_entropy_interval=3),
        ) as controller, dashboard:
            if selector is not None:
                selector.history = controller.observations
            if agent is not None:
                agent.history = controller.observations
            atomic_json_write(directory / "ldm_task_spec.json", task_spec.to_dict())
            deadline = None if args.wait_seconds is None else time.monotonic() + args.wait_seconds
            while not controller.finished:
                progressed = controller.step()
                view = controller.view()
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
            if selector is not None:
                summary["model"] = selector.settings.model
                summary["kernel"] = selector.settings.kernel
                summary["rounds"] = round_summary(schedule, observations)
            atomic_json_write(directory / "summary.json", summary)
            print(json.dumps(summary), flush=True)
            if len(observations) != config.budget:
                raise RuntimeError("campaign ended before all planned assay receipts were ingested")
            if args.dashboard_port is not None:
                try:
                    Event().wait()
                except KeyboardInterrupt:
                    pass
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
