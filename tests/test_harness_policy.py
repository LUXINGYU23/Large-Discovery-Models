from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ldm_tts.harness.pi import policy_mcp_server
from ldm_tts.harness.protocol import HarnessError, HarnessInfraError
from ldm_tts.harness import (
    PolicyCapabilityContract,
    PolicyResearchController,
    PolicyRoundInput,
    policy_submission_contract,
)
from ldm_tts.harness.policy_execution import (
    PolicyExecutionError,
    PolicyExecutionResult,
    PolicyInfraError,
    SandboxPolicyExecutor,
)
from ldm_tts.sandbox.base import SandboxSpec
from ldm_tts.sandbox.fake import FakeSandboxProvider
from ldm_tts.harness.policy_store import PolicyStore
from ldm_tts.harness.protocol import (
    HarnessSubmissionError,
    HarnessSubmissionRequest,
    HarnessSubmittedArtifact,
    HarnessTurnResult,
    file_sha256,
)


class FakeAdapter:
    def capability_contract(self) -> PolicyCapabilityContract:
        return PolicyCapabilityContract(
            task_id="fixture",
            api_version=1,
            enabled_capabilities=("prior_mean@1", "ldm_weights@1"),
            feature_names=("a", "b"),
            feature_groups={"all": (0, 2)},
            mean_clip=5.0,
            default_alpha=1.0,
            default_eta=2.0,
        )

    def with_feedback(self, round_input, records):
        self.feedback_records = records
        return round_input

    def validate_task_execution(self, execution, _round_input):
        if execution.stage == "invalid":
            return (HarnessSubmissionError(
                path="/outputs/prior_mean",
                code="task_validation_failed",
                message="fixture rejected this prior",
                hint="change the policy",
            ),)
        return ()


class FakeExecutor:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def execute(self, artifact_path, input_directory, output_directory):
        source = Path(artifact_path).read_text(encoding="utf-8")
        round_index = json.loads(
            (Path(input_directory) / "input.json").read_text(encoding="utf-8")
        )["round_index"]
        self.calls.append((source, round_index))
        if "CRASH" in source:
            raise PolicyExecutionError((HarnessSubmissionError(
                path="/artifact_path",
                code="runtime_exception",
                message="fixture runtime failure",
                hint="repair the artifact",
            ),))
        with np.load(Path(input_directory) / "arrays.npz", allow_pickle=False) as arrays:
            history_size = len(arrays["history_features"])
            query_size = len(arrays["query_features"])
            objective_shape = arrays["history_utilities"].shape[1:]
        stage = "invalid" if "INVALID" in source else f"round_{round_index}"
        return PolicyExecutionResult(
            history_prior_mean=np.full((history_size, *objective_shape), float(round_index)),
            query_prior_mean=np.full((query_size, *objective_shape), float(round_index)),
            stage=stage,
            alpha=0.5 + round_index,
            eta=1.0 + round_index,
            prior_clip_count=0,
        )


class FakeHarnessClient:
    def __init__(self, root: Path, scripted_turns) -> None:
        self.root = root
        self.scripted_turns = list(scripted_turns)
        self.calls = 0
        self.turns = []
        self.validation_errors: list[str] = []

    def run_turn(self, turns, *, submission_validator, provider_authorizer=None, recovery_timeout_seconds=0):
        self.recovery_timeout_seconds = recovery_timeout_seconds
        self.provider_authorizer = provider_authorizer
        turn = turns[0]
        self.turns.append(turn)
        attempts = self.scripted_turns[self.calls]
        self.calls += 1
        if isinstance(attempts, Exception):
            raise attempts
        final_request = None
        final_validation = None
        for attempt_index, (submission, source) in enumerate(attempts, start=1):
            artifacts = ()
            if submission.get("action") == "replace":
                snapshot = self.root / "snapshots" / f"{turn.round_index}-{attempt_index}.py"
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                snapshot.write_text(source, encoding="utf-8")
                artifacts = (HarnessSubmittedArtifact(
                    path_pointer="/artifact_path",
                    relative_path="optimization_policy.py",
                    snapshot_path=snapshot.relative_to(self.root).as_posix(),
                    sha256=file_sha256(snapshot),
                    size_bytes=snapshot.stat().st_size,
                ),)
            request = HarnessSubmissionRequest(
                profile_id=turn.profile_id,
                turn_id=turn.turn_id,
                attempt_index=attempt_index,
                submission=submission,
                artifacts=artifacts,
            )
            validation = submission_validator(request)
            final_request = request
            final_validation = validation
            if validation.decision == "accept":
                break
            self.validation_errors.extend(error.code for error in validation.errors)
        assert final_request is not None and final_validation is not None
        accepted = final_validation.decision == "accept"
        errors = () if accepted else final_validation.errors
        return (HarnessTurnResult(
            profile_id=turn.profile_id,
            session_id="session-1",
            turn_id=turn.turn_id,
            round_index=turn.round_index,
            history_from_seq=turn.history_from_seq,
            history_to_seq=turn.history_to_seq,
            history_digest=turn.history_digest,
            input_digest=turn.input_digest,
            replayed=False,
            submission_status="accepted" if accepted else "rejected",
            submission_id=f"submission-{self.calls}",
            submission_digest=final_request.digest,
            submission=final_request.submission,
            submitted_artifacts=final_request.artifacts,
            validation_errors=errors,
            usage={"providerCalls": 2, "toolCalls": {"bash": 1}, "artifactBytes": 10},
            tool_budget={},
            artifacts={"turn": "turn.json", "session": "session.json"},
        ),)


def _round(round_index: int) -> PolicyRoundInput:
    history_size = round_index
    return PolicyRoundInput(
        round_index=round_index,
        history_features=np.arange(history_size * 2, dtype=float).reshape(history_size, 2),
        history_utilities=np.arange(history_size, dtype=float),
        query_features=np.asarray([[1.0, 2.0], [3.0, 4.0]]),
        history_candidate_ids=tuple(f"candidate-{index}" for index in range(history_size)),
        history_rounds=tuple(range(history_size)),
        measured_observations=tuple({"round": index} for index in range(history_size)),
        research_snapshot={
            "task_objective": "fixture objective",
        },
        execution_context={
            "mean_context": {"round_index": round_index},
            "weight_context": {"round_index": round_index},
        },
    )


def _replace(source: str = "VALID = True\n"):
    return ({"action": "replace", "artifact_path": "optimization_policy.py"}, source)


def _controller(tmp_path: Path, scripted_turns):
    client = FakeHarnessClient(tmp_path, scripted_turns)
    executor = FakeExecutor()
    controller = PolicyResearchController(
        client=client,
        adapter=FakeAdapter(),
        executor=executor,
        root=tmp_path,
    )
    return controller, client, executor


def test_policy_uses_the_current_task_recovery_budget(tmp_path):
    controller, client, _ = _controller(tmp_path, [[({"action": "disable"}, "")]])
    controller.recovery_budget = lambda: 87.0
    result = controller.resolve(_round(1))
    assert result.metadata["status"] == "accepted"
    assert client.recovery_timeout_seconds == 87.0


def test_policy_forwards_host_provider_authorization(tmp_path):
    controller, client, _ = _controller(tmp_path, [[({"action": "disable"}, "")]])
    def authorize(request):
        return True
    controller.provider_authorizer = authorize
    controller.resolve(_round(1))
    assert client.provider_authorizer is authorize


def test_policy_accepts_explicit_initialization_history_before_round_zero():
    first = _round(1)
    initial = replace(first, round_index=0, history_rounds=(-1,))
    assert initial.history_rounds == (-1,)


def test_policy_advances_with_unchanged_training_history_and_resumes(tmp_path):
    controller, client, _ = _controller(tmp_path, [[_replace()], [_replace()]])
    first = _round(1)
    second = replace(
        first, round_index=3, query_features=first.query_features + 1,
        execution_context={"mean_context": {"round_index": 3}, "weight_context": {}},
    )
    assert controller.resolve(first).epoch_id == "epoch_001"
    result = controller.resolve(second)
    assert result.epoch_id == "epoch_003"
    assert client.turns[-1].history_from_seq == client.turns[-1].history_to_seq == 1
    assert json.loads(client.turns[-1].message)["new_measured_observations"] == []
    resumed, resumed_client, _ = _controller(tmp_path, [])
    assert resumed.resolve(second).epoch_id == result.epoch_id
    assert resumed_client.calls == 0


def test_prediction_records_are_immutable_and_task_feedback_is_delegated(tmp_path: Path) -> None:
    controller, _, _ = _controller(tmp_path, [[({"action": "disable"}, "")]])
    rows = [{"candidate_id": "a", "objectives": [1.0, -2.0], "task_metric": "pareto"}]
    controller.record_predictions(1, rows)
    path = tmp_path / "rounds/round_001/predictions.json"
    original = path.read_bytes()
    controller.record_predictions(1, rows)
    with pytest.raises(ValueError, match="cannot be replaced"):
        controller.record_predictions(1, [{"candidate_id": "b"}])
    with pytest.raises(ValueError, match="JSON serializable"):
        controller.record_predictions(2, [{"value": float("nan")}])
    assert path.read_bytes() == original
    controller.resolve(_round(2))
    assert controller.adapter.feedback_records == [json.loads(original)]


def test_weights_only_multiobjective_policy_uses_task_contract_without_target_assumptions(tmp_path):
    controller, client, _ = _controller(tmp_path, [[({"action": "disable"}, "")]])
    controller.contract = replace(
        controller.contract, enabled_capabilities=("ldm_weights@1",),
    )
    policy_input = replace(
        _round(1),
        history_utilities=np.asarray([[1.0, -4.0]]),
        execution_context={
            "mean_context": {},
            "weight_context": {"objectives": ["yield", "cost"], "progress_metric": "hypervolume"},
        },
    )
    result = controller.resolve(policy_input)
    assert result.query_prior_mean.shape == (2, 2)
    message = json.loads(client.turns[0].message)
    assert message["policy_contract"]["enabled_capabilities"] == ["ldm_weights@1"]
    assert "standardized" not in message["responsibility"]
    assert "only the enabled capabilities" in message["responsibility"]
    assert "inspect_policy_contract" not in message["snapshot_access"]


@pytest.mark.parametrize("objectives", [None, 2])
def test_policy_controller_replace_keep_disable_and_resume(tmp_path: Path, objectives) -> None:
    controller, client, executor = _controller(tmp_path, [
        [_replace()],
        [({"action": "keep"}, "")],
        [({"action": "disable"}, "")],
    ])

    def round_input(index):
        value = _round(index)
        return value if objectives is None else replace(
            value, history_utilities=np.tile(value.history_utilities[:, None], (1, objectives)),
        )

    replaced = controller.resolve(round_input(1))
    kept = controller.resolve(round_input(2))
    disabled = controller.resolve(round_input(3))
    replayed = controller.resolve(round_input(3))
    expected = (2,) if objectives is None else (2, objectives)
    assert replaced.query_prior_mean.shape == kept.query_prior_mean.shape == expected
    assert disabled.query_prior_mean.shape == replayed.query_prior_mean.shape == expected

    assert replaced.source == "artifact" and replaced.epoch_id == "epoch_001"
    assert replaced.metadata["action"] == "replace"
    assert replaced.metadata["harness_turn"]["session_id"] == "session-1"
    assert kept.source == "previous" and kept.epoch_id == replaced.epoch_id
    assert np.all(kept.query_prior_mean == 2.0)
    assert disabled.source == "default" and not disabled.degraded
    assert replayed.source == "default" and client.calls == 3
    assert replayed.metadata["action"] == "disable"
    assert [round_index for _, round_index in executor.calls] == [1, 2]
    assert json.loads((tmp_path / "active_policy.json").read_text())["epoch_id"] is None


def test_policy_controller_returns_no_active_policy_then_repairs(tmp_path: Path) -> None:
    controller, client, _executor = _controller(tmp_path, [[
        ({"action": "keep"}, ""),
        _replace(),
    ]])

    policy = controller.resolve(_round(1))

    assert policy.source == "artifact"
    assert client.validation_errors == ["no_active_policy"]


def test_policy_controller_falls_back_after_three_invalid_submissions(tmp_path: Path) -> None:
    controller, client, _executor = _controller(tmp_path, [[
        _replace("INVALID = True\n"),
        _replace("INVALID = True\n"),
        _replace("INVALID = True\n"),
    ]])

    policy = controller.resolve(_round(1))

    assert policy.source == "default" and policy.degraded
    assert client.validation_errors == ["task_validation_failed"] * 3


def test_policy_controller_uses_previous_epoch_after_runtime_failure(tmp_path: Path) -> None:
    controller, _client, _executor = _controller(tmp_path, [
        [_replace()],
        [
            _replace("CRASH = True\n"),
            _replace("CRASH = True\n"),
            _replace("CRASH = True\n"),
        ],
    ])
    first = controller.resolve(_round(1))

    fallback = controller.resolve(_round(2))

    assert fallback.source == "previous"
    assert fallback.epoch_id == first.epoch_id
    assert fallback.degraded


@pytest.mark.parametrize("usage", [
    {"providerCalls": 3, "toolCalls": {"bash": 2}, "artifactBytes": 120, "validationSubmissions": 1},
    {},
])
def test_policy_failure_preserves_cursor_accounting_and_complete_rounds(tmp_path: Path, usage) -> None:
    from ldm_tts.pilot_evaluation.reporting import _integrity

    controller, client, _executor = _controller(tmp_path, [
        [_replace()], HarnessError("provider 502", turn_usage={"policy_architect": usage}),
        [({"action": "keep"}, "")],
    ])
    charges = []
    controller.account = charges.append
    first = controller.resolve(_round(1))
    failed = controller.resolve(_round(2))
    recovered = controller.resolve(_round(3))

    assert failed.degraded and not recovered.degraded
    assert recovered.epoch_id == first.epoch_id
    turn = client.turns[-1]
    assert (turn.history_from_seq, turn.history_to_seq) == (1, 3)
    message = json.loads(turn.message)
    assert message["new_measured_observations"] == [{"round": 1}, {"round": 2}]
    assert sum(cost["policy_harness_turns"] for cost in charges) == 3
    assert failed.metadata["failed_harness_usage"] == usage
    assert "harness_turn" not in failed.metadata
    if usage:
        assert charges[1]["policy_provider_requests"] == 3
        assert charges[1]["policy_tool_calls"] == 2
        assert charges[1]["policy_validation_submissions"] == 1
    else:
        assert "policy_provider_requests" not in charges[1]
        assert "policy_tool_calls" not in charges[1]
    assert controller.resolve(_round(2)).metadata["failed_harness_usage"] == usage
    assert len(charges) == 3 and client.calls == 3
    row = dict(
        case="fixture", seed=0, method="ldm_harness_compiled", initial_candidate_ids=["initial"],
        completed_rounds=4, budget_outer_iterations=4, candidate_ids_unique=True,
        proposal_samples=64, harness_candidates_per_session=16, budget_proposal_attempts=12,
        budget_harness_turns=12, budget_policy_harness_turns=len(charges), policy_rounds=3,
    )
    spec = SimpleNamespace(methods=["ldm_harness_compiled"], iterations=4, optimization_rounds=3)
    assert _integrity(spec, [row], [{}] * 4) == {"valid": True, "errors": []}
    row["policy_rounds"] = 2
    assert not _integrity(spec, [row], [{}] * 4)["valid"]


def test_policy_contract_and_builtin_mcp_are_generic() -> None:
    contract = policy_submission_contract()
    server = policy_mcp_server()

    assert contract.tool_name == "submit_optimization_policy"
    assert contract.max_validation_attempts == 3
    assert contract.payload_schema["allOf"] == [{
        "if": {
            "properties": {"action": {"const": "replace"}},
            "required": ["action"],
        },
        "then": {"required": ["artifact_path"]},
        "else": {"not": {"required": ["artifact_path"]}},
    }]
    assert server.server_id == "ldm_policy"
    assert server.tools == (
        "inspect_policy_contract",
        "validate_policy_draft",
        "evaluate_policy_draft",
    )


@pytest.mark.parametrize("changes", [
    {"history_candidate_ids": ()},
    {"history_rounds": (1,)},
    {"history_rounds": (True,)},
    {"measured_observations": ()},
    {"research_snapshot": {"measured_observations": []}},
    {"execution_context": {"weight_context": {}}},
    {"history_utilities": np.empty((1, 0))},
])
def test_policy_round_rejects_incomplete_or_ambiguous_history(changes) -> None:
    with pytest.raises(ValueError):
        replace(_round(1), **changes)


def test_policy_round_preserves_replicates_without_task_identity_assumptions() -> None:
    value = replace(_round(2), history_candidate_ids=("same", "same"))
    assert value.history_candidate_ids == ("same", "same")
    assert replace(value, history_rounds=(0, 0)).history_rounds == (0, 0)


def test_policy_mcp_pins_task_owned_diagnostics() -> None:
    server = policy_mcp_server(
        diagnostics_path="/resources/diagnostics.py", diagnostics_sha256="a" * 64,
    )
    env = {key: value.value for key, value in server.env}
    assert env["LDM_POLICY_DIAGNOSTICS"] == "/resources/diagnostics.py"
    assert env["LDM_POLICY_DIAGNOSTICS_SHA256"] == "a" * 64
    assert server.config_sha256 != policy_mcp_server().config_sha256
    with pytest.raises(ValueError, match="path and SHA-256"):
        policy_mcp_server(diagnostics_path="/resources/diagnostics.py")


@pytest.mark.parametrize("name", ["arrays.npz", "research_snapshot.json"])
def test_policy_resume_rejects_changed_authoritative_inputs(tmp_path: Path, name) -> None:
    controller, client, _ = _controller(tmp_path, [[_replace()]])
    controller.resolve(_round(1))
    path = tmp_path / "rounds/round_001" / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="input digest mismatch"):
        controller.resolve(_round(1))
    assert client.calls == 1


@pytest.mark.parametrize("name", ["compiled.npz", "result.json"])
def test_policy_resume_rejects_changed_results_without_execution_or_charge(tmp_path, name):
    controller, client, executor = _controller(tmp_path, [[_replace()]])
    charges = []
    controller.account = charges.append
    controller.resolve(_round(1))
    path = tmp_path / "rounds/round_001" / name
    if name == "compiled.npz":
        path.write_bytes(path.read_bytes() + b"changed")
    else:
        payload = json.loads(path.read_text())
        payload["input_sha256"] = "0" * 64
        path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="persisted policy result .* digest mismatch"):
        controller.resolve(_round(1))
    assert client.calls == len(executor.calls) == len(charges) == 1


@pytest.mark.parametrize("target", ["artifact", "manifest", "path"])
def test_policy_rejects_invalid_active_epoch_before_starting_a_turn(tmp_path, target):
    controller, client, executor = _controller(tmp_path, [[_replace()]])
    controller.resolve(_round(1))
    epoch = tmp_path / "epochs/epoch_001"
    if target == "artifact":
        artifact = epoch / "optimization_policy.py"
        artifact.chmod(0o644)
        artifact.write_text("CHANGED = True\n")
    else:
        path = epoch / "manifest.json" if target == "manifest" else tmp_path / "active_policy.json"
        payload = json.loads(path.read_text())
        if target == "manifest":
            payload["artifact_sha256"] = "0" * 64
        else:
            outside = tmp_path.parent / f"{tmp_path.name}-outside.py"
            outside.write_bytes((epoch / "optimization_policy.py").read_bytes())
            payload["artifact_path"] = "../" + outside.name
        path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="active policy"):
        controller.resolve(_round(2))
    assert client.calls == len(executor.calls) == 1
    assert not (tmp_path / "rounds/round_002/result.json").exists()


@pytest.mark.parametrize("change", ["symlink", "digest"])
def test_policy_artifact_snapshot_requires_containment_and_integrity(tmp_path, change):
    store = PolicyStore(tmp_path / "policy")
    artifact = store.root / "snapshot.py"
    artifact.write_text("VALID = True\n")
    descriptor = HarnessSubmittedArtifact(
        path_pointer="/artifact_path", relative_path="optimization_policy.py",
        snapshot_path="snapshot.py", sha256=file_sha256(artifact),
        size_bytes=artifact.stat().st_size,
    )
    if change == "symlink":
        outside = tmp_path / "outside.py"
        artifact.rename(outside)
        artifact.symlink_to(outside)
        expected = "artifact_snapshot_unavailable"
    else:
        artifact.write_text("OTHER = True\n")
        expected = "artifact_digest_mismatch"

    with pytest.raises(PolicyExecutionError) as caught:
        store.submitted_artifact(descriptor)
    assert caught.value.errors[0].code == expected


def test_policy_epoch_commit_is_idempotent_and_rejects_collisions(tmp_path):
    store = PolicyStore(tmp_path)
    contract = FakeAdapter().capability_contract()
    directory, digest = store.materialize_round(_round(1), contract)
    artifact = tmp_path / "snapshot.py"
    artifact.write_text("VALID = True\n")
    descriptor = HarnessSubmittedArtifact(
        path_pointer="/artifact_path", relative_path="optimization_policy.py",
        snapshot_path="snapshot.py", sha256=file_sha256(artifact),
        size_bytes=artifact.stat().st_size,
    )
    result = SimpleNamespace(submission_digest="a" * 64, turn_id="turn-1", session_id="session-1")
    execution = FakeExecutor().execute(artifact, directory, directory / "validation")
    epoch = store.commit_epoch(1, digest, result, descriptor, execution, contract=contract)
    epoch_files = {path: path.read_bytes() for path in (tmp_path / "epochs/epoch_001").iterdir()}

    store.disable_policy()
    assert store.commit_epoch(1, digest, result, descriptor, execution, contract=contract) == epoch
    assert store.active_policy()["artifact_sha256"] == descriptor.sha256
    assert all(path.read_bytes() == content for path, content in epoch_files.items())

    pointer = (tmp_path / "active_policy.json").read_bytes()
    result.submission_digest = "b" * 64
    with pytest.raises(ValueError, match="epoch collision"):
        store.commit_epoch(1, digest, result, descriptor, execution, contract=contract)
    assert (tmp_path / "active_policy.json").read_bytes() == pointer
    assert all(path.read_bytes() == content for path, content in epoch_files.items())


@pytest.mark.parametrize("action", ["replace", "keep"])
def test_policy_controller_propagates_policy_infra_error_in_validation_without_persisting(
    tmp_path: Path,
    action: str,
) -> None:
    round_two_script = [_replace()] if action == "replace" else [({"action": "keep"}, "")]
    controller, client, executor = _controller(tmp_path, [
        [_replace()],
        round_two_script,
        HarnessError("harness sidecar exited"),
    ])
    charges: list[dict[str, int | float]] = []
    controller.account = charges.append

    first = controller.resolve(_round(1))
    assert first.epoch_id == "epoch_001"
    active_before = (tmp_path / "active_policy.json").read_bytes()

    orig_execute = executor.execute
    fail_once = {"armed": True}

    def flaky_execute(artifact_path, input_directory, output_directory):
        if fail_once["armed"]:
            fail_once["armed"] = False
            raise PolicyInfraError("sandbox create failed after retries")
        return orig_execute(artifact_path, input_directory, output_directory)

    executor.execute = flaky_execute  # type: ignore[method-assign]

    round_two = _round(2)
    with pytest.raises(PolicyInfraError, match="sandbox create failed"):
        controller.resolve(round_two)

    round_dir = tmp_path / "rounds/round_002"
    manifest = json.loads((round_dir / "manifest.json").read_text(encoding="utf-8"))
    assert not (round_dir / "result.json").exists()
    assert not (round_dir / "compiled.npz").exists()
    assert controller.store.load_result(round_dir, manifest["input_sha256"]) is None
    assert (tmp_path / "active_policy.json").read_bytes() == active_before
    assert not (tmp_path / "epochs/epoch_002").exists()
    assert len(charges) == 1
    assert client.calls == 2

    # HIGH-2: reusing the same controller after a validation-time PolicyInfraError must not
    # call the terminated sidecar or persist a spurious runtime_fallback.
    with pytest.raises(PolicyInfraError, match="recreate HarnessClient"):
        controller.resolve(round_two)
    assert client.calls == 2
    assert not (round_dir / "result.json").exists()
    # Already-persisted earlier rounds remain readable from store.
    assert controller.resolve(_round(1)).epoch_id == "epoch_001"

    # Recreating client + controller on the same store resumes cleanly with intact history cursor.
    resumed_controller, resumed_client, _ = _controller(tmp_path, [round_two_script])
    resumed_controller.account = charges.append
    resumed = resumed_controller.resolve(round_two)
    assert not resumed.degraded
    assert resumed.metadata["status"] == "accepted"
    assert (round_dir / "result.json").is_file()
    assert resumed_client.turns[-1].history_from_seq == 1
    assert resumed_client.turns[-1].history_to_seq == 2
    assert len(charges) == 2


def test_policy_controller_missing_runner_script_propagates_policy_infra_error(tmp_path: Path) -> None:
    provider = FakeSandboxProvider()
    try:
        executor = SandboxPolicyExecutor(
            provider=provider,
            spec=SandboxSpec(image="fake:policy", cpu=1, memory="1Gi"),
            layout={"user": "ldmagent", "readonly": "permissions", "egress": "open", "hide_platform_dirs": False},
            runner_script=tmp_path / "missing_policy_runner.py",
        )
        client = FakeHarnessClient(tmp_path, [[_replace()]])
        controller = PolicyResearchController(
            client=client,
            adapter=FakeAdapter(),
            executor=executor,
            root=tmp_path,
        )
        with pytest.raises(PolicyInfraError, match="runner script"):
            controller.resolve(_round(1))
        assert not (tmp_path / "rounds/round_001/result.json").exists()
        assert provider.created_specs == []

        # Recreating controller with a working executor resumes round 1 cleanly.
        recovered_controller, _, _ = _controller(tmp_path, [[_replace()]])
        recovered = recovered_controller.resolve(_round(1))
        assert not recovered.degraded
        assert recovered.epoch_id == "epoch_001"
    finally:
        provider.close()


def test_policy_controller_propagates_policy_infra_error_in_replayed_apply_and_fallback(
    tmp_path: Path,
) -> None:
    # 1) Execution-time PolicyInfraError during _apply_submission on a replayed accepted turn.
    class ReplayOnceClient:
        def __init__(self, root: Path) -> None:
            self.root = root
            self.calls = 0

        def run_turn(self, turns, *, submission_validator, provider_authorizer=None, recovery_timeout_seconds=0):
            turn = turns[0]
            self.calls += 1
            snapshot = self.root / "snapshots" / "replay.py"
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_text("VALID = True\n", encoding="utf-8")
            artifact = HarnessSubmittedArtifact(
                path_pointer="/artifact_path",
                relative_path="optimization_policy.py",
                snapshot_path=snapshot.relative_to(self.root).as_posix(),
                sha256=file_sha256(snapshot),
                size_bytes=snapshot.stat().st_size,
            )
            req = HarnessSubmissionRequest(
                profile_id=turn.profile_id,
                turn_id=turn.turn_id,
                attempt_index=1,
                submission={"action": "replace", "artifact_path": "optimization_policy.py"},
                artifacts=(artifact,),
            )
            return (HarnessTurnResult(
                profile_id=turn.profile_id,
                session_id="session-replay",
                turn_id=turn.turn_id,
                round_index=turn.round_index,
                history_from_seq=turn.history_from_seq,
                history_to_seq=turn.history_to_seq,
                history_digest=turn.history_digest,
                input_digest=turn.input_digest,
                replayed=True,
                submission_status="accepted",
                submission_id="sub-replay",
                submission_digest=req.digest,
                submission=req.submission,
                submitted_artifacts=req.artifacts,
                validation_errors=(),
                usage={"providerCalls": 4},
                tool_budget={},
                artifacts={"turn": "turn.json", "session": "session.json"},
            ),)

    replay_root = tmp_path / "replay"
    replay_executor = FakeExecutor()
    orig_replay_exec = replay_executor.execute
    fail_replay = {"armed": True}

    def flaky_replay_exec(artifact_path, input_directory, output_directory):
        if fail_replay["armed"]:
            fail_replay["armed"] = False
            raise PolicyInfraError("replay sandbox gone")
        return orig_replay_exec(artifact_path, input_directory, output_directory)

    replay_executor.execute = flaky_replay_exec  # type: ignore[method-assign]
    replay_charges: list[dict[str, int | float]] = []
    replay_controller = PolicyResearchController(
        client=ReplayOnceClient(replay_root),
        adapter=FakeAdapter(),
        executor=replay_executor,
        root=replay_root,
        account=replay_charges.append,
    )
    with pytest.raises(PolicyInfraError, match="replay sandbox gone"):
        replay_controller.resolve(_round(1))
    assert not (replay_root / "rounds/round_001/result.json").exists()
    assert not (replay_root / "epochs/epoch_001").exists()
    assert replay_charges == []
    recovered = replay_controller.resolve(_round(1))
    assert recovered.epoch_id == "epoch_001"
    assert (replay_root / "rounds/round_001/result.json").is_file()

    # 2) Execution-time PolicyInfraError during _fallback after rejected submissions with active policy.
    fb_root = tmp_path / "fallback"
    fb_controller, _client, fb_executor = _controller(fb_root, [
        [_replace()],
        [_replace("INVALID = True\n"), _replace("INVALID = True\n"), _replace("INVALID = True\n")],
        [_replace()],
    ])
    fb_charges: list[dict[str, int | float]] = []
    fb_controller.account = fb_charges.append
    fb_controller.resolve(_round(1))

    orig_fb_exec = fb_executor.execute

    def fail_on_fallback_dir(artifact_path, input_directory, output_directory):
        if Path(output_directory).name == "fallback":
            raise PolicyInfraError("fallback sandbox unavailable")
        return orig_fb_exec(artifact_path, input_directory, output_directory)

    fb_executor.execute = fail_on_fallback_dir  # type: ignore[method-assign]
    with pytest.raises(PolicyInfraError, match="fallback sandbox unavailable"):
        fb_controller.resolve(_round(2))
    assert not (fb_root / "rounds/round_002/result.json").exists()
    assert len(fb_charges) == 2
    assert fb_charges[1]["policy_provider_requests"] == 2

    fb_executor.execute = orig_fb_exec  # type: ignore[method-assign]
    resumed_fb = fb_controller.resolve(_round(2))
    assert resumed_fb.epoch_id == "epoch_002"
    assert not resumed_fb.degraded


@pytest.mark.parametrize("usage", [
    {"providerCalls": 3, "toolCalls": {"bash": 2}, "artifactBytes": 64, "validationSubmissions": 1},
    {},
])
def test_policy_controller_accounts_failed_usage_when_fallback_hits_policy_infra_error(
    tmp_path: Path,
    usage: dict[str, object],
) -> None:
    controller, _client, executor = _controller(tmp_path, [
        [_replace()],
        HarnessError("provider 502", turn_usage={"policy_architect": usage}),
        [({"action": "keep"}, "")],
    ])
    charges: list[dict[str, int | float]] = []
    controller.account = charges.append
    first = controller.resolve(_round(1))
    assert first.epoch_id == "epoch_001"

    orig_exec = executor.execute

    def fail_on_fallback(artifact_path, input_directory, output_directory):
        if Path(output_directory).name == "fallback":
            raise PolicyInfraError("fallback sandbox outage")
        return orig_exec(artifact_path, input_directory, output_directory)

    executor.execute = fail_on_fallback  # type: ignore[method-assign]
    with pytest.raises(PolicyInfraError, match="fallback sandbox outage"):
        controller.resolve(_round(2))

    round_dir = tmp_path / "rounds/round_002"
    assert not (round_dir / "result.json").exists()
    assert not (round_dir / "compiled.npz").exists()
    if usage:
        assert len(charges) == 2
        assert charges[1]["policy_provider_requests"] == 3
        assert charges[1]["policy_tool_calls"] == 2
        assert charges[1]["policy_validation_submissions"] == 1
    else:
        assert len(charges) == 1

    executor.execute = orig_exec  # type: ignore[method-assign]
    resumed = controller.resolve(_round(2))
    assert not resumed.degraded
    assert resumed.epoch_id == first.epoch_id
    assert (round_dir / "result.json").is_file()


@pytest.mark.parametrize("usage", [
    {"providerCalls": 3, "toolCalls": {"bash": 2}, "artifactBytes": 64, "validationSubmissions": 1},
    {},
])
def test_policy_controller_propagates_harness_infra_error_without_persisting_or_double_accounting(
    tmp_path: Path,
    usage: dict[str, object],
) -> None:
    controller, client, _executor = _controller(tmp_path, [
        [_replace()],
        HarnessInfraError("remote tool sync failed #1", turn_usage={"policy_architect": usage}),
        HarnessInfraError("remote tool sync failed #2", turn_usage={"policy_architect": usage}),
        [({"action": "keep"}, "")],
    ])
    charges: list[dict[str, int | float]] = []
    controller.account = charges.append

    first = controller.resolve(_round(1))
    assert first.epoch_id == "epoch_001"
    active_before = (tmp_path / "active_policy.json").read_bytes()

    for expected_msg in ("remote tool sync failed #1", "remote tool sync failed #2"):
        with pytest.raises(HarnessInfraError, match=expected_msg):
            controller.resolve(_round(2))

    round_dir = tmp_path / "rounds/round_002"
    manifest = json.loads((round_dir / "manifest.json").read_text(encoding="utf-8"))
    assert not (round_dir / "result.json").exists()
    assert not (round_dir / "compiled.npz").exists()
    assert controller.store.load_result(round_dir, manifest["input_sha256"]) is None
    assert (tmp_path / "active_policy.json").read_bytes() == active_before
    # HIGH-3: repeated uncommitted HarnessInfraError retries must not double-account turns/calls.
    assert len(charges) == 1

    resumed = controller.resolve(_round(2))
    assert not resumed.degraded
    assert resumed.source == "previous"
    assert resumed.epoch_id == first.epoch_id
    assert (round_dir / "result.json").is_file()
    assert client.turns[-1].history_from_seq == 1
    assert client.turns[-1].history_to_seq == 2
    assert len(charges) == 2
    assert sum(cost["policy_harness_turns"] for cost in charges) == 2


def test_policy_controller_preserves_retry_semantics_for_policy_execution_error(tmp_path: Path) -> None:
    controller, client, _executor = _controller(tmp_path, [[
        _replace("CRASH = True\n"),
        _replace("VALID = True\n"),
    ]])
    policy = controller.resolve(_round(1))
    assert not policy.degraded
    assert policy.source == "artifact"
    assert policy.epoch_id == "epoch_001"
    assert client.validation_errors == ["runtime_exception"]
