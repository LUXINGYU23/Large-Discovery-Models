"""Tests for HarnessClient protocol 0.5.0, concurrent tool RPC, and process generation binding."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import ldm_tts.harness.container as container
from ldm_tts.harness import (
    HarnessClient,
    HarnessError,
    HarnessLimits,
    HarnessNetworkPolicy,
    HarnessProfile,
    HarnessSubmissionContract,
    HarnessSubmissionValidation,
    HarnessToolError,
    HarnessToolRequest,
    HarnessTurn,
    ToolHandler,
)
from ldm_tts.harness.pi import PiGuestRuntime, PiHarnessConfig
from ldm_tts.harness.protocol import HARNESS_PROTOCOL_VERSION

TEST_GUEST_RUNTIME = PiGuestRuntime(
    image_ref="ldm/fixture-research:aaaaaaaaaaaa",
    recipe_sha256="a" * 64,
    rootfs_size="4G",
    install_policy="session_overlay",
)

FAKE_RPC_SIDECAR = r'''
import hashlib
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

MODE = os.environ["RPC_TEST_MODE"]
LOG_DIR = Path(os.environ["RPC_TEST_LOG_DIR"])
PROTOCOL_VERSION = os.environ.get("RPC_TEST_VERSION", "0.5.0")

gen_file = LOG_DIR / "launch_count.txt"
launch_num = int(gen_file.read_text()) + 1 if gen_file.exists() else 1
gen_file.write_text(str(launch_num))
stdin_log = LOG_DIR / f"gen{launch_num}_stdin.jsonl"
report_file = LOG_DIR / f"gen{launch_num}_report.json"

incoming: "queue.Queue[dict | None]" = queue.Queue()


def _stdin_reader() -> None:
    try:
        for raw in sys.stdin:
            if not raw.strip():
                continue
            with stdin_log.open("a", encoding="utf-8") as fh:
                fh.write(raw)
            incoming.put(json.loads(raw))
    finally:
        incoming.put(None)


threading.Thread(target=_stdin_reader, daemon=True).start()


def send(frame: dict) -> None:
    sys.stdout.write(json.dumps(frame, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def recv(timeout: float = 15.0) -> dict:
    item = incoming.get(timeout=timeout)
    if item is None:
        raise SystemExit(0)
    return item


def submission_record(submission: dict, artifacts: list) -> tuple[str, str]:
    body = json.dumps({"artifacts": artifacts, "submission": submission}, sort_keys=True, separators=(",", ":"))
    return body, hashlib.sha256(body.encode("utf-8")).hexdigest()


def make_committed_turn(item: dict) -> dict:
    submission = {"candidates": [{"value": item["profileId"]}]}
    artifacts: list = []
    sub_json, digest = submission_record(submission, artifacts)
    return {
        "profileId": item["profileId"],
        "sessionId": f"session-{item['profileId']}",
        "turnId": item["turnId"],
        "roundIndex": item["roundIndex"],
        "historyFromSeq": item["historyFromSeq"],
        "historyToSeq": item["historyToSeq"],
        "historyDigest": item["historyDigest"],
        "inputDigest": item["inputDigest"],
        "replayed": False,
        "submissionStatus": "accepted",
        "submissionId": f"{item['turnId']}-submission-1",
        "submissionJson": sub_json,
        "submissionDigest": digest,
        "submission": submission,
        "submittedArtifacts": artifacts,
        "validationErrors": [],
        "usage": {"providerCalls": 1, "toolCalls": {}, "artifactBytes": 12},
        "toolBudget": {},
        "artifacts": {"turn": f"turns/{item['turnId']}", "session": f"sessions/{item['profileId']}.jsonl"},
    }


def validate_turn(common: dict, item: dict) -> None:
    submission = {"candidates": [{"value": item["profileId"]}]}
    artifacts: list = []
    sub_json, digest = submission_record(submission, artifacts)
    send({
        "type": "submission_validation_requested",
        **common,
        "validationId": f"{item['turnId']}-val-1",
        "profileId": item["profileId"],
        "turnId": item["turnId"],
        "attemptIndex": 1,
        "submission": submission,
        "artifacts": artifacts,
        "submissionJson": sub_json,
        "submissionDigest": digest,
    })


send({"type": "ready", "protocolVersion": PROTOCOL_VERSION})

report: dict = {"events": []}

while True:
    frame = recv()
    ftype = frame["type"]
    common = {
        "requestId": frame["requestId"],
        "protocolVersion": frame["protocolVersion"],
        "campaignId": frame["campaignId"],
    }
    if ftype == "bootstrap_secret":
        send({"type": "secret_bootstrapped", **common})
    elif ftype == "initialize":
        profiles = [p["profileId"] for p in frame["profiles"]]
        if MODE == "init_and_close":
            send({
                "type": "tool_exec_request",
                **common,
                "toolRequestId": "init-tool-null",
                "profileId": profiles[0],
                "turnId": None,
                "op": "open",
                "args": {"phase": "initialize_null"},
            })
            send({
                "type": "tool_exec_request",
                **common,
                "toolRequestId": "init-tool-omitted",
                "profileId": profiles[0],
                "op": "stat",
                "args": {"phase": "initialize_omitted"},
            })
            got = {}
            while len(got) < 2:
                resp = recv()
                assert resp["type"] == "tool_exec_response"
                got[resp["toolRequestId"]] = resp
            report["init_responses"] = got
        send({"type": "initialized", **common, "profiles": profiles, "manifest": "manifest.json"})
    elif ftype == "run_turn":
        turns = frame["turns"]
        item = turns[0]
        if MODE == "interleaved":
            req_digest = hashlib.sha256(b"provider-body").hexdigest()
            send({
                "type": "tool_exec_request",
                **common,
                "toolRequestId": "tool-1",
                "profileId": item["profileId"],
                "turnId": item["turnId"],
                "op": "open",
                "args": {"workspace": "sessions/a/workspace"},
            })
            send({
                "type": "provider_authorization_requested",
                **common,
                "authorizationId": "auth-1",
                "profileId": item["profileId"],
                "turnId": item["turnId"],
                "providerRequestId": f"{item['turnId']}-provider-1",
                "requestDigest": req_digest,
            })
            send({
                "type": "tool_exec_request",
                **common,
                "toolRequestId": "tool-2",
                "profileId": item["profileId"],
                "turnId": item["turnId"],
                "op": "exec",
                "args": {"command": "echo hi"},
            })
            validate_turn(common, item)
            send({
                "type": "tool_exec_request",
                **common,
                "toolRequestId": "tool-3",
                "profileId": item["profileId"],
                "turnId": item["turnId"],
                "op": "sync",
                "args": {},
            })
            seen = {}
            while len(seen) < 5:
                resp = recv()
                key = resp.get("toolRequestId") or resp.get("authorizationId") or resp.get("validationId")
                seen[key] = resp
            report["interleaved"] = seen
            send({"type": "turn_committed", **common, "turns": [make_committed_turn(item)]})
        elif MODE == "concurrent":
            t0 = time.monotonic()
            send({
                "type": "tool_exec_request",
                **common,
                "toolRequestId": "slow-call",
                "profileId": turns[0]["profileId"],
                "turnId": turns[0]["turnId"],
                "op": "exec",
                "args": {"kind": "slow"},
            })
            send({
                "type": "tool_exec_request",
                **common,
                "toolRequestId": "fast-call",
                "profileId": turns[1]["profileId"],
                "turnId": turns[1]["turnId"],
                "op": "read_file",
                "args": {"kind": "fast"},
            })
            order = []
            elapsed = {}
            while len(order) < 2:
                resp = recv()
                assert resp["type"] == "tool_exec_response"
                tid = resp["toolRequestId"]
                order.append(tid)
                elapsed[tid] = time.monotonic() - t0
            report["order"] = order
            report["elapsed"] = elapsed
            committed = []
            for turn_item in turns:
                validate_turn(common, turn_item)
                val = recv()
                assert val["type"] == "submission_validation_result"
                committed.append(make_committed_turn(turn_item))
            send({"type": "turn_committed", **common, "turns": committed})
        elif MODE == "tool_error":
            for tid, op, args in (
                ("err-enoent", "read_file", {"path": "/workspace/missing.txt"}),
                ("err-unexpected", "exec", {"path": "/workspace/run.sh", "boom": True}),
                ("ok-after", "access", {"path": "/workspace/ok"}),
            ):
                send({
                    "type": "tool_exec_request",
                    **common,
                    "toolRequestId": tid,
                    "profileId": item["profileId"],
                    "turnId": item["turnId"],
                    "op": op,
                    "args": args,
                })
                resp = recv()
                report.setdefault("responses", {})[tid] = resp
            validate_turn(common, item)
            assert recv()["type"] == "submission_validation_result"
            send({"type": "turn_committed", **common, "turns": [make_committed_turn(item)]})
        elif MODE == "no_handler":
            send({
                "type": "tool_exec_request",
                **common,
                "toolRequestId": "unexpected-tool",
                "profileId": item["profileId"],
                "turnId": item["turnId"],
                "op": "open",
                "args": {},
            })
            time.sleep(30)
        elif MODE == "cancel":
            send({
                "type": "tool_exec_request",
                **common,
                "toolRequestId": "cancellable-1",
                "profileId": item["profileId"],
                "turnId": item["turnId"],
                "op": "exec",
                "args": {"wait": True},
            })
            started = LOG_DIR / "cancellable_started"
            deadline = time.monotonic() + 10.0
            while not started.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            send({
                "type": "tool_exec_request",
                **common,
                "toolRequestId": "cancel-cmd-1",
                "profileId": item["profileId"],
                "turnId": item["turnId"],
                "op": "cancel",
                "args": {"toolRequestId": "cancellable-1"},
            })
            got = {}
            while len(got) < 2:
                resp = recv()
                got[resp["toolRequestId"]] = resp
            send({
                "type": "tool_exec_request",
                **common,
                "toolRequestId": "cancel-cmd-idempotent",
                "profileId": "",
                "op": "cancel",
                "args": {"toolRequestId": "already-finished"},
            })
            got["cancel-cmd-idempotent"] = recv()
            report["cancel_responses"] = got
            validate_turn(common, item)
            assert recv()["type"] == "submission_validation_result"
            send({"type": "turn_committed", **common, "turns": [make_committed_turn(item)]})
        elif MODE == "proc_gen":
            if launch_num == 1:
                send({
                    "type": "tool_exec_request",
                    **common,
                    "toolRequestId": "gen1-late-tool",
                    "profileId": item["profileId"],
                    "turnId": item["turnId"],
                    "op": "exec",
                    "args": {"gen": 1},
                })
                started = LOG_DIR / "gen1_started"
                deadline = time.monotonic() + 10.0
                while not started.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                report_file.write_text(json.dumps(report))
                sys.exit(1)
            else:
                send({
                    "type": "tool_exec_request",
                    **common,
                    "toolRequestId": "gen2-tool",
                    "profileId": item["profileId"],
                    "turnId": item["turnId"],
                    "op": "exec",
                    "args": {"gen": 2},
                })
                resp = recv()
                report["gen2_response"] = resp
                validate_turn(common, item)
                assert recv()["type"] == "submission_validation_result"
                send({"type": "turn_committed", **common, "turns": [make_committed_turn(item)]})
        else:
            validate_turn(common, item)
            assert recv()["type"] == "submission_validation_result"
            send({"type": "turn_committed", **common, "turns": [make_committed_turn(item)]})
    elif ftype == "close":
        if MODE == "init_and_close":
            send({
                "type": "tool_exec_request",
                **common,
                "toolRequestId": "close-tool-1",
                "profileId": "a",
                "turnId": None,
                "op": "sync",
                "args": {"phase": "close"},
            })
            resp = recv()
            assert resp["type"] == "tool_exec_response"
            report["close_response"] = resp
        report_file.write_text(json.dumps(report))
        send({"type": "closed", **common})
        break
'''


def _contract() -> HarnessSubmissionContract:
    return HarnessSubmissionContract(
        contract_id="candidate_batch",
        tool_name="submit_candidates",
        payload_schema={
            "type": "object",
            "properties": {
                "candidates": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"value": {"type": "string"}},
                        "required": ["value"],
                        "additionalProperties": False,
                    },
                    "minItems": 1,
                    "maxItems": 1,
                },
            },
            "required": ["candidates"],
            "additionalProperties": False,
        },
    )


def _remote_config(tmp_path: Path, profiles: tuple[str, ...] = ("a",)) -> PiHarnessConfig:
    return PiHarnessConfig(
        artifact_root=tmp_path,
        base_url="https://provider.example/v1",
        model="test-model",
        profiles=tuple(
            HarnessProfile(pid, Path("/resources/AGENTS.md"), agents_sha256="a" * 64)
            for pid in profiles
        ),
        campaign_id="campaign-rpc",
        task_id="fixture",
        case_id="case-1",
        seed=0,
        submission_contract=_contract(),
        guest_runtime=None,
        context7_enabled=False,
        alignment={"builtinTools": ["read", "bash", "edit", "write"]},
        tool_backend="remote",
        remote_environment={"provider": "cloud", "image": "agent:1", "layout": {"user": "ldmagent"}},
    )


def _write_sidecar(tmp_path: Path) -> Path:
    script = tmp_path / "fake_rpc_sidecar.py"
    script.write_text(FAKE_RPC_SIDECAR, encoding="utf-8")
    return script


def _turn(profile_id: str = "a", turn_id: str = "turn-a") -> HarnessTurn:
    return HarnessTurn(
        profile_id=profile_id,
        turn_id=turn_id,
        round_index=1,
        history_from_seq=0,
        history_to_seq=0,
        history_digest="c" * 64,
        message="run tools",
    )


def test_public_exports() -> None:
    from ldm_tts.harness import client as client_mod
    from ldm_tts.harness import protocol as protocol_mod

    assert HARNESS_PROTOCOL_VERSION == "0.5.0"
    assert HarnessToolRequest is protocol_mod.HarnessToolRequest is client_mod.HarnessToolRequest
    assert HarnessToolError is protocol_mod.HarnessToolError is client_mod.HarnessToolError
    assert ToolHandler == protocol_mod.ToolHandler == client_mod.ToolHandler


def test_interleaved_tool_auth_validation_during_run_turn(tmp_path: Path, monkeypatch) -> None:
    script = _write_sidecar(tmp_path)
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    monkeypatch.setenv("RPC_TEST_MODE", "interleaved")
    monkeypatch.setenv("RPC_TEST_LOG_DIR", str(log_dir))

    seen_tools: list[tuple[str, str | None, str]] = []
    seen_auth: list[str] = []
    seen_val: list[str] = []

    def handle_tool(req: HarnessToolRequest) -> dict:
        seen_tools.append((req.profile_id, req.turn_id, req.op))
        return {"handled": req.op}

    with HarnessClient(
        (sys.executable, "-u", str(script)),
        api_key="fixture-key",
        config=_remote_config(tmp_path),
        response_timeout_seconds=10,
        tool_handler=handle_tool,
    ) as client:
        results = client.run_turn(
            (_turn(),),
            submission_validator=lambda req: (seen_val.append(req.turn_id), HarnessSubmissionValidation())[1],
            provider_authorizer=lambda req: (seen_auth.append(req.provider_request_id), True)[1],
        )

    assert len(results) == 1
    assert results[0].submission_status == "accepted"
    assert sorted(seen_tools) == [("a", "turn-a", "exec"), ("a", "turn-a", "open"), ("a", "turn-a", "sync")]
    assert seen_auth == ["turn-a-provider-1"]
    assert seen_val == ["turn-a"]
    report = json.loads((log_dir / "gen1_report.json").read_text())
    interleaved = report["interleaved"]
    assert interleaved["tool-1"]["ok"] is True and interleaved["tool-1"]["result"] == {"handled": "open"}
    assert interleaved["tool-2"]["ok"] is True and interleaved["tool-2"]["result"] == {"handled": "exec"}
    assert interleaved["tool-3"]["ok"] is True and interleaved["tool-3"]["result"] == {"handled": "sync"}
    assert interleaved["auth-1"]["authorized"] is True
    assert interleaved["turn-a-val-1"]["decision"] == "accept"


def test_concurrent_tool_calls_slow_does_not_block_fast(tmp_path: Path, monkeypatch) -> None:
    script = _write_sidecar(tmp_path)
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    monkeypatch.setenv("RPC_TEST_MODE", "concurrent")
    monkeypatch.setenv("RPC_TEST_LOG_DIR", str(log_dir))

    def handle_tool(req: HarnessToolRequest) -> dict:
        if req.args["kind"] == "slow":
            req.cancelled.wait(2.0)
            return {"kind": "slow"}
        return {"kind": "fast"}

    with HarnessClient(
        (sys.executable, "-u", str(script)),
        api_key="fixture-key",
        config=_remote_config(tmp_path, profiles=("a", "b")),
        response_timeout_seconds=10,
        tool_handler=handle_tool,
        tool_workers=4,
    ) as client:
        results = client.run_turn(
            (_turn("a", "turn-a"), _turn("b", "turn-b")),
            submission_validator=lambda _: HarnessSubmissionValidation(),
        )

    assert [r.profile_id for r in results] == ["a", "b"]
    report = json.loads((log_dir / "gen1_report.json").read_text())
    assert report["order"] == ["fast-call", "slow-call"]
    assert report["elapsed"]["fast-call"] < 1.0
    assert report["elapsed"]["slow-call"] >= 1.8


def test_tool_error_and_unexpected_exception_keep_sidecar_alive(tmp_path: Path, monkeypatch) -> None:
    script = _write_sidecar(tmp_path)
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    monkeypatch.setenv("RPC_TEST_MODE", "tool_error")
    monkeypatch.setenv("RPC_TEST_LOG_DIR", str(log_dir))

    def handle_tool(req: HarnessToolRequest) -> dict:
        if req.op == "read_file":
            raise HarnessToolError("ENOENT", "open", req.args["path"], "no such file or directory")
        if req.args.get("boom"):
            raise RuntimeError("backend exploded")
        return {"accessible": True}

    with HarnessClient(
        (sys.executable, "-u", str(script)),
        api_key="fixture-key",
        config=_remote_config(tmp_path),
        response_timeout_seconds=10,
        tool_handler=handle_tool,
    ) as client:
        results = client.run_turn((_turn(),), submission_validator=lambda _: HarnessSubmissionValidation())

    assert results[0].submission_status == "accepted"
    responses_map = json.loads((log_dir / "gen1_report.json").read_text())["responses"]
    enoent = responses_map["err-enoent"]
    assert enoent["ok"] is False
    assert "result" not in enoent
    assert enoent["error"] == {
        "code": "ENOENT",
        "syscall": "open",
        "path": "/workspace/missing.txt",
        "message": "no such file or directory",
    }
    unexpected = responses_map["err-unexpected"]
    assert unexpected["ok"] is False
    assert "result" not in unexpected
    assert unexpected["error"] == {
        "code": "EIO",
        "syscall": "exec",
        "path": "/workspace/run.sh",
        "message": "backend exploded",
    }
    ok_after = responses_map["ok-after"]
    assert ok_after["ok"] is True
    assert ok_after["result"] == {"accessible": True}


def test_tool_request_without_handler_errors_and_terminates_sidecar(tmp_path: Path, monkeypatch) -> None:
    script = _write_sidecar(tmp_path)
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    monkeypatch.setenv("RPC_TEST_MODE", "no_handler")
    monkeypatch.setenv("RPC_TEST_LOG_DIR", str(log_dir))

    client = HarnessClient(
        (sys.executable, "-u", str(script)),
        api_key="fixture-key",
        config=_remote_config(tmp_path),
        response_timeout_seconds=5,
        tool_handler=None,
    )
    with client:
        proc = client._process
        assert proc is not None
        with pytest.raises(HarnessError, match="tool_handler"):
            client.run_turn((_turn(),), submission_validator=lambda _: HarnessSubmissionValidation())
        assert proc.poll() is not None


def test_tool_requests_served_during_initialize_and_close(tmp_path: Path, monkeypatch) -> None:
    script = _write_sidecar(tmp_path)
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    monkeypatch.setenv("RPC_TEST_MODE", "init_and_close")
    monkeypatch.setenv("RPC_TEST_LOG_DIR", str(log_dir))

    recorded: list[tuple[str, str | None, str, str]] = []

    def handle_tool(req: HarnessToolRequest) -> dict:
        recorded.append((req.profile_id, req.turn_id, req.op, req.args["phase"]))
        return {"phase": req.args["phase"]}

    with HarnessClient(
        (sys.executable, "-u", str(script)),
        api_key="fixture-key",
        config=_remote_config(tmp_path),
        response_timeout_seconds=10,
        tool_handler=handle_tool,
    ):
        pass

    assert sorted(recorded) == [
        ("a", None, "open", "initialize_null"),
        ("a", None, "stat", "initialize_omitted"),
        ("a", None, "sync", "close"),
    ]
    report = json.loads((log_dir / "gen1_report.json").read_text())
    assert report["init_responses"]["init-tool-null"]["ok"] is True
    assert report["init_responses"]["init-tool-omitted"]["ok"] is True
    assert report["close_response"]["ok"] is True
    assert report["close_response"]["result"] == {"phase": "close"}


def test_cancel_sets_in_flight_event_and_is_idempotent(tmp_path: Path, monkeypatch) -> None:
    script = _write_sidecar(tmp_path)
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    monkeypatch.setenv("RPC_TEST_MODE", "cancel")
    monkeypatch.setenv("RPC_TEST_LOG_DIR", str(log_dir))

    handler_ops: list[str] = []

    def handle_tool(req: HarnessToolRequest) -> dict:
        handler_ops.append(req.op)
        (log_dir / "cancellable_started").write_text("1")
        was_cancelled = req.cancelled.wait(timeout=5.0)
        return {"cancelled": was_cancelled}

    t0 = time.monotonic()
    with HarnessClient(
        (sys.executable, "-u", str(script)),
        api_key="fixture-key",
        config=_remote_config(tmp_path),
        response_timeout_seconds=10,
        tool_handler=handle_tool,
    ) as client:
        results = client.run_turn((_turn(),), submission_validator=lambda _: HarnessSubmissionValidation())

    assert time.monotonic() - t0 < 3.0
    assert results[0].submission_status == "accepted"
    assert handler_ops == ["exec"]
    cancel_responses = json.loads((log_dir / "gen1_report.json").read_text())["cancel_responses"]
    assert cancel_responses["cancel-cmd-1"]["ok"] is True
    assert cancel_responses["cancel-cmd-1"]["result"] == {}
    assert cancel_responses["cancellable-1"]["ok"] is True
    assert cancel_responses["cancellable-1"]["result"] == {"cancelled": True}
    assert cancel_responses["cancel-cmd-idempotent"]["ok"] is True
    assert cancel_responses["cancel-cmd-idempotent"]["result"] == {}


def test_process_generation_binding_cancels_and_drops_late_tool_response(tmp_path: Path, monkeypatch) -> None:
    script = _write_sidecar(tmp_path)
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    monkeypatch.setenv("RPC_TEST_MODE", "proc_gen")
    monkeypatch.setenv("RPC_TEST_LOG_DIR", str(log_dir))

    gen1_cancelled: list[threading.Event] = []
    gen2_entered = threading.Event()
    gen1_send_finished = threading.Event()
    gen1_was_cancelled_at_gen2 = False

    def handle_tool(req: HarnessToolRequest) -> dict:
        nonlocal gen1_was_cancelled_at_gen2
        if req.args["gen"] == 1:
            gen1_cancelled.append(req.cancelled)
            (log_dir / "gen1_started").write_text("1")
            assert gen2_entered.wait(timeout=10.0)
            return {"late": "from-gen1"}
        gen1_was_cancelled_at_gen2 = bool(gen1_cancelled and gen1_cancelled[0].is_set())
        gen2_entered.set()
        assert gen1_send_finished.wait(timeout=5.0)
        return {"ok": "from-gen2"}

    client = HarnessClient(
        (sys.executable, "-u", str(script)),
        api_key="fixture-key",
        config=_remote_config(tmp_path),
        response_timeout_seconds=10,
        tool_handler=handle_tool,
        tool_workers=2,
    )
    orig_send_tool_payload = client._send_tool_payload

    def tracked_send_tool_payload(proc, proc_gen: int, payload: str) -> None:
        try:
            orig_send_tool_payload(proc, proc_gen, payload)
        finally:
            if proc_gen == 1:
                gen1_send_finished.set()

    monkeypatch.setattr(client, "_send_tool_payload", tracked_send_tool_payload)

    with client:
        results = client.run_turn(
            (_turn(),),
            submission_validator=lambda _: HarnessSubmissionValidation(),
            recovery_timeout_seconds=15,
        )

    assert len(results) == 1
    assert results[0].submission_status == "accepted"
    assert gen1_cancelled and gen1_cancelled[0].is_set()
    assert gen1_was_cancelled_at_gen2 is True
    assert gen1_send_finished.is_set()

    gen2_lines = [
        json.loads(line)
        for line in (log_dir / "gen2_stdin.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert all(frame.get("toolRequestId") != "gen1-late-tool" for frame in gen2_lines)
    assert all("from-gen1" not in json.dumps(frame) for frame in gen2_lines)
    gen2_report = json.loads((log_dir / "gen2_report.json").read_text())
    assert gen2_report["gen2_response"]["ok"] is True
    assert gen2_report["gen2_response"]["result"] == {"ok": "from-gen2"}


def test_pi_harness_config_golden_default_and_remote_validation(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture-secret")
    profile = HarnessProfile("research", Path("/resources/AGENTS.md"), agents_sha256="a" * 64)
    contract = _contract()

    default_cfg = PiHarnessConfig(
        artifact_root=tmp_path,
        base_url="https://provider.example/v1",
        model="test-model",
        profiles=(profile,),
        campaign_id="campaign-1",
        task_id="fixture",
        case_id="case-1",
        seed=1,
        submission_contract=contract,
        guest_runtime=TEST_GUEST_RUNTIME,
    )
    payload = default_cfg.initialize_payload()
    expected_default = {
        "artifactRoot": str(tmp_path),
        "taskId": "fixture",
        "caseId": "case-1",
        "seed": 1,
        "submissionContractJson": contract.canonical_json,
        "submissionContractSha256": contract.sha256,
        "profileSetSha256": default_cfg.profile_set_sha256,
        "profiles": [profile.to_dict()],
        "limits": HarnessLimits().to_dict(),
        "baseUrl": "https://provider.example/v1",
        "api": "openai-responses",
        "wireApi": "responses",
        "model": "test-model",
        "thinking": "off",
        "guestRuntime": TEST_GUEST_RUNTIME.to_dict(),
        "toolExtensions": [],
        "mcpServers": [],
        "networkPolicy": HarnessNetworkPolicy().to_dict(),
        "context7Enabled": True,
    }
    assert payload == expected_default
    assert list(payload.keys()) == list(expected_default.keys())
    assert "toolBackend" not in payload
    assert "remoteEnvironment" not in payload

    remote_no_env = PiHarnessConfig(
        artifact_root=tmp_path,
        base_url="https://provider.example/v1",
        model="test-model",
        profiles=(profile,),
        campaign_id="campaign-1",
        task_id="fixture",
        case_id="case-1",
        seed=1,
        submission_contract=contract,
        tool_backend="remote",
        context7_enabled=False,
        alignment={"builtinTools": ["read", "bash", "edit", "write"]},
    )
    remote_payload = remote_no_env.initialize_payload()
    assert remote_payload["toolBackend"] == "remote"
    assert "guestRuntime" not in remote_payload
    assert "remoteEnvironment" not in remote_payload
    assert remote_no_env.bootstrap_secrets() == {}

    remote_with_env = PiHarnessConfig(
        artifact_root=tmp_path,
        base_url="https://provider.example/v1",
        model="test-model",
        profiles=(profile,),
        campaign_id="campaign-1",
        task_id="fixture",
        case_id="case-1",
        seed=1,
        submission_contract=contract,
        tool_backend="remote",
        remote_environment={"provider": "cloud", "image": "agent:1", "layout": {"user": "ldmagent"}},
        context7_enabled=False,
        alignment={"builtinTools": ["read", "bash", "edit", "write"]},
    )
    remote_env_payload = remote_with_env.initialize_payload()
    assert remote_env_payload["toolBackend"] == "remote"
    assert remote_env_payload["remoteEnvironment"] == {
        "provider": "cloud",
        "image": "agent:1",
        "layout": {"user": "ldmagent"},
    }
    assert "guestRuntime" not in remote_env_payload

    with pytest.raises(ValueError, match="guest_runtime is required"):
        PiHarnessConfig(
            artifact_root=tmp_path,
            base_url="https://provider.example/v1",
            model="test-model",
            profiles=(profile,),
            campaign_id="campaign-1",
            task_id="fixture",
            case_id="case-1",
            seed=1,
            submission_contract=contract,
        )

    with pytest.raises(ValueError, match="guest_runtime must be None"):
        PiHarnessConfig(
            artifact_root=tmp_path,
            base_url="https://provider.example/v1",
            model="test-model",
            profiles=(profile,),
            campaign_id="campaign-1",
            task_id="fixture",
            case_id="case-1",
            seed=1,
            submission_contract=contract,
            guest_runtime=TEST_GUEST_RUNTIME,
            tool_backend="remote",
        )

    with pytest.raises(ValueError, match="remote_environment"):
        PiHarnessConfig(
            artifact_root=tmp_path,
            base_url="https://provider.example/v1",
            model="test-model",
            profiles=(profile,),
            campaign_id="campaign-1",
            task_id="fixture",
            case_id="case-1",
            seed=1,
            submission_contract=contract,
            guest_runtime=TEST_GUEST_RUNTIME,
            remote_environment={"provider": "cloud"},
        )

    with pytest.raises(ValueError, match="unsupported harness tool_backend"):
        PiHarnessConfig(
            artifact_root=tmp_path,
            base_url="https://provider.example/v1",
            model="test-model",
            profiles=(profile,),
            campaign_id="campaign-1",
            task_id="fixture",
            case_id="case-1",
            seed=1,
            submission_contract=contract,
            guest_runtime=TEST_GUEST_RUNTIME,
            tool_backend="invalid",
        )

    real_stat = container.os.stat
    monkeypatch.setattr(container.os, "getuid", lambda: 1001, raising=False)
    monkeypatch.setattr(container.os, "getgid", lambda: 1002, raising=False)
    monkeypatch.setattr(
        container.os,
        "stat",
        lambda path, *args, **kwargs: (
            SimpleNamespace(st_gid=108) if str(path) == "/dev/kvm" else real_stat(path, *args, **kwargs)
        ),
    )
    cmd_no_kvm = container.pi_sidecar_command(
        tmp_path / "artifacts",
        "pi-fixture:1",
        cache_root=tmp_path / "cache",
        kvm=False,
    )
    assert "--device" not in cmd_no_kvm
    assert "/dev/kvm" not in cmd_no_kvm
    assert "--group-add" not in cmd_no_kvm


def test_protocol_0_4_0_backward_compat_for_gondolin_and_rejected_for_remote(
    tmp_path: Path,
    monkeypatch,
) -> None:
    script = _write_sidecar(tmp_path)
    log_dir = tmp_path / "logs_gondolin"
    log_dir.mkdir()
    monkeypatch.setenv("RPC_TEST_MODE", "basic")
    monkeypatch.setenv("RPC_TEST_VERSION", "0.4.0")
    monkeypatch.setenv("RPC_TEST_LOG_DIR", str(log_dir))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture-secret")

    gondolin_cfg = PiHarnessConfig(
        artifact_root=tmp_path,
        base_url="https://provider.example/v1",
        model="test-model",
        profiles=(HarnessProfile("a", Path("/resources/AGENTS.md"), agents_sha256="a" * 64),),
        campaign_id="campaign-compat",
        task_id="fixture",
        case_id="case-1",
        seed=0,
        submission_contract=_contract(),
        guest_runtime=TEST_GUEST_RUNTIME,
    )
    with HarnessClient(
        (sys.executable, "-u", str(script)),
        api_key="fixture-key",
        config=gondolin_cfg,
        response_timeout_seconds=10,
    ) as client:
        results = client.run_turn((_turn(),), submission_validator=lambda _: HarnessSubmissionValidation())

    assert results[0].submission_status == "accepted"
    sent_frames = [
        json.loads(line)
        for line in (log_dir / "gen1_stdin.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert sent_frames
    assert all(frame["protocolVersion"] == "0.4.0" for frame in sent_frames)
    init_frame = next(frame for frame in sent_frames if frame["type"] == "initialize")
    assert "guestRuntime" in init_frame
    assert "toolBackend" not in init_frame
    assert "remoteEnvironment" not in init_frame

    remote_log_dir = tmp_path / "logs_remote"
    remote_log_dir.mkdir()
    monkeypatch.setenv("RPC_TEST_LOG_DIR", str(remote_log_dir))
    remote_client = HarnessClient(
        (sys.executable, "-u", str(script)),
        api_key="fixture-key",
        config=_remote_config(tmp_path),
        response_timeout_seconds=5,
        tool_handler=lambda _: {},
    )
    sent: list[dict] = []
    monkeypatch.setattr(remote_client, "_send_frame", sent.append)
    try:
        with pytest.raises(HarnessError, match="protocol version mismatch"):
            remote_client.start()
        assert sent == []
    finally:
        remote_client.close()
