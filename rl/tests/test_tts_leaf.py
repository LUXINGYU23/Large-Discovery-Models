import json
from dataclasses import asdict
from pathlib import Path

import pytest

from ldm_rl.tts.instructions import BRANCH_REQUIREMENTS, BRANCH_ROLES, MAIN_INSTRUCTIONS
from ldm_rl.tts.leaf import classify_leaf, read_submission, render_leaf_message


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def turn_root(root, profile="leaf_a", turn="turn_a"):
    return root / "sessions" / profile / "turns" / turn


def provider(root, *, profile="leaf_a", turn="turn_a", calls):
    turn_dir = turn_root(root, profile, turn)
    turn_dir.mkdir(parents=True, exist_ok=True)
    events = []
    for index, (status, payload) in enumerate(calls, 1):
        request_id = f"{turn}-provider-{index}"
        if status == "transport":
            events.append({"type": "provider_transport_error", "requestId": request_id, "message": payload})
        else:
            name = f"provider/{request_id}.response.bin"
            write_json(turn_dir / name, payload)
            events.append(
                {
                    "type": "provider_exchange",
                    "requestId": request_id,
                    "response": {"status": status, "artifact": name},
                }
            )
    (turn_dir / "provider_index.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


def recovery(root, *, profile="leaf_a", turn="turn_a", continuations=0, failure=None):
    write_json(
        turn_root(root, profile, turn) / "history-recovery.json",
        {
            "continuations": continuations,
            "failure": {"message": failure, "compactionId": None} if failure else None,
        },
    )


def session(root, entries, *, profile="leaf_a", parent_entries=()):
    def write_jsonl(path, records):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")

    write_jsonl(root / "fork-sources" / profile / "session.jsonl", parent_entries)
    write_jsonl(root / "sessions" / profile / "pi-session" / "session.jsonl", [*parent_entries, *entries])


def commit(root, artifacts=(), *, profile="leaf_a", turn="turn_a"):
    write_json(
        root / "turns" / turn / "turn_committed.json",
        {
            "submissionStatus": "accepted",
            "submittedArtifacts": list(artifacts),
            "replayed": False,
        },
    )


def artifact(profile, turn, index, relative_path, content):
    return {
        "pathPointer": f"/candidates/{index}",
        "relativePath": relative_path,
        "snapshotPath": f"sessions/{profile}/turns/{turn}/attempts/0003/artifacts/artifact-{index:02}.json",
        "sizeBytes": len(content),
        "sha256": "unused",
    }


SUCCESS = {"status": "completed", "output": []}


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("accepted", ("ok", None)),
        ("provider", ("infra_failure", "provider_error")),
        ("timeout", ("policy_failure", "timeout")),
        ("overflow", ("policy_failure", "context_overflow")),
        ("rejected", ("policy_failure", "rejected")),
        ("no_submission", ("policy_failure", "no_submission")),
        ("unknown", ("infra_failure", "unknown")),
    ],
)
def test_seven_classification_cases(tmp_path, case, expected):
    if case == "accepted":
        commit(tmp_path)
    elif case == "provider":
        provider(tmp_path, calls=[(500, {"error": {"message": "server error"}})])
    else:
        calls = [(200, SUCCESS)]
        if case == "overflow":
            calls.append((400, {"error": {"code": "context_length_exceeded"}}))
        provider(tmp_path, calls=calls)
        if case == "timeout":
            recovery(tmp_path, failure="Session wall-time limit reached: 1800s; explicit repair is required")
        elif case == "rejected":
            (turn_root(tmp_path) / "attempts" / "0001").mkdir(parents=True)
        elif case == "no_submission":
            recovery(tmp_path, continuations=2, failure="Submission recovery exhausted")
    result = classify_leaf(tmp_path, "leaf_a", "turn_a", None)
    assert (result.status, result.failure) == expected
    assert result.submission == []
    assert result.resumed is False


def test_batch_error_is_not_attributed_to_other_leaf(tmp_path):
    provider(tmp_path, profile="leaf_a", turn="turn_a", calls=[(500, {"error": "server_error"})])
    provider(tmp_path, profile="leaf_b", turn="turn_b", calls=[(200, SUCCESS)])
    recovery(tmp_path, profile="leaf_b", turn="turn_b", failure="Session wall-time limit reached: 1800s")
    error = "leaf_a turn_a provider server_error 500"
    a = classify_leaf(tmp_path, "leaf_a", "turn_a", error)
    b = classify_leaf(tmp_path, "leaf_b", "turn_b", error)
    assert (a.status, a.failure) == ("infra_failure", "provider_error")
    assert (b.status, b.failure) == ("policy_failure", "timeout")


@pytest.mark.parametrize(
    "last", [(500, {"error": "oops"}), (401, {"error": "unauthorized"}), ("transport", "ECONNRESET")]
)
def test_last_provider_failure_after_success(tmp_path, last):
    provider(tmp_path, calls=[(200, SUCCESS), last])
    result = classify_leaf(tmp_path, "leaf_a", "turn_a", None)
    assert (result.status, result.failure) == ("infra_failure", "provider_error")


def test_leaf_specific_harness_error_and_accepted_precedence(tmp_path):
    provider(tmp_path, calls=[(200, SUCCESS)])
    assert classify_leaf(tmp_path, "leaf_a", "turn_a", "turn_a ECONNRESET").failure == "provider_error"
    assert classify_leaf(tmp_path, "leaf_a", "turn_a", "turn_b ECONNRESET").failure == "unknown"
    commit(tmp_path)
    assert classify_leaf(tmp_path, "leaf_a", "turn_a", "turn_a ECONNRESET").status == "ok"


def test_read_submission_keeps_duplicates_and_turn_relative_paths(tmp_path):
    artifacts = [
        artifact("leaf_a", "turn_a", i, name, body)
        for i, (name, body) in enumerate(
            [
                ("same.json", b"first"),
                ("other.json", b"second"),
                ("same.json", b"third"),
            ]
        )
    ]
    for item, content in zip(artifacts, (b"first", b"second", b"third"), strict=True):
        path = tmp_path / item["snapshotPath"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    commit(tmp_path, artifacts)
    result = read_submission(tmp_path, "leaf_a", "turn_a")
    assert [x["ordinal"] for x in result] == [0, 1, 2]
    assert [x["relative_path"] for x in result] == ["same.json", "other.json", "same.json"]
    assert [x["size_bytes"] for x in result] == [5, 6, 5]
    assert [(turn_root(tmp_path) / x["file"]).read_bytes() for x in result] == [b"first", b"second", b"third"]
    assert asdict(classify_leaf(tmp_path, "leaf_a", "turn_a", None))["submission"] == result


def test_resumption_and_inherited_messages(tmp_path):
    prompt = "Continue the interrupted turn from your existing research and files. The history and submission"
    parent = {"type": "message", "id": "parent", "message": {"role": "user", "content": prompt}}
    session(tmp_path, [], parent_entries=[parent])
    commit(tmp_path)
    assert not classify_leaf(tmp_path, "leaf_a", "turn_a", None).resumed
    session(
        tmp_path,
        [
            {
                "type": "message",
                "id": "own",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": prompt}],
                },
            }
        ],
        parent_entries=[parent],
    )
    assert classify_leaf(tmp_path, "leaf_a", "turn_a", None).resumed


def test_no_submission_requires_no_submission_tool_call(tmp_path):
    provider(tmp_path, calls=[(200, SUCCESS)])
    recovery(tmp_path, continuations=2)
    session(
        tmp_path,
        [
            {
                "type": "message",
                "id": "m",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "toolCall", "name": "submit_candidates", "arguments": {}},
                    ],
                },
            }
        ],
    )
    assert classify_leaf(tmp_path, "leaf_a", "turn_a", None).failure == "unknown"


def test_render_message_prefix_and_observations():
    first = "Task {literal}.\n\n## Current state\nState.\n"
    result = render_leaf_message(
        first,
        role="challenge",
        current_instruction="Investigate.",
        parent_id="main_1",
        node_selection_rule="latest_main",
        history_from_seq=0,
        history_to_seq=14,
        new_observations=[{"i": i, "value": "测试"} for i in range(14)],
        requirements=["One.", "Two."],
    )
    assert result.startswith(first)
    assert "- Role: challenge. Investigate." in result
    assert "- Parent node: main_1 (selected by latest_main)." in result
    assert "- Measurements added since your parent node (0..14):" in result
    lines = [json.loads(line) for line in result.splitlines() if line.startswith("{")]
    assert [item["i"] for item in lines] == list(range(2, 14))
    assert result.endswith("- One.\n- Two.\n")


def test_instructions_use_public_inputs_and_four_roles():
    assert [role for role, _ in BRANCH_ROLES] == [
        "main",
        "competitive_alternative",
        "reconsider",
        "challenge",
    ]
    assert "under /workspace/inputs/" in MAIN_INSTRUCTIONS
    assert "task history tool" not in " ".join(BRANCH_REQUIREMENTS)


@pytest.mark.parametrize("api", ["anthropic-messages", "google-generative-ai"])
def test_native_stream_without_submission_is_policy_failure(tmp_path, api):
    campaign = tmp_path / "campaign"
    root = campaign / "harness/branches/round_0001"
    write_json(campaign / "run.json", {"api": api, "model": "fake", "context_window": 262144})
    turn_dir = turn_root(root)
    response = turn_dir / "provider/response.bin"
    response.parent.mkdir(parents=True)
    response.write_bytes((Path(__file__).parent / "fixtures/wire" / api / "01-text-tool.bin").read_bytes())
    event = {"type": "provider_exchange", "requestId": "turn_a-provider-1",
             "response": {"status": 200, "artifact": "provider/response.bin",
                          "headers": {"content-type": "text/event-stream"}}}
    (turn_dir / "provider_index.jsonl").write_text(json.dumps(event) + "\n")
    recovery(root, continuations=2, failure="Submission recovery exhausted")
    result = classify_leaf(root, "leaf_a", "turn_a", None)
    assert (result.status, result.failure) == ("policy_failure", "no_submission")


@pytest.mark.parametrize("api", ["anthropic-messages", "google-generative-ai"])
def test_native_context_overflow_is_policy_failure(tmp_path, api):
    campaign = tmp_path / "campaign"
    root = campaign / "harness/branches/round_0001"
    write_json(campaign / "run.json", {"api": api, "model": "fake", "context_window": 262144})
    turn_dir = turn_root(root)
    folder = turn_dir / "provider"
    folder.mkdir(parents=True)
    fixture = Path(__file__).parent / "fixtures/wire" / api
    (folder / "ok.bin").write_bytes((fixture / "01-text-tool.bin").read_bytes())
    (folder / "overflow.bin").write_bytes((fixture / "04-overflow.bin").read_bytes())
    events = [
        {"type": "provider_exchange", "requestId": "turn_a-provider-1",
         "response": {"status": 200, "artifact": "provider/ok.bin", "headers": {"content-type": "text/event-stream"}}},
        {"type": "provider_exchange", "requestId": "turn_a-provider-2",
         "response": {"status": 400, "artifact": "provider/overflow.bin", "headers": {"content-type": "application/json"}}},
    ]
    (turn_dir / "provider_index.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    result = classify_leaf(root, "leaf_a", "turn_a", None)
    assert (result.status, result.failure) == ("policy_failure", "context_overflow")


def test_tool_backend_sync_failure_overrides_attempts_and_missing_provider(tmp_path):
    provider(tmp_path, calls=[(200, SUCCESS)])
    (turn_root(tmp_path) / "attempts" / "0001").mkdir(parents=True)
    write_json(turn_root(tmp_path) / "tool_backend.json", {"synced": False, "error": "sync failed"})
    result = classify_leaf(tmp_path, "leaf_a", "turn_a", None)
    assert (result.status, result.failure) == ("infra_failure", "env_error")
    assert result.submission == []

    # When synced is True and attempts exist without a commit, classification remains rejected.
    write_json(turn_root(tmp_path) / "tool_backend.json", {"synced": True, "sync": {"files": 1, "bytes": 10}})
    rejected = classify_leaf(tmp_path, "leaf_a", "turn_a", None)
    assert (rejected.status, rejected.failure) == ("policy_failure", "rejected")


def test_tool_backend_open_failure_classified_as_env_error(tmp_path):
    write_json(turn_root(tmp_path) / "tool_backend.json", {"synced": False, "error": "sandbox create failed"})
    result = classify_leaf(tmp_path, "leaf_a", "turn_a", "tool backend open failed")
    assert (result.status, result.failure) == ("infra_failure", "env_error")
    assert result.submission == []


def test_harness_infra_error_classifies_uncommitted_leaf_without_affecting_committed_or_synced_siblings(tmp_path):
    from ldm_tts.harness import HarnessInfraError

    infra_exc = HarnessInfraError("tool backend sync failed")

    # Uncommitted leaf with no tool_backend.json -> env_error.
    provider(tmp_path, profile="leaf_a", turn="turn_a", calls=[(200, SUCCESS)])
    res_a = classify_leaf(tmp_path, "leaf_a", "turn_a", infra_exc)
    assert (res_a.status, res_a.failure) == ("infra_failure", "env_error")

    # Committed sibling leaf -> stays ok.
    commit(tmp_path, profile="leaf_b", turn="turn_b")
    res_b = classify_leaf(tmp_path, "leaf_b", "turn_b", infra_exc)
    assert (res_b.status, res_b.failure) == ("ok", None)

    # Uncommitted sibling leaf whose tool_backend synced cleanly -> keeps its policy classification.
    provider(tmp_path, profile="leaf_c", turn="turn_c", calls=[(200, SUCCESS)])
    recovery(tmp_path, profile="leaf_c", turn="turn_c", failure="Session wall-time limit reached: 1800s")
    write_json(turn_root(tmp_path, profile="leaf_c", turn="turn_c") / "tool_backend.json", {"synced": True})
    res_c = classify_leaf(tmp_path, "leaf_c", "turn_c", infra_exc)
    assert (res_c.status, res_c.failure) == ("policy_failure", "timeout")


def test_empty_turn_artifacts_on_sidecar_crash_classified_as_env_error(tmp_path):
    result = classify_leaf(
        tmp_path,
        "leaf_a",
        "turn_a",
        "harness sidecar exited before declaring a release version",
    )
    assert (result.status, result.failure) == ("infra_failure", "env_error")
    assert result.submission == []
