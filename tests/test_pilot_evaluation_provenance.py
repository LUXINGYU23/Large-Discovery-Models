"""Provenance requirements for archived pilot-evaluation releases."""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace
from pathlib import Path

import pytest

from ldm_tts.pilot_evaluation import execution


def test_repository_state_uses_explicit_archive_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_git(*_args: object, **_kwargs: object) -> str:
        raise subprocess.CalledProcessError(128, "git")

    monkeypatch.setattr(execution, "_git", no_git)
    monkeypatch.setenv("LDM_PILOT_EVALUATION_COMMIT", "archive-commit")

    assert execution._repository_state() == {
        "commit": "archive-commit",
        "dirty": False,
        "source": "environment",
    }


def test_repository_state_rejects_unversioned_archive(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_git(*_args: object, **_kwargs: object) -> str:
        raise subprocess.CalledProcessError(128, "git")

    monkeypatch.setattr(execution, "_git", no_git)
    monkeypatch.delenv("LDM_PILOT_EVALUATION_COMMIT", raising=False)

    with pytest.raises(RuntimeError, match="LDM_PILOT_EVALUATION_COMMIT"):
        execution._repository_state()


def test_child_declares_provenance_without_method_or_directory_inference(tmp_path):
    root = tmp_path / "child"
    for pool in ("research", "audit"):
        path = root / "native" / pool / "receipt.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"campaignId": "campaign", "taskId": "fixture", "seed": 1,
            "limits": {}, "profiles": [{"profileId": pool}]}))
    (root / "harness_provenance.json").write_text(json.dumps({"schema_version": 1,
        "pools": {"proposals": ["native/research/receipt.json"], "review": ["native/audit/receipt.json"]}}))
    spec = SimpleNamespace(output_root=tmp_path, selection_protocol="final_submission")
    run = SimpleNamespace(run_dir=root, method="custom_review")
    entry = {}
    execution._mark_completed(entry, spec, run)
    assert entry["status"] == "completed"
    assert entry["harness"]["review"][0]["artifact"] == "child/native/audit/receipt.json"
    path = root / "native/audit/receipt.json"
    data = json.loads(path.read_text())
    data["seed"] = 2
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="identities differ"):
        execution._mark_completed({}, spec, run)


@pytest.mark.parametrize("task,method", [
    ("atomworld", "harness"), ("atomworld", "harness_public_audit"),
    ("atomworld", "ldm_harness_compiled"),
    ("reasyn", "ldm_harness"), ("reasyn", "ldm_harness_compiled"),
])
@pytest.mark.parametrize("tree", [False, True])
def test_task_reports_preserve_pool_topology_and_sample_identity(tmp_path, task, method, tree):
    roots = ("sample_000001", "sample_000000") if task == "atomworld" else ("",)
    has_policy = method in {"harness_public_audit", "ldm_harness_compiled"}
    research = ("main/manifest.json", "branches/round_0001/manifest.json",
                "branches/round_0002/manifest.json") if tree else ("manifest.json",)
    expected_paths = set()
    for sample in roots:
        paths = [tmp_path / "harness" / sample / name for name in research]
        if has_policy:
            paths.append(tmp_path / "policy_harness" / sample / "manifest.json")
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"campaignId": "campaign-" + sample, "taskId": task,
                "seed": 42, "caseId": sample, "limits": {}, "profiles": [{"profileId": "research"}]}))
            expected_paths.add(path.relative_to(tmp_path).as_posix())
    if task == "atomworld":
        from tasks.atomworld.core.reporting import project_result
        project_result(tmp_path, [{"sample_id": sample, "action_name": "fixture"} for sample in sorted(roots)],
            2, SimpleNamespace(state=SimpleNamespace(observations=[], next_round=4), summary={}),
            mock=True, dataset_manifest={"dataset_kind": "fixture"}, search_method=method)
    else:
        from tasks.reasyn.core.reporting import write_campaign_report
        (tmp_path / "budget.json").write_text("{}")
        write_campaign_report(SimpleNamespace(proposal_mode="harness", search_method=method,
            benchmark="reconstruction", mock=True), SimpleNamespace(run_dir=tmp_path, events=lambda: []), "CCO")
    pools = json.loads((tmp_path / "harness_provenance.json").read_text())["pools"]
    assert len(pools) == len(research) + has_policy
    assert all(len(paths) == len(roots) for paths in pools.values())
    assert [path for paths in pools.values() for path in paths] == list(dict.fromkeys(
        path for paths in pools.values() for path in paths))
    assert {path for paths in pools.values() for path in paths} == expected_paths
    entry = {}
    spec, run = SimpleNamespace(output_root=tmp_path), SimpleNamespace(run_dir=tmp_path)
    execution._mark_completed(entry, spec, run)
    assert entry["status"] == "completed"
    for receipts in entry["harness"].values():
        assert [r["campaign_id"] for r in receipts] == ["campaign-" + sample for sample in sorted(roots)]
    if len(pools) > 1:
        path = tmp_path / next(reversed(pools.values()))[0]
        manifest = json.loads(path.read_text())
        manifest["campaignId"] = "wrong-sample"
        path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="identities differ"):
            execution._mark_completed({}, spec, run)


def test_harness_provenance_keeps_only_redacted_release_fields(tmp_path: Path) -> None:
    run_dir = tmp_path / "campaigns" / "case" / "harness" / "seed_0"
    manifest_path = run_dir / "harness" / "manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        json.dumps(
            {
                "backend": "pi",
                "baseUrl": "https://provider.example/v1",
                "model": "research-model",
                "thinking": "max",
                "profiles": [{"profileId": "direct_research"}],
                "mcpServers": [
                    {"serverId": "literature", "secretSources": []}
                ],
                "limits": {"toolCallBudgets": {"web_search": 4}},
                "internal_secret": "must-not-be-copied",
            }
        ),
        encoding="utf-8",
    )

    provenance = execution._harness_manifest_provenance(manifest_path, tmp_path)

    assert provenance["model"] == "research-model"
    assert provenance["profiles"] == [{"profileId": "direct_research"}]
    assert provenance["mcp_servers"] == [
        {"serverId": "literature", "secretSources": []}
    ]
    assert provenance["tool_call_budgets"] == {"web_search": 4}
    assert "must-not-be-copied" not in repr(provenance)


@pytest.mark.parametrize("proposal_profiles", [1, 2, 4, 6])
def test_compiled_harness_provenance_validates_the_dual_pool_identity(
    tmp_path: Path,
    proposal_profiles: int,
) -> None:
    run_dir = tmp_path / "campaigns" / "case" / "ldm_harness_compiled" / "seed_0"
    _write_harness_manifest(
        run_dir / "harness" / "manifest.json",
        case_id="case-1",
        profiles=proposal_profiles,
        contract_id="candidates",
    )
    _write_harness_manifest(
        run_dir / "policy_harness" / "manifest.json",
        case_id="case-1:optimization_policy",
        profiles=1,
        contract_id="optimization_policy",
    )

    provenance = execution._compiled_harness_provenance(run_dir, tmp_path)

    assert provenance["topology"] == "dual_pool"
    assert len(provenance["proposal"]["profiles"]) == proposal_profiles
    assert provenance["proposal"]["case_id"] == "case-1"
    assert provenance["policy"]["case_id"] == "case-1:optimization_policy"
    assert provenance["proposal"]["wire_api"] == "responses"
    assert provenance["policy"]["submission_contract"]["contractId"] == (
        "optimization_policy"
    )


def test_compiled_harness_provenance_allows_independent_providers_but_checks_campaign(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "campaigns" / "case" / "ldm_harness_compiled" / "seed_0"
    _write_harness_manifest(
        run_dir / "harness" / "manifest.json",
        case_id="case-1",
        profiles=4,
        contract_id="candidates",
    )
    _write_harness_manifest(
        run_dir / "policy_harness" / "manifest.json",
        case_id="wrong:optimization_policy",
        profiles=1,
        contract_id="optimization_policy",
    )

    path = run_dir / "policy_harness" / "manifest.json"
    policy = json.loads(path.read_text())
    policy.update(backend="another-backend", model="policy-model", thinking="high",
                  baseUrl="https://policy.example", wireApi="another-protocol")
    path.write_text(json.dumps(policy))
    provenance = execution._compiled_harness_provenance(run_dir, tmp_path)
    assert provenance["policy"]["model"] == "policy-model"
    assert provenance["policy"]["case_id"] == "wrong:optimization_policy"
    policy["campaignId"] = "another-campaign"
    path.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match="campaign"):
        execution._compiled_harness_provenance(run_dir, tmp_path)


def _write_harness_manifest(
    path: Path,
    *,
    case_id: str,
    profiles: int,
    contract_id: str,
) -> None:
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "protocolVersion": "1.2.3",
                "campaignId": "campaign-1",
                "taskId": "fixture",
                "caseId": case_id,
                "seed": 0,
                "backend": "pi",
                "baseUrl": "https://provider.example/v1",
                "wireApi": "responses",
                "model": "research-model",
                "thinking": "max",
                "profileSetSha256": "a" * 64,
                "profiles": [
                    {"profileId": f"profile-{index}"} for index in range(profiles)
                ],
                "guestRuntime": {
                    "imageRef": "fixture:latest",
                    "manifestSha256": "b" * 64,
                },
                "submissionContract": {"contractId": contract_id},
                "mcpServers": [],
                "limits": {"toolCallBudgets": {"web_search": 8}},
            }
        ),
        encoding="utf-8",
    )


@pytest.mark.parametrize("profiles", [[], [{"profileId": "a"}, {"profileId": "a"}]])
def test_harness_provenance_rejects_empty_or_duplicate_profiles(tmp_path: Path, profiles) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"limits": {}, "profiles": profiles}), encoding="utf-8")
    with pytest.raises(ValueError, match="profiles|profile IDs"):
        execution._harness_manifest_provenance(path, tmp_path)


@pytest.mark.parametrize("already_complete", [False, True])
def test_provenance_failure_is_persisted_for_new_and_resumed_children(
    tmp_path: Path, monkeypatch, already_complete,
) -> None:
    spec = SimpleNamespace(output_root=tmp_path, selection_protocol="best_so_far")
    run = execution._EvaluationRun("case", "ldm_harness_compiled", 0, tmp_path / "campaign")
    manifest = {"runs": {}, "state": "running"}
    plan = {"command_display": "fixture", "contract_sha256": "a", "contract_profile": None}
    calls = 0
    def complete(_path):
        nonlocal calls
        calls += 1
        return already_complete or calls > 1
    monkeypatch.setattr(execution, "_child_complete", complete)
    monkeypatch.setattr(execution, "preflight_plan", lambda _: None)
    monkeypatch.setattr(execution, "run_plan", lambda _: 0)
    with pytest.raises(ValueError, match="lacks its manifest"):
        execution._run_child(manifest, spec, run, plan, resume=already_complete)
    saved = json.loads((tmp_path / "evaluation_manifest.json").read_text())
    assert saved["state"] == saved["runs"][run.key]["status"] == "failed"
    assert saved["runs"][run.key]["error"]["type"] == "ValueError"


def test_harness_provenance_archives_remote_backend_and_keeps_local_keys_unchanged(tmp_path: Path) -> None:
    local_manifest = tmp_path / "local" / "manifest.json"
    _write_harness_manifest(
        local_manifest,
        case_id="case-local",
        profiles=1,
        contract_id="candidates",
    )
    local_prov = execution._harness_manifest_provenance(local_manifest, tmp_path)
    assert "tool_backend" not in local_prov
    assert "remote_environment" not in local_prov

    remote_manifest = tmp_path / "remote" / "manifest.json"
    remote_manifest.parent.mkdir(parents=True)
    remote_env = {
        "provider": "delta",
        "profile": "task-cpu",
        "image": "delta-nucleobench:v1",
        "layout": {"user": "ldmagent", "readonly": "permissions", "egress": "open", "hide_platform_dirs": False},
        "transport": "process",
    }
    remote_manifest.write_text(
        json.dumps(
            {
                "protocolVersion": "0.5.0",
                "campaignId": "campaign-remote",
                "taskId": "nucleobench",
                "caseId": "case-remote",
                "seed": 1,
                "backend": "pi",
                "baseUrl": "https://provider.example/v1",
                "wireApi": "responses",
                "model": "research-model",
                "thinking": "medium",
                "profileSetSha256": "a" * 64,
                "profiles": [{"profileId": "research_01"}],
                "toolBackend": "remote",
                "remoteEnvironment": remote_env,
                "submissionContract": {"contractId": "candidates"},
                "mcpServers": [],
                "limits": {"toolCallBudgets": {"web_search": 4}},
                "internal_secret": "do-not-copy",
            }
        ),
        encoding="utf-8",
    )
    remote_prov = execution._harness_manifest_provenance(remote_manifest, tmp_path)
    assert remote_prov["tool_backend"] == "remote"
    assert remote_prov["remote_environment"] == remote_env
    assert remote_prov["guest_runtime"] is None
    assert "do-not-copy" not in repr(remote_prov)
