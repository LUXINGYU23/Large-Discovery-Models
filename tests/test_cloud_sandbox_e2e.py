"""End-to-end cloud sandbox regression and gated real-Docker integration tests.

Covers:
1. Permanent zero-Docker end-to-end regression using real NucleoBench
   `sequence_context.mjs` (`get_task_context`, `get_measured_history`,
   `compile_candidate_panel`), real `HarnessRuntime`, real `RemoteToolHost`
   and `SandboxPolicyExecutor` over `FakeSandboxProvider` executing real
   `harnesses/pi/policy_runner.py`, 1+3 research tree inheritance of both
   `.ldm-resources/` and `.web-evidence/` across all 4 leaves,
   `PolicyInfraError` / `HarnessInfraError` abort-without-fallback + clean
   resume, `runner.py` top-level `sandbox:` + `pilot_evaluation` provenance.
2. Permanent local Gondolin zero-regression assertions across `runner.py`,
   `HarnessRuntime.from_args()`, and all six Pi tasks.
3. Gated H20 real `DockerSandbox` + real `harnesses/pi/dist/main.js`
   (`process` transport) + real `sequence_context.mjs` + 1+3 tree +
   `ldm_harness_compiled` (`LDM_E2E_DOCKER_SMOKE=1` +
   `LDM_SANDBOX_DOCKER_IMAGE`), verifying zero leaked containers.
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import urllib.request
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from ldm_tts.cli import runner
from ldm_tts.contracts import EvaluationResult, Observation
from ldm_tts.engine.expansion import ExpansionRequest
from ldm_tts.engine.run_store import CampaignRuntime
from ldm_tts.harness import (
    DockerPolicyExecutor,
    DockerSidecarTransport,
    HarnessInfraError,
    HarnessLimits,
    HarnessProfile,
    HarnessRuntime,
    HarnessSubmissionContract,
    PolicyInfraError,
    ProcessSidecarTransport,
    SandboxPolicyExecutor,
)
from ldm_tts.harness.mcp import ResolvedHarnessMcpConfig
from ldm_tts.harness.pi import PiGuestRuntime, PiHarnessConfig
from ldm_tts.harness.protocol import HARNESS_PROTOCOL_VERSION, HarnessToolRequest
from ldm_tts.harness.research_runtime import write_fork_provenance
from ldm_tts.harness.runtime import RUNTIME_CONFIG_ENV, YAML_SANDBOX_ENV
from ldm_tts.harness.tool_host import RemoteToolHost
from ldm_tts.optimization import BOObservation, BOPrediction
from ldm_tts.pilot_evaluation import execution as pilot_execution
from ldm_tts.sandbox import (
    ExecResult,
    FakeSandboxProvider,
    LedgerProvider,
    SandboxCreateError,
    SandboxSpec,
    TaskLayout,
    load_runtime_config,
)
from ldm_tts.sandbox.ledger import reap as reap_ledger
from tasks.nucleobench.core import harness_runtime as nucleo_runtime
from tasks.nucleobench.core.candidate import NucleoBenchCandidateDomain, make_start_candidate
from tasks.nucleobench.core.hamming_gp import HammingGPUCBConfig
from tasks.nucleobench.core.mock import MOCK_CONTEXT, build_mock_task_spec
from tasks.nucleobench.core.oracles.official import PreparedCase
from tasks.nucleobench.core.provider import ProviderSettings
from tasks.nucleobench.core.research import write_measured_history
from tasks.nucleobench.core.workflow_args import parse_args as nucleo_parse_args

REPO_ROOT = Path(__file__).resolve().parents[1]
NUCLEO_SEQUENCE_EXT = (
    REPO_ROOT / "tasks" / "nucleobench" / "resources" / "harness" / "tools" / "sequence_context.mjs"
)

VALID_POLICY_SOURCE = """POLICY_API_VERSION = 1
CAPABILITIES = {"prior_mean": 1, "ldm_weights": 1}

import numpy as np


def compute_prior_mean(history_features, history_utilities, query_features, context):
    return np.sum(query_features, axis=1) * 0.25


def choose_ldm_weights(context):
    return {"stage": "explore", "alpha": 0.75, "eta": 1.25}
"""

_BRANCH_PLACEMENTS_BY_ROLE: dict[str, tuple[int, str]] = {
    "main": (2, "C"),
    "competitive_alternative": (2, "G"),
    "reconsider": (4, "T"),
    "challenge": (6, "C"),
}

_WEB_EVIDENCE_REL = "literature_note.md"
_WEB_EVIDENCE_BODY = "# Archived literature note\nPromoter GC balance stabilizes expression.\n"
_RESEARCH_NOTE_BODY = "# Main research synthesis\nRetain both main and rival hypotheses.\n"


# ---------------------------------------------------------------------------
# Protocol 0.5.0 lightweight Python sidecar for permanent zero-Docker E2E
# ---------------------------------------------------------------------------

_PROTO_050_SIDECAR_SCRIPT = r'''
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

NODE_BIN = os.environ["LDM_E2E_NODE_BIN"]
EXT_PATH = os.environ["LDM_E2E_NUCLEO_EXT"]
POLICY_SOURCE = os.environ["LDM_E2E_POLICY_SOURCE"]
WEB_REL = os.environ["LDM_E2E_WEB_REL"]
WEB_BODY = os.environ["LDM_E2E_WEB_BODY"]
RESEARCH_BODY = os.environ["LDM_E2E_RESEARCH_BODY"]
BRANCH_PLACEMENTS = json.loads(os.environ["LDM_E2E_BRANCH_PLACEMENTS"])
FAIL_INFRA = os.environ.get("LDM_E2E_FAIL_INFRA") == "1"

_tool_seq = 0
_artifact_root: Path | None = None
_init_frame: dict = {}


def send(frame: dict) -> None:
    sys.stdout.write(json.dumps(frame, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def recv() -> dict:
    line = sys.stdin.readline()
    if not line:
        raise EOFError("stdin closed")
    return json.loads(line)


def rpc(common: dict, profile_id: str, turn_id: str, op: str, args: dict) -> dict:
    global _tool_seq
    _tool_seq += 1
    req_id = f"{common['requestId']}-tool-{_tool_seq:06d}"
    send({
        "type": "tool_exec_request",
        **common,
        "toolRequestId": req_id,
        "profileId": profile_id,
        "turnId": turn_id,
        "op": op,
        "args": args,
    })
    resp = recv()
    assert resp["type"] == "tool_exec_response", resp
    assert resp["toolRequestId"] == req_id, resp
    if not resp["ok"]:
        err = resp["error"]
        raise RuntimeError(f"tool {op} failed ({err.get('code')}): {err.get('message')}")
    return resp["result"]


def run_nucleo_tool(host_ws: Path, tool_name: str, params: dict) -> dict:
    js = """
import { pathToFileURL } from "node:url";
const extPath = process.argv[1];
const toolName = process.argv[2];
const params = JSON.parse(process.argv[3]);
const cwd = process.argv[4];
const { default: load } = await import(pathToFileURL(extPath).href);
const tools = new Map();
load({ registerTool: (tool) => tools.set(tool.name, tool) });
const tool = tools.get(toolName);
if (!tool) throw new Error("missing tool: " + toolName);
const out = await tool.execute("e2e", params, undefined, undefined, { cwd });
process.stdout.write(JSON.stringify(out.details));
"""
    proc = subprocess.run(
        [NODE_BIN, "--input-type=module", "-e", js, EXT_PATH, tool_name, json.dumps(params), str(host_ws)],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)


def submission_record(submission: dict, artifacts: list[dict]) -> tuple[str, str]:
    body = json.dumps({"artifacts": artifacts, "submission": submission}, sort_keys=True, separators=(",", ":"))
    return body, hashlib.sha256(body.encode("utf-8")).hexdigest()


def snapshot_remote_artifact(
    common: dict,
    profile_id: str,
    turn_id: str,
    relative_path: str,
    pointer: str,
) -> dict:
    assert _artifact_root is not None
    remote_path = f"/workspace/{relative_path}"
    st = rpc(common, profile_id, turn_id, "stat", {"path": remote_path})
    assert st["type"] == "file" and st["realpath"] == remote_path, st
    raw = base64.b64decode(rpc(common, profile_id, turn_id, "read_file", {"path": remote_path})["dataBase64"])
    snap_path = _artifact_root / "sessions" / profile_id / "turns" / turn_id / "artifacts" / relative_path
    snap_path.parent.mkdir(parents=True, exist_ok=True)
    snap_path.write_bytes(raw)
    return {
        "pathPointer": pointer,
        "relativePath": relative_path,
        "snapshotPath": snap_path.relative_to(_artifact_root).as_posix(),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "sizeBytes": len(raw),
    }


def validate_submission(
    common: dict,
    profile_id: str,
    turn_id: str,
    submission: dict,
    artifacts: list[dict],
) -> tuple[dict, str, str]:
    sub_json, digest = submission_record(submission, artifacts)
    send({
        "type": "submission_validation_requested",
        **common,
        "validationId": f"{turn_id}-val-1",
        "profileId": profile_id,
        "turnId": turn_id,
        "attemptIndex": 1,
        "submission": submission,
        "artifacts": artifacts,
        "submissionJson": sub_json,
        "submissionDigest": digest,
    })
    decision = recv()
    assert decision["type"] == "submission_validation_result", decision
    assert decision["submissionDigest"] == digest
    return decision, sub_json, digest


send({"type": "ready", "protocolVersion": "0.5.0"})

for line in sys.stdin:
    frame = json.loads(line)
    common = {
        "requestId": frame["requestId"],
        "protocolVersion": frame["protocolVersion"],
        "campaignId": frame["campaignId"],
    }
    ftype = frame["type"]
    if ftype == "bootstrap_secret":
        send({"type": "secret_bootstrapped", **common})
    elif ftype == "initialize":
        _init_frame = frame
        _artifact_root = Path(frame["artifactRoot"])
        _artifact_root.mkdir(parents=True, exist_ok=True)
        fork_sources = frame.get("forkSources") or {}
        for prof in frame["profiles"]:
            pid = prof["profileId"]
            sess_dir = _artifact_root / "sessions" / pid
            ws = sess_dir / "workspace"
            if pid in fork_sources and not (sess_dir / "fork.json").exists():
                src = _artifact_root / "fork-sources" / pid
                shutil.copytree(src / "workspace", ws, dirs_exist_ok=True)
                shutil.copyfile(src / "session.jsonl", sess_dir / "session.jsonl")
                (sess_dir / "fork.json").write_text(json.dumps(fork_sources[pid]), encoding="utf-8")
            else:
                ws.mkdir(parents=True, exist_ok=True)
                (ws / ".ldm-resources").mkdir(parents=True, exist_ok=True)
                (ws / ".web-evidence").mkdir(parents=True, exist_ok=True)
        submission_contract = json.loads(frame["submissionContractJson"])
        manifest = {
            "protocolVersion": frame["protocolVersion"],
            "campaignId": frame["campaignId"],
            "taskId": frame["taskId"],
            "caseId": frame["caseId"],
            "seed": frame["seed"],
            "backend": "pi",
            "baseUrl": frame["baseUrl"],
            "wireApi": frame.get("wireApi", "responses"),
            "model": frame["model"],
            "thinking": frame.get("thinking", "off"),
            "profiles": frame["profiles"],
            "limits": frame["limits"],
            "submissionContract": submission_contract,
            "mcpServers": frame.get("mcpServers", []),
            "toolBackend": frame.get("toolBackend", "gondolin"),
        }
        if "remoteEnvironment" in frame:
            manifest["remoteEnvironment"] = frame["remoteEnvironment"]
        (_artifact_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        send({
            "type": "initialized",
            **common,
            "profiles": [p["profileId"] for p in frame["profiles"]],
            "manifest": "manifest.json",
        })
    elif ftype == "run_turn":
        assert _artifact_root is not None
        if FAIL_INFRA:
            send({
                "type": "error",
                **common,
                "error": {
                    "code": "infra_error",
                    "message": "simulated remote sandbox open failure",
                    "turnUsage": [
                        {
                            "profileId": item["profileId"],
                            "turnId": item["turnId"],
                            "usage": {"providerCalls": 1, "toolCalls": {}, "artifactBytes": 0},
                        }
                        for item in frame["turns"]
                    ],
                },
            })
            continue

        contract_tool = json.loads(_init_frame["submissionContractJson"])["toolName"]
        turns_out = []
        for item in frame["turns"]:
            pid = item["profileId"]
            tid = item["turnId"]
            rel_ws = f"sessions/{pid}/workspace"
            host_ws = _artifact_root / rel_ws
            host_ws.mkdir(parents=True, exist_ok=True)

            rpc(common, pid, tid, "open", {
                "workspace": rel_ws,
                "readOnly": ["/workspace/.ldm-resources", "/workspace/.web-evidence"],
            })

            if contract_tool == "submit_research":
                # Execute REAL NucleoBench sequence_context.mjs tools on host -> exportData()
                ctx_details = run_nucleo_tool(host_ws, "get_task_context", {})
                hist_details = run_nucleo_tool(host_ws, "get_measured_history", {})
                for exported in (ctx_details["guest_file"], hist_details["guest_file"]):
                    rel_res = exported["path"].removeprefix("/workspace/.ldm-resources/")
                    raw_res = (host_ws / ".ldm-resources" / rel_res).read_bytes()
                    rpc(common, pid, tid, "put_resource", {
                        "root": ".ldm-resources",
                        "relativePath": rel_res,
                        "dataBase64": base64.b64encode(raw_res).decode("ascii"),
                    })
                # Archive web evidence on host and push via put_resource(.web-evidence)
                web_host = host_ws / ".web-evidence" / WEB_REL
                web_host.parent.mkdir(parents=True, exist_ok=True)
                web_host.write_text(WEB_BODY, encoding="utf-8")
                rpc(common, pid, tid, "put_resource", {
                    "root": ".web-evidence",
                    "relativePath": WEB_REL,
                    "dataBase64": base64.b64encode(WEB_BODY.encode("utf-8")).decode("ascii"),
                })
                # Verify both resources are readable inside remote sandbox & write research.md
                ctx_guest = ctx_details["guest_file"]["path"]
                check_cmd = (
                    f"test -r {ctx_guest} && test -r /workspace/.web-evidence/{WEB_REL} && "
                    f"cat {ctx_guest} && printf '|WEB|' && cat /workspace/.web-evidence/{WEB_REL}"
                )
                ex = rpc(common, pid, tid, "exec", {"command": check_cmd, "cwd": "/workspace"})
                assert ex["exitCode"] == 0, ex
                out_text = base64.b64decode(ex["outputBase64"]).decode("utf-8")
                assert "mock_utility" in out_text and WEB_BODY.strip() in out_text, out_text
                rpc(common, pid, tid, "write_file", {
                    "path": "/workspace/research.md",
                    "dataBase64": base64.b64encode(RESEARCH_BODY.encode("utf-8")).decode("ascii"),
                })
                submission = {"brief": "Synthesized sequence context and literature notes."}
                artifacts = []
            elif contract_tool == "submit_candidates":
                # Verify parent .ldm-resources/, .web-evidence/, and research.md inherited into THIS leaf sandbox!
                verify_cmd = (
                    "set -e; "
                    "ls /workspace/.ldm-resources/research/*.json >/dev/null; "
                    f"cat /workspace/.web-evidence/{WEB_REL}; "
                    "printf '|RES|'; "
                    "cat /workspace/research.md"
                )
                ex = rpc(common, pid, tid, "exec", {"command": verify_cmd, "cwd": "/workspace"})
                assert ex["exitCode"] == 0, ex
                out_text = base64.b64decode(ex["outputBase64"]).decode("utf-8")
                assert WEB_BODY.strip() in out_text and RESEARCH_BODY.strip() in out_text, out_text

                # Determine branch role from turn message
                msg_json = json.loads(item["message"].split("\n\n", 1)[1])
                role = msg_json["research_branch"]["role"]
                start_pos, base = BRANCH_PLACEMENTS[role]
                designs_payload = {
                    "designs": [
                        {
                            "placements": [{"start": start_pos, "bases": base}],
                            "change_summary": f"Branch {role} edit at position {start_pos} to {base}.",
                            "rationale": f"Role {role} tests position {start_pos} substitution.",
                        }
                    ]
                }
                rpc(common, pid, tid, "mkdir", {"path": "/workspace/sub"})
                rpc(common, pid, tid, "write_file", {
                    "path": "/workspace/sub/designs.json",
                    "dataBase64": base64.b64encode(json.dumps(designs_payload).encode("utf-8")).decode("ascii"),
                })
                # Pre-pull /workspace/sub/designs.json from remote sandbox to host workspace
                pulled = base64.b64decode(
                    rpc(common, pid, tid, "read_file", {"path": "/workspace/sub/designs.json"})["dataBase64"]
                )
                host_designs = host_ws / "sub" / "designs.json"
                host_designs.parent.mkdir(parents=True, exist_ok=True)
                host_designs.write_bytes(pulled)

                # Run REAL NucleoBench sequence_context.mjs compile_candidate_panel on host
                compiled = run_nucleo_tool(
                    host_ws,
                    "compile_candidate_panel",
                    {"designs_path": "/workspace/sub/designs.json"},
                )
                assert compiled["artifact_path"] == "candidates.json" and compiled["candidate_count"] == 1, compiled

                # Post-push compiled candidates.json back to remote /workspace/candidates.json
                cand_bytes = (host_ws / "candidates.json").read_bytes()
                rpc(common, pid, tid, "write_file", {
                    "path": "/workspace/candidates.json",
                    "dataBase64": base64.b64encode(cand_bytes).decode("ascii"),
                })
                submission = {"artifact_path": "candidates.json"}
                artifacts = [snapshot_remote_artifact(common, pid, tid, "candidates.json", "/artifact_path")]
            elif contract_tool == "submit_optimization_policy":
                rpc(common, pid, tid, "write_file", {
                    "path": "/workspace/optimization_policy.py",
                    "dataBase64": base64.b64encode(POLICY_SOURCE.encode("utf-8")).decode("ascii"),
                })
                submission = {"action": "replace", "artifact_path": "optimization_policy.py"}
                artifacts = [
                    snapshot_remote_artifact(common, pid, tid, "optimization_policy.py", "/artifact_path")
                ]
            else:
                raise RuntimeError(f"unsupported contract tool: {contract_tool}")

            decision, sub_json, digest = validate_submission(common, pid, tid, submission, artifacts)
            session_file = _artifact_root / "sessions" / pid / "session.jsonl"
            session_file.parent.mkdir(parents=True, exist_ok=True)
            with session_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"turnId": tid, "profileId": pid}) + "\n")

            rpc(common, pid, tid, "sync", {})
            rpc(common, pid, tid, "release", {"turnId": tid})

            turns_out.append({
                "profileId": pid,
                "sessionId": f"sess-{pid}",
                "turnId": tid,
                "roundIndex": item["roundIndex"],
                "historyFromSeq": item["historyFromSeq"],
                "historyToSeq": item["historyToSeq"],
                "historyDigest": item["historyDigest"],
                "inputDigest": item["inputDigest"],
                "replayed": False,
                "submissionStatus": "accepted" if decision["decision"] == "accept" else "rejected",
                "submissionId": f"{tid}-sub-1",
                "submissionJson": sub_json,
                "submissionDigest": digest,
                "submission": submission,
                "submittedArtifacts": artifacts,
                "validationErrors": decision["errors"],
                "usage": {"providerCalls": 2, "toolCalls": {"bash": 1}, "artifactBytes": 64},
                "toolBudget": {},
                "artifacts": {
                    "turn": f"sessions/{pid}/turns/{tid}",
                    "session": session_file.relative_to(_artifact_root).as_posix(),
                },
            })
        send({"type": "turn_committed", **common, "turns": turns_out})
    elif ftype == "close":
        send({"type": "closed", **common})
        break
    else:
        send({"type": "error", **common, "error": {"message": f"unknown frame: {ftype}"}})
'''


class _LightweightProcessTransport(ProcessSidecarTransport):
    """ProcessSidecarTransport launching the lightweight protocol-0.5.0 Python sidecar."""

    def __init__(
        self,
        script_path: Path,
        *,
        node_bin: str,
        fail_infra_flag: dict[str, bool],
    ) -> None:
        super().__init__(harness_dir=REPO_ROOT / "harnesses" / "pi", node=node_bin)
        self._script_path = script_path
        self._fail_infra_flag = fail_infra_flag

    def command(
        self,
        artifact_root: Path,
        *,
        mounts: Any,
        environment: Any,
        cache_root: Path | None = None,
    ) -> list[str]:
        del cache_root
        artifact_root = Path(artifact_root).resolve()
        artifact_root.mkdir(parents=True, exist_ok=True)
        remapped_env: dict[str, str] = {}
        mount_map = {container: Path(host).resolve() for host, container, _ in mounts}
        mount_map.setdefault("/artifacts", artifact_root)
        for key, value in dict(environment).items():
            mapped = str(value)
            for container_prefix, host_target in sorted(
                mount_map.items(), key=lambda kv: len(kv[0]), reverse=True
            ):
                if mapped == container_prefix:
                    mapped = str(host_target)
                    break
                if mapped.startswith(container_prefix + "/"):
                    mapped = str(host_target / mapped[len(container_prefix) + 1 :])
                    break
            remapped_env[str(key)] = mapped

        remapped_env.update({
            "LDM_E2E_NODE_BIN": self.node,
            "LDM_E2E_NUCLEO_EXT": str(NUCLEO_SEQUENCE_EXT.resolve()),
            "LDM_E2E_POLICY_SOURCE": VALID_POLICY_SOURCE,
            "LDM_E2E_WEB_REL": _WEB_EVIDENCE_REL,
            "LDM_E2E_WEB_BODY": _WEB_EVIDENCE_BODY,
            "LDM_E2E_RESEARCH_BODY": _RESEARCH_NOTE_BODY,
            "LDM_E2E_BRANCH_PLACEMENTS": json.dumps(_BRANCH_PLACEMENTS_BY_ROLE),
            "LDM_E2E_FAIL_INFRA": "1" if self._fail_infra_flag["fail"] else "0",
        })
        env_args = [f"{k}={v}" for k, v in sorted(remapped_env.items())]
        return ["env", *env_args, sys.executable, "-u", str(self._script_path)]


def _nucleo_e2e_runtime_config(
    *,
    provider_type: str,
    image: str,
    ledger_path: Path,
    node_bin: str = "node",
) -> dict[str, Any]:
    provider_name = "delta" if provider_type == "delta_cli" else "local_docker"
    provider_cfg: dict[str, Any] = (
        {"type": "delta_cli", "cli_bin": "delta-cli", "bypass_proxy": False}
        if provider_type == "delta_cli"
        else {"type": "docker", "docker_bin": "docker", "docker_host": "", "caps": []}
    )
    return {
        "mode": "remote_sandbox",
        "sidecar": {
            "transport": "process",
            "harness_dir": str((REPO_ROOT / "harnesses" / "pi").resolve()),
            "node": node_bin,
        },
        "sandbox": {
            "provider": provider_name,
            "profile": "task-cpu",
            "policy_profile": "policy-cpu",
            "ledger": str(ledger_path),
            "providers": {provider_name: provider_cfg},
            "profiles": {
                "task-cpu": {"cpu": 2, "memory": "2Gi", "gpu": 0, "max_life_min": 30, "ready_timeout_sec": 300},
                "policy-cpu": {"cpu": 1, "memory": "1Gi", "gpu": 0, "max_life_min": 15, "ready_timeout_sec": 300},
            },
            "images": {
                provider_name: {
                    "default": image,
                    "policy_runner": image,
                    "nucleobench": image,
                }
            },
            "layout": {
                "user": "ldmagent",
                "readonly": "permissions",
                "egress": "open",
                "hide_platform_dirs": False,
            },
        },
        "policy_executor": {
            "backend": "sandbox",
            "timeout_seconds": 30,
        },
    }


def _seed_initial_observation(domain: NucleoBenchCandidateDomain) -> Observation:
    del domain
    start_cand = make_start_candidate(MOCK_CONTEXT)
    return Observation(
        round_idx=0,
        candidate=start_cand,
        evaluation=EvaluationResult(
            candidate_id=start_cand.candidate_id,
            status="succeeded",
            metrics={"utility": -1.0, "energy": 1.0},
        ),
    )


def _nucleo_compiled_args(
    config_path: Path,
    run_dir: Path,
    *,
    timeout_seconds: int = 180,
) -> argparse.Namespace:
    return nucleo_parse_args([
        "--search-method", "ldm_harness_compiled",
        "--proposal-mode", "none",
        "--iterations", "2",
        "--evaluations-per-round", "1",
        "--proposal-samples", "4",
        "--harness-candidates-per-session", "1",
        "--harness-thinking", "off",
        "--no-harness-context7",
        "--harness-tool-budget", "web_search=0",
        "--harness-tool-budget", "web_fetch=0",
        "--policy-tool-budget", "web_search=0",
        "--policy-tool-budget", "web_fetch=0",
        "--harness-wall-time-seconds", str(timeout_seconds),
        "--harness-response-timeout", str(timeout_seconds),
        "--harness-runtime-config", str(config_path),
        "--out-dir", str(run_dir.parent),
        "--run-name", run_dir.name,
    ])


# ---------------------------------------------------------------------------
# 1. Permanent zero-Docker end-to-end regression
# ---------------------------------------------------------------------------


def test_cloud_sandbox_e2e_nucleobench_1plus3_compiled_policy_and_fault_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero-Docker E2E: real sequence_context.mjs + 1+3 tree + SandboxPolicyExecutor + fault recovery."""
    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("Node.js is required to execute real NucleoBench sequence_context.mjs")
    version_out = subprocess.run([node_bin, "--version"], check=True, capture_output=True, text=True).stdout
    parts = [int(p) for p in version_out.strip().lstrip("v").split(".")[:2]]
    if tuple(parts) < (22, 15):
        pytest.skip("Node.js >= 22.15 is required")

    sidecar_script = tmp_path / "proto050_sidecar.py"
    sidecar_script.write_text(_PROTO_050_SIDECAR_SCRIPT, encoding="utf-8")

    ledger_path = tmp_path / "sandbox_ledger.jsonl"
    raw_provider = FakeSandboxProvider(platform_uid="u99")
    tracked_provider = LedgerProvider(raw_provider, "delta", ledger_path, owner="e2e-zero-docker")

    fail_infra_flag = {"fail": False}
    cfg_dict = _nucleo_e2e_runtime_config(
        provider_type="delta_cli",
        image="fake-nucleobench-cpu:v1",
        ledger_path=ledger_path,
        node_bin=node_bin,
    )
    cfg_path = tmp_path / "runtime.json"
    cfg_path.write_text(json.dumps(cfg_dict), encoding="utf-8")
    parsed_cfg = load_runtime_config(cfg_path)

    transport = _LightweightProcessTransport(
        sidecar_script,
        node_bin=node_bin,
        fail_infra_flag=fail_infra_flag,
    )
    shared_runtime = HarnessRuntime(parsed_cfg, transport=transport, provider=tracked_provider)
    monkeypatch.setattr(HarnessRuntime, "from_args", classmethod(lambda cls, *_a, **_kw: shared_runtime))

    run_dir = tmp_path / "campaigns" / "mock_dna" / "ldm_harness_compiled" / "seed_0"
    args = _nucleo_compiled_args(cfg_path, run_dir, timeout_seconds=30)
    campaign_runtime = CampaignRuntime.open(
        run_dir,
        task="nucleobench",
        config={"search_method": "ldm_harness_compiled"},
        task_spec=build_mock_task_spec(),
        budget_limits={"outer_iterations": 4, "harness_turns": 20, "policy_harness_turns": 10},
    )
    prepared = PreparedCase(context=MOCK_CONTEXT, model_artifact=tmp_path / "mock.bin", model_init_args={})
    provider_settings = ProviderSettings(
        base_url="http://127.0.0.1:9/v1",
        model="fake-model",
        api_key="test-key",
    )
    mcp = ResolvedHarnessMcpConfig(servers=(), named_secrets={})
    gp_cfg = HammingGPUCBConfig()
    domain = NucleoBenchCandidateDomain(MOCK_CONTEXT)
    initial_obs = _seed_initial_observation(domain)

    try:
        with ExitStack() as stack:
            # --- Stage A: 1+3 Research Tree with real sequence_context.mjs ---
            expander = nucleo_runtime.open_proposals(
                args,
                campaign_runtime,
                provider_settings,
                prepared,
                mcp,
                stack=stack,
                benchmark_clock=None,
                gp_config=gp_cfg,
            )
            request = ExpansionRequest(
                round_idx=1,
                reservoir_size=4,
                observations=(initial_obs,),
            )
            expanded = expander.expand(request)

            # Verify 1+3 tree produced 4 valid, distinct candidates compiled by real sequence_context.mjs
            assert len(expanded.proposals) == 4
            assert expanded.metadata["sampling_mode"] == "main_research_round_forks"
            assert raw_provider.sandboxes == {}  # all 1 main + 4 branch sandboxes released!

            # Verify parent main_research exported both .ldm-resources/research/*.json & .web-evidence/
            main_ws = run_dir / "harness" / "main" / "sessions" / "main_research" / "workspace"
            exported_research = sorted((main_ws / ".ldm-resources" / "research").glob("*.json"))
            assert len(exported_research) >= 2
            assert (main_ws / ".web-evidence" / _WEB_EVIDENCE_REL).read_text(encoding="utf-8") == _WEB_EVIDENCE_BODY
            assert (main_ws / "research.md").read_text(encoding="utf-8") == _RESEARCH_NOTE_BODY
            # Platform directories must NEVER leak onto host workspace
            assert not (main_ws / "delta_logs").exists()
            assert not (main_ws / "u99").exists()

            # Verify ALL 4 branch leaves inherited parent .ldm-resources/ & .web-evidence/ verbatim
            branch_root = run_dir / "harness" / "branches" / "round_0001"
            fork_plan = json.loads((branch_root / "fork-plan.json").read_text(encoding="utf-8"))
            assert len(fork_plan["assignments"]) == 4
            assert (branch_root / "panel.json").is_file()
            assert (branch_root / "tree.json").is_file()
            for assignment in fork_plan["assignments"]:
                leaf_ws = branch_root / "sessions" / assignment["profile_id"] / "workspace"
                assert (leaf_ws / ".web-evidence" / _WEB_EVIDENCE_REL).read_text(encoding="utf-8") == _WEB_EVIDENCE_BODY
                assert (leaf_ws / "research.md").read_text(encoding="utf-8") == _RESEARCH_NOTE_BODY
                for src_file in exported_research:
                    dst_file = leaf_ws / ".ldm-resources" / "research" / src_file.name
                    assert dst_file.read_bytes() == src_file.read_bytes()
                compiled_file = leaf_ws / "candidates.json"
                assert compiled_file.is_file()
                compiled_json = json.loads(compiled_file.read_text(encoding="utf-8"))
                assert len(compiled_json["candidates"]) == 1

            # --- Stage B: Compiled Policy with SandboxPolicyExecutor + Fault Abort & Resume ---
            admitted = []
            for proposal in expanded.proposals:
                cand = domain.admit(proposal)
                assert hasattr(cand, "candidate_id")
                admitted.append(cand)
            write_measured_history(run_dir / "harness", (initial_obs,), MOCK_CONTEXT)

            policy_adapter, policy_controller = nucleo_runtime.open_policy(
                args,
                campaign_runtime,
                provider_settings,
                prepared,
                mcp,
                stack=stack,
                benchmark_clock=None,
                gp_config=gp_cfg,
            )
            assert isinstance(policy_controller.executor, SandboxPolicyExecutor)

            # Build real PolicyRoundInput for NucleoBench
            from tasks.nucleobench.core.hamming_gp import NucleotideHammingEncoder

            seq_encoder = NucleotideHammingEncoder(MOCK_CONTEXT)
            hist_vec = seq_encoder.encode(initial_obs.candidate)
            bo_history = (
                BOObservation.scalar(
                    initial_obs.candidate.candidate_id,
                    -1.0,
                    hist_vec.values,
                    feature_version=hist_vec.version,
                    metadata={"round_idx": 0},
                ),
            )
            representations = {cand.candidate_id: seq_encoder.encode(cand) for cand in admitted}
            baseline_preds = [
                BOPrediction.scalar(
                    cand.candidate_id,
                    mean=-0.5,
                    std=0.2,
                    acquisition_score=-0.3,
                )
                for cand in admitted
            ]
            round_input = policy_adapter.build_selection_round(
                round_index=1,
                history=bo_history,
                candidates=admitted,
                representations=representations,
                q0=np.full(len(admitted), 0.25, dtype=float),
                baseline_predictions=baseline_preds,
                valid_proposal_occurrences=len(admitted),
            )

            policy_root = run_dir / "policy_harness"
            round_result_file = policy_root / "rounds" / "round_001" / "result.json"

            # Fault 1: PolicyInfraError during SandboxPolicyExecutor -> abort without runtime_fallback!
            # Inject create failure ONLY for SandboxPolicyExecutor (key="policy-...") so the policy
            # agent opens its tool sandbox, writes optimization_policy.py, and triggers validation.
            def _fail_policy_exec_create(spec: Any) -> str | None:
                if str(getattr(spec, "key", "")).startswith("policy-"):
                    raise SandboxCreateError("simulated cloud quota error", retryable=False)
                return None

            raw_provider.on_create = _fail_policy_exec_create
            with pytest.raises(PolicyInfraError, match="simulated cloud quota error"):
                policy_controller.resolve(round_input)
            raw_provider.on_create = None
            assert not round_result_file.exists()
            assert not (policy_root / "active_policy.json").exists()
            # Policy agent's open sandbox is cleaned up when ExitStack closes the client.
        assert raw_provider.sandboxes == {}

        # Fault 2: HarnessInfraError from sidecar -> abort without runtime_fallback!
        fail_infra_flag["fail"] = True
        with ExitStack() as stack_infra:
            _, controller_infra = nucleo_runtime.open_policy(
                args,
                campaign_runtime,
                provider_settings,
                prepared,
                mcp,
                stack=stack_infra,
                benchmark_clock=None,
                gp_config=gp_cfg,
            )
            with pytest.raises(HarnessInfraError, match="simulated remote sandbox open failure"):
                controller_infra.resolve(round_input)
        fail_infra_flag["fail"] = False
        assert not round_result_file.exists()
        assert not (policy_root / "active_policy.json").exists()
        assert raw_provider.sandboxes == {}

        # Clean Resume: fresh HarnessClient + PolicyResearchController on same policy_root succeeds!
        with ExitStack() as stack_resume:
            _, controller_resume = nucleo_runtime.open_policy(
                args,
                campaign_runtime,
                provider_settings,
                prepared,
                mcp,
                stack=stack_resume,
                benchmark_clock=None,
                gp_config=gp_cfg,
            )
            compiled_policy = controller_resume.resolve(round_input)
            assert compiled_policy.source == "artifact"
            assert compiled_policy.degraded is False
            assert compiled_policy.stage == "explore"
            assert compiled_policy.alpha == pytest.approx(0.75)
            assert compiled_policy.eta == pytest.approx(1.25)
            assert compiled_policy.history_prior_mean.shape == (1,)
            assert compiled_policy.query_prior_mean.shape == (4,)
            assert np.isfinite(compiled_policy.history_prior_mean).all()
            assert np.isfinite(compiled_policy.query_prior_mean).all()

        assert round_result_file.is_file()
        saved_round = json.loads(round_result_file.read_text(encoding="utf-8"))
        assert saved_round["status"] == "accepted"
        assert saved_round["action"] == "replace"
        assert saved_round["degraded"] is False
        assert (policy_root / "active_policy.json").is_file()
        assert raw_provider.sandboxes == {}
        assert len(raw_provider.killed) == len(raw_provider.created_specs) - 1  # minus the 1 failed create
        assert reap_ledger(ledger_path, {"delta": raw_provider}) == []

        # --- Stage C: Provenance archival via pilot_evaluation ---
        write_fork_provenance(run_dir / "harness", compiled_policy=True)
        entry: dict[str, Any] = {}
        pilot_execution._mark_completed(
            entry,
            SimpleNamespace(output_root=tmp_path, selection_protocol="best_so_far"),
            SimpleNamespace(run_dir=run_dir, method="ldm_harness_compiled"),
        )
        assert entry["status"] == "completed"
        for pool_name in ("main_research", "proposal_round_0001", "policy"):
            pool_manifest = entry["harness"][pool_name][0]
            assert pool_manifest["protocol_version"] == HARNESS_PROTOCOL_VERSION
            assert pool_manifest["tool_backend"] == "remote"
            assert pool_manifest["remote_environment"]["provider"] == "delta"
            assert pool_manifest["remote_environment"]["image"] == "fake-nucleobench-cpu:v1"
    finally:
        raw_provider.close()


def test_cloud_sandbox_runner_yaml_precedence_and_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify runner.py top-level sandbox: injection, --dry-run redaction, and strict 4-tier priority."""
    env_cfg = tmp_path / "env_runtime.json"
    yaml_cfg = tmp_path / "yaml_runtime.json"
    cli_cfg = tmp_path / "cli_runtime.json"
    for path, image in (
        (env_cfg, "img-from-env:v1"),
        (yaml_cfg, "img-from-yaml:v1"),
        (cli_cfg, "img-from-cli:v1"),
    ):
        path.write_text(
            json.dumps(
                _nucleo_e2e_runtime_config(
                    provider_type="delta_cli",
                    image=image,
                    ledger_path=tmp_path / f"{path.stem}.jsonl",
                )
            ),
            encoding="utf-8",
        )

    exp_yaml = tmp_path / "exp.json"
    exp_yaml.write_text(
        json.dumps({
            "name": "nucleo_cloud_test",
            "task": "nucleobench",
            "mode": "mock",
            "sandbox": str(yaml_cfg),
            "args": {"mock": True},
        }),
        encoding="utf-8",
    )
    plan = runner.build_plan(runner.load_config(exp_yaml), exp_yaml)
    assert plan["env_overrides"][YAML_SANDBOX_ENV] == str(yaml_cfg)

    # Inline sandbox mapping with URL password must be redacted in plan_for_json
    inline_exp = tmp_path / "inline.json"
    inline_cfg = _nucleo_e2e_runtime_config(
        provider_type="docker",
        image="img-inline:v1",
        ledger_path=tmp_path / "inline.jsonl",
    )
    inline_cfg["sandbox"]["providers"]["local_docker"]["docker_host"] = "tcp://user:topsecret@127.0.0.1:2375"
    inline_exp.write_text(
        json.dumps({
            "name": "nucleo_inline_test",
            "task": "nucleobench",
            "mode": "mock",
            "sandbox": inline_cfg,
            "args": {"mock": True},
        }),
        encoding="utf-8",
    )
    inline_plan = runner.build_plan(runner.load_config(inline_exp), inline_exp)
    public_plan = runner.plan_for_json(inline_plan)
    assert "topsecret" not in json.dumps(public_plan)
    assert "***" in public_plan["env_overrides"][YAML_SANDBOX_ENV]

    # Strict 4-tier priority: CLI > YAML sandbox: > LDM_HARNESS_RUNTIME_CONFIG > default
    monkeypatch.setenv(RUNTIME_CONFIG_ENV, str(env_cfg))
    rt_env = HarnessRuntime.from_args(None, env={RUNTIME_CONFIG_ENV: str(env_cfg)})
    assert rt_env.config.sandbox.images["delta"]["nucleobench"] == "img-from-env:v1"

    rt_yaml = HarnessRuntime.from_args(None, env={**plan["env_overrides"], RUNTIME_CONFIG_ENV: str(env_cfg)})
    assert rt_yaml.config.sandbox.images["delta"]["nucleobench"] == "img-from-yaml:v1"

    cli_args = SimpleNamespace(harness_runtime_config=cli_cfg)
    rt_cli = HarnessRuntime.from_args(cli_args, env={**plan["env_overrides"], RUNTIME_CONFIG_ENV: str(env_cfg)})
    assert rt_cli.config.sandbox.images["delta"]["nucleobench"] == "img-from-cli:v1"


# ---------------------------------------------------------------------------
# 2. Permanent local Gondolin zero-regression assertions
# ---------------------------------------------------------------------------


def test_local_gondolin_zero_regression_across_runner_and_six_pi_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no new config/flags/env, runner, HarnessRuntime, and all 6 Pi tasks stay on local Gondolin."""
    monkeypatch.delenv(RUNTIME_CONFIG_ENV, raising=False)
    monkeypatch.delenv(YAML_SANDBOX_ENV, raising=False)

    # Default HarnessRuntime is local Gondolin + Docker transport (kvm=True) + DockerPolicyExecutor
    default_rt = HarnessRuntime.from_args(None)
    assert default_rt.is_remote_sandbox is False
    assert default_rt.config.mode == "local_gondolin"
    assert isinstance(default_rt.transport, DockerSidecarTransport)
    assert default_rt.transport.kvm is True
    assert default_rt.config.policy_executor.backend == "docker"
    assert default_rt.config.policy_executor.timeout_seconds == 10
    executor = default_rt.build_policy_executor(task_id="nucleobench", image="ldm-pi-harness:latest")
    assert isinstance(executor, DockerPolicyExecutor)
    assert executor.timeout_seconds == 10

    # Runner without `sandbox:` does not inject LDM_HARNESS_YAML_SANDBOX
    local_cfg = tmp_path / "local.json"
    local_cfg.write_text(
        json.dumps({"name": "local_only", "task": "nucleobench", "mode": "mock", "args": {"mock": True}}),
        encoding="utf-8",
    )
    local_plan = runner.build_plan(runner.load_config(local_cfg), local_cfg)
    assert YAML_SANDBOX_ENV not in local_plan["env_overrides"]

    # All 6 Pi task parsers keep runtime flags SUPPRESSED by default and resolve to local Gondolin
    from tasks.alphabench.ldm_task.procedure import parse_args as alphabench_parse
    from tasks.atomworld.core.workflow_args import parse_args as atomworld_parse
    from tasks.iron_mind.core.workflow_args import parse_args as iron_mind_parse
    from tasks.reasyn.core.workflow_args import parse_args as reasyn_parse
    from tasks.synthonbench.core.workflow_args import parse_args as synthonbench_parse

    for task_name, parser_fn, argv in (
        ("nucleobench", nucleo_parse_args, []),
        ("iron_mind", iron_mind_parse, []),
        ("synthonbench", synthonbench_parse, []),
        ("reasyn", reasyn_parse, []),
        ("atomworld", atomworld_parse, ["--mock"]),
        ("alphabench", alphabench_parse, []),
    ):
        parsed = parser_fn(argv)
        assert "harness_runtime_config" not in vars(parsed), task_name
        assert "harness_sidecar_transport" not in vars(parsed), task_name
        rt = HarnessRuntime.from_args(parsed)
        assert rt.is_remote_sandbox is False, task_name
        assert isinstance(rt.transport, DockerSidecarTransport), task_name
        assert rt.transport.kvm is True, task_name
        pol = rt.build_policy_executor(task_id=task_name, image="ldm-pi-harness:latest")
        assert isinstance(pol, DockerPolicyExecutor), task_name

    # AtomWorld preserves original public_context.mjs in default Docker mode and uses
    # public_context_process.mjs only under process sidecar transport.
    from tasks.atomworld.core import harness_runtime as atomworld_runtime

    aw_default_args = atomworld_parse(["--mock", "--llm-url", "http://127.0.0.1:1/v1", "--llm-model-name", "m"])
    aw_captured: list[PiHarnessConfig] = []

    class _CaptureClient:
        def __init__(self, _command, *, config, **_kwargs):
            aw_captured.append(config)

    monkeypatch.setattr(atomworld_runtime, "HarnessClient", _CaptureClient)
    atomworld_runtime.create_client(
        aw_default_args, tmp_path / "aw_local", {"sample_id": "s1"}, campaign_id="camp-aw"
    )
    assert aw_captured[-1].tool_extensions[0].path == Path("/resources/tools/public_context.mjs")

    fake_harness_dir = tmp_path / "fake_pi"
    (fake_harness_dir / "dist").mkdir(parents=True)
    for rel in ("dist/main.js", "dist/policy-mcp.js", "dist/sidecar-resolve.js", "policy_runner.py"):
        (fake_harness_dir / rel).write_text("// stub\n", encoding="utf-8")
    aw_proc_dict = _nucleo_e2e_runtime_config(
        provider_type="delta_cli",
        image="fake-atomworld:v1",
        ledger_path=tmp_path / "aw.jsonl",
    )
    aw_proc_dict["sidecar"]["harness_dir"] = str(fake_harness_dir)
    aw_proc_cfg = tmp_path / "aw_proc.json"
    aw_proc_cfg.write_text(json.dumps(aw_proc_dict), encoding="utf-8")
    aw_proc_args = atomworld_parse([
        "--mock",
        "--llm-url", "http://127.0.0.1:1/v1",
        "--llm-model-name", "m",
        "--harness-runtime-config", str(aw_proc_cfg),
    ])
    atomworld_runtime.create_client(
        aw_proc_args, tmp_path / "aw_proc", {"sample_id": "s1"}, campaign_id="camp-aw-proc"
    )
    assert aw_captured[-1].tool_extensions[0].path.name == "public_context_process.mjs"

    # Decision #5: remote mode rejects sol_pi while gondolin retains it
    digest = "a" * 64
    base_contract = HarnessSubmissionContract(
        contract_id="cand",
        tool_name="submit_cand",
        payload_schema={"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"], "additionalProperties": False},
    )
    base_profile = HarnessProfile("p1", Path("/resources/AGENTS.md"), (), digest, ())
    guest_rt = PiGuestRuntime("ldm/test:0123456789ab", digest, "2G", "session_overlay")
    gondolin_with_solpi = PiHarnessConfig(
        artifact_root=Path("/artifacts"),
        profiles=(base_profile,),
        campaign_id="c1",
        task_id="nucleobench",
        case_id="case1",
        seed=0,
        submission_contract=base_contract,
        limits=HarnessLimits(wall_time_seconds=60),
        base_url="http://127.0.0.1:1/v1",
        model="m",
        guest_runtime=guest_rt,
        sol_pi={"version": 1, "actionFusion": True},
    )
    assert gondolin_with_solpi.initialize_payload()["solPi"] == {"version": 1, "actionFusion": True}

    with pytest.raises(ValueError, match="remote tool_backend does not support sol_pi"):
        PiHarnessConfig(
            artifact_root=Path("/artifacts"),
            profiles=(base_profile,),
            campaign_id="c1",
            task_id="nucleobench",
            case_id="case1",
            seed=0,
            submission_contract=base_contract,
            limits=HarnessLimits(wall_time_seconds=60),
            base_url="http://127.0.0.1:1/v1",
            model="m",
            tool_backend="remote",
            guest_runtime=None,
            sol_pi={"version": 1, "actionFusion": True},
        )


# ---------------------------------------------------------------------------
# 3. Gated real H20 DockerSandbox + real harnesses/pi/dist/main.js E2E
# ---------------------------------------------------------------------------


def _responses_tool_sse(seq: int, name: str, arguments: dict[str, Any]) -> bytes:
    args_json = json.dumps(arguments, separators=(",", ":"))
    item = {
        "type": "function_call",
        "id": f"fc_{seq}",
        "call_id": f"call_{seq}",
        "name": name,
        "arguments": args_json,
        "status": "completed",
    }
    usage = {
        "input_tokens": 12,
        "output_tokens": 8,
        "total_tokens": 20,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    }
    events = [
        {"type": "response.created", "response": {"id": f"resp_{seq}", "status": "in_progress", "output": []}},
        {"type": "response.output_item.added", "output_index": 0, "item": {**item, "arguments": ""}},
        {"type": "response.function_call_arguments.done", "output_index": 0, "arguments": args_json},
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": "response.completed", "response": {"id": f"resp_{seq}", "status": "completed", "output": [item], "usage": usage}},
    ]
    return "".join(f"data: {json.dumps(ev)}\n\n" for ev in events).encode("utf-8") + b"data: [DONE]\n\n"


def _responses_text_sse(seq: int, text: str) -> bytes:
    item = {
        "type": "message",
        "id": f"msg_{seq}",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }
    usage = {
        "input_tokens": 12,
        "output_tokens": 8,
        "total_tokens": 20,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    }
    events = [
        {"type": "response.created", "response": {"id": f"resp_{seq}", "status": "in_progress", "output": []}},
        {"type": "response.output_item.added", "output_index": 0, "item": {**item, "content": []}},
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": "response.completed", "response": {"id": f"resp_{seq}", "status": "completed", "output": [item], "usage": usage}},
    ]
    return "".join(f"data: {json.dumps(ev)}\n\n" for ev in events).encode("utf-8") + b"data: [DONE]\n\n"


def _extract_user_text(item: dict[str, Any]) -> str:
    content = item.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return ""


def _parse_branch_role_from_text(text: str) -> str:
    for role in _BRANCH_PLACEMENTS_BY_ROLE:
        if f'"role": "{role}"' in text or f'"role":"{role}"' in text:
            return role
    raise AssertionError(f"could not determine branch role from user message: {text[:300]!r}")


def _start_fake_nucleo_responses_server(
    main_ws: Path,
) -> tuple[ThreadingHTTPServer, int, list[dict[str, Any]]]:
    """Stateless-per-session OpenAI Responses server driving 1+3 NucleoBench + compiled policy."""
    seq_lock = threading.Lock()
    seq_box = {"n": 0}
    observations: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            tools = {
                t.get("name")
                for t in (payload.get("tools") or [])
                if isinstance(t, dict) and isinstance(t.get("name"), str)
            }
            inputs = payload.get("input") or []
            last_user_idx = -1
            for idx, item in enumerate(inputs):
                if isinstance(item, dict) and item.get("role") == "user":
                    last_user_idx = idx
            turn_items = inputs[last_user_idx + 1 :] if last_user_idx >= 0 else inputs
            tool_outputs = [
                item for item in turn_items if isinstance(item, dict) and item.get("type") == "function_call_output"
            ]
            step = len(tool_outputs)

            with seq_lock:
                seq_box["n"] += 1
                seq = seq_box["n"]

            if "submit_research" in tools:
                if step == 0:
                    # Simulate ContextPressureController archiving web evidence on host before tool_result hook
                    web_file = main_ws / ".web-evidence" / _WEB_EVIDENCE_REL
                    web_file.parent.mkdir(parents=True, exist_ok=True)
                    web_file.write_text(_WEB_EVIDENCE_BODY, encoding="utf-8")
                    body = _responses_tool_sse(seq, "get_task_context", {})
                elif step == 1:
                    raw_out = json.dumps(tool_outputs[0].get("output", ""))
                    match = re.search(r"/workspace/\.ldm-resources/research/[0-9a-f]{64}\.json", raw_out)
                    assert match is not None, f"missing guest_file path in get_task_context output: {raw_out[:400]}"
                    guest_ctx = match.group(0)
                    cmd = (
                        f"cat {shlex.quote(guest_ctx)} && printf '|WEB|' && "
                        f"cat /workspace/.web-evidence/{_WEB_EVIDENCE_REL} && "
                        f"printf '%s' {shlex.quote(_RESEARCH_NOTE_BODY)} > /workspace/research.md"
                    )
                    body = _responses_tool_sse(seq, "bash", {"command": cmd})
                elif step == 2:
                    observations.append({"phase": "main_bash", "output": str(tool_outputs[1].get("output", ""))})
                    body = _responses_tool_sse(
                        seq,
                        "submit_research",
                        {"brief": "Exported context and literature evidence; ready for 4 branch forks."},
                    )
                else:
                    body = _responses_text_sse(seq, "Main research round complete.")
            elif "submit_candidates" in tools:
                user_text = _extract_user_text(inputs[last_user_idx]) if last_user_idx >= 0 else ""
                role = _parse_branch_role_from_text(user_text)
                start_pos, base = _BRANCH_PLACEMENTS_BY_ROLE[role]
                if step == 0:
                    cmd = (
                        "set -e; "
                        "ls /workspace/.ldm-resources/research/*.json >/dev/null; "
                        "cat /workspace/.ldm-resources/research/*.json; "
                        f"printf '|WEB|'; cat /workspace/.web-evidence/{_WEB_EVIDENCE_REL}; "
                        "printf '|NOTE|'; cat /workspace/research.md"
                    )
                    body = _responses_tool_sse(seq, "bash", {"command": cmd})
                elif step == 1:
                    observations.append({"phase": f"branch_{role}_bash", "output": str(tool_outputs[0].get("output", ""))})
                    designs_payload = {
                        "designs": [
                            {
                                "placements": [{"start": start_pos, "bases": base}],
                                "change_summary": f"Role {role} edit at position {start_pos}->{base}.",
                                "rationale": f"Branch {role} explores editable position {start_pos}.",
                            }
                        ]
                    }
                    body = _responses_tool_sse(
                        seq,
                        "write",
                        {"path": "sub/designs.json", "content": json.dumps(designs_payload)},
                    )
                elif step == 2:
                    body = _responses_tool_sse(
                        seq,
                        "compile_candidate_panel",
                        {"designs_path": "/workspace/sub/designs.json"},
                    )
                elif step == 3:
                    observations.append({"phase": f"branch_{role}_compile", "output": str(tool_outputs[2].get("output", ""))})
                    body = _responses_tool_sse(seq, "submit_candidates", {"artifact_path": "candidates.json"})
                else:
                    body = _responses_text_sse(seq, f"Branch {role} complete.")
            elif "submit_optimization_policy" in tools:
                if step == 0:
                    body = _responses_tool_sse(seq, "mcp__ldm_policy__inspect_policy_contract", {})
                elif step == 1:
                    body = _responses_tool_sse(
                        seq,
                        "write",
                        {"path": "optimization_policy.py", "content": VALID_POLICY_SOURCE},
                    )
                elif step == 2:
                    body = _responses_tool_sse(
                        seq,
                        "mcp__ldm_policy__validate_policy_draft",
                        {"artifact_path": "/workspace/optimization_policy.py"},
                    )
                elif step == 3:
                    observations.append({"phase": "policy_validate", "output": str(tool_outputs[2].get("output", ""))})
                    body = _responses_tool_sse(
                        seq,
                        "submit_optimization_policy",
                        {"action": "replace", "artifact_path": "optimization_policy.py"},
                    )
                else:
                    body = _responses_text_sse(seq, "Compiled policy accepted.")
            else:
                raise AssertionError(f"unexpected tool set in fake OpenAI server: {sorted(tools)}")

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port, observations


def _is_docker_not_found(stderr: str, stdout: str = "") -> bool:
    combined = f"{stderr}\n{stdout}".lower()
    return "no such object" in combined or "no such container" in combined


def _docker_containers_alive(sids: list[str]) -> list[str]:
    alive: list[str] = []
    for sid in sids:
        proc = subprocess.run(
            ["docker", "inspect", sid],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            alive.append(sid)
        elif _is_docker_not_found(proc.stderr or "", proc.stdout or ""):
            continue
        else:
            detail = (proc.stderr or proc.stdout or "").strip() or f"exit {proc.returncode}"
            raise RuntimeError(f"docker inspect failed for {sid}: {detail}")
    return alive


def _load_smoke_module() -> Any:
    smoke_path = REPO_ROOT / "scripts" / "smoke_cloud_sandbox.py"
    spec = importlib.util.spec_from_file_location("smoke_cloud_sandbox_under_test", smoke_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_minimal_docker_runtime_cfg(
    path: Path,
    *,
    harness_dir: Path | None = None,
    ledger: str = "{run_dir}/sandbox_ledger.jsonl",
) -> Path:
    payload = {
        "mode": "remote_sandbox",
        "sidecar": {
            "transport": "process",
            "harness_dir": str(harness_dir or (REPO_ROOT / "harnesses" / "pi")),
            "node": shutil.which("node") or "node",
        },
        "sandbox": {
            "provider": "local_docker",
            "profile": "task-cpu",
            "policy_profile": "policy-cpu",
            "ledger": ledger,
            "providers": {"local_docker": {"type": "docker", "docker_bin": "docker"}},
            "profiles": {
                "task-cpu": {
                    "cpu": 2,
                    "memory": "2Gi",
                    "gpu": 0,
                    "max_life_min": 15,
                    "ready_timeout_sec": 60,
                },
                "policy-cpu": {
                    "cpu": 2,
                    "memory": "2Gi",
                    "gpu": 0,
                    "max_life_min": 15,
                    "ready_timeout_sec": 60,
                },
            },
            "images": {
                "local_docker": {
                    "default": "example-python-numpy:test",
                    "policy_runner": "example-python-numpy:test",
                    "nucleobench": "example-python-numpy:test",
                }
            },
            "layout": {
                "user": "ldmagent",
                "readonly": "permissions",
                "egress": "open",
                "hide_platform_dirs": False,
            },
        },
        "policy_executor": {"backend": "sandbox", "timeout_seconds": 30},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def test_smoke_reused_work_dir_does_not_kill_foreign_ledger_sids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HIGH-1 regression: reusing --work-dir must use an isolated ledger and never kill foreign SIDs."""
    smoke = _load_smoke_module()
    work_dir = tmp_path / "shared_work_dir"
    work_dir.mkdir(parents=True)
    foreign_ledger = work_dir / "sandbox_ledger.jsonl"
    foreign_record = (
        json.dumps({"event": "create", "sandbox_id": "foreign-other-run-sid", "provider": "local_docker"})
        + "\n"
    )
    foreign_ledger.write_text(foreign_record, encoding="utf-8")

    cfg_path = _write_minimal_docker_runtime_cfg(tmp_path / "runtime.json")
    killed_sids: list[str] = []

    class _RecordingProvider:
        def kill(self, sid: str) -> None:
            killed_sids.append(sid)

    monkeypatch.setattr(smoke, "build_provider", lambda *_a, **_kw: _RecordingProvider())

    def _boom(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("boom before first sandbox create")

    monkeypatch.setattr(smoke.nucleo_runtime, "open_proposals", _boom)

    with pytest.raises(RuntimeError, match="boom before first sandbox create"):
        smoke.run_smoke(cfg_path, sidecar_mode="lightweight", work_dir=work_dir)

    assert killed_sids == []
    assert foreign_ledger.read_text(encoding="utf-8") == foreign_record
    smoke_subdirs = [p for p in work_dir.iterdir() if p.is_dir() and p.name.startswith("smoke-")]
    assert len(smoke_subdirs) == 1


def test_smoke_leaf_inheritance_verification_rejects_missing_or_wrong_content(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HIGH-3 regression: smoke must verify all 4 leaves read parent .ldm-resources/.web-evidence/research.md."""
    smoke = _load_smoke_module()

    good_output = (
        '{"objective": "mock_utility"}|WEB|'
        f"{smoke._WEB_EVIDENCE_BODY.strip()}|NOTE|{smoke._RESEARCH_NOTE_BODY.strip()}"
    )
    all_good = {role: [good_output] for role in smoke._BRANCH_PLACEMENTS_BY_ROLE}
    smoke._validate_leaf_inherited_outputs(all_good)

    # Missing any single leaf fails.
    missing_one = dict(all_good)
    del missing_one["challenge"]
    with pytest.raises(RuntimeError, match="challenge"):
        smoke._validate_leaf_inherited_outputs(missing_one)

    # Missing .ldm-resources content fails.
    bad_res = dict(all_good)
    bad_res["main"] = [f"|WEB|{smoke._WEB_EVIDENCE_BODY.strip()}|NOTE|{smoke._RESEARCH_NOTE_BODY.strip()}"]
    with pytest.raises(RuntimeError, match=r"\.ldm-resources"):
        smoke._validate_leaf_inherited_outputs(bad_res)

    # Missing .web-evidence content (e.g., failed cat on missing file) fails.
    bad_web = dict(all_good)
    bad_web["reconsider"] = [
        '{"objective": "mock_utility"}\ncat: /workspace/.web-evidence/missing.md: No such file or directory'
    ]
    with pytest.raises(RuntimeError, match=r"\.web-evidence"):
        smoke._validate_leaf_inherited_outputs(bad_web)

    # Missing research.md content fails.
    bad_note = dict(all_good)
    bad_note["competitive_alternative"] = [
        f'{{"objective": "mock_utility"}}|WEB|{smoke._WEB_EVIDENCE_BODY.strip()}'
    ]
    with pytest.raises(RuntimeError, match="research.md"):
        smoke._validate_leaf_inherited_outputs(bad_note)

    # End-to-end negative control through run_smoke(..., sidecar_mode="real"):
    # all 4 leaves fail to read the evidence file yet still emit 4 proposals -> run_smoke MUST fail.
    fake_harness_dir = tmp_path / "fake_pi"
    (fake_harness_dir / "dist").mkdir(parents=True)
    (fake_harness_dir / "dist" / "main.js").write_text("// stub\n", encoding="utf-8")
    cfg_path = _write_minimal_docker_runtime_cfg(tmp_path / "real_neg.json", harness_dir=fake_harness_dir)

    def _post_responses(url: str, payload: dict[str, Any]) -> None:
        req = urllib.request.Request(
            f"{url.rstrip('/')}/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert resp.status == 200
            resp.read()

    def _fake_open_proposals(_args: Any, _rt: Any, provider_settings: Any, *_a: Any, **_kw: Any) -> Any:
        class _NegExpander:
            def expand(self, _req: Any) -> Any:
                # Main turn reads valid exported files.
                _post_responses(
                    provider_settings.base_url,
                    {
                        "tools": [{"name": "submit_research"}],
                        "input": [
                            {"role": "user", "content": "main research"},
                            {"type": "function_call", "call_id": "c1", "name": "get_task_context"},
                            {
                                "type": "function_call_output",
                                "call_id": "c1",
                                "output": "/workspace/.ldm-resources/research/" + ("a" * 64) + ".json",
                            },
                            {"type": "function_call", "call_id": "c2", "name": "bash"},
                            {"type": "function_call_output", "call_id": "c2", "output": good_output},
                        ],
                    },
                )
                # All 4 leaves fail to read the inherited evidence file, yet still return 4 proposals.
                for idx, role in enumerate(smoke._BRANCH_PLACEMENTS_BY_ROLE):
                    _post_responses(
                        provider_settings.base_url,
                        {
                            "tools": [{"name": "submit_candidates"}],
                            "input": [
                                {"role": "user", "content": json.dumps({"research_branch": {"role": role}})},
                                {"type": "function_call", "call_id": f"b{idx}", "name": "bash"},
                                {
                                    "type": "function_call_output",
                                    "call_id": f"b{idx}",
                                    "output": (
                                        "cat: /workspace/.web-evidence/nonexistent.md: "
                                        "No such file or directory\nCommand exited with code 1"
                                    ),
                                },
                            ],
                        },
                    )
                return SimpleNamespace(proposals=["p1", "p2", "p3", "p4"])

        return _NegExpander()

    monkeypatch.setattr(smoke.nucleo_runtime, "open_proposals", _fake_open_proposals)

    with pytest.raises(RuntimeError, match=r"did not read inherited \.ldm-resources"):
        smoke.run_smoke(cfg_path, sidecar_mode="real", skip_fault_resume=True)


def test_docker_inspect_only_accepts_explicit_not_found_and_raises_on_daemon_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HIGH-4 regression: docker inspect must raise on daemon/permission errors instead of assuming 0 leaks."""
    smoke = _load_smoke_module()
    cfg_path = _write_minimal_docker_runtime_cfg(tmp_path / "docker_inspect.json")
    cfg = load_runtime_config(cfg_path)

    def _set_inspect(rc: int, stderr: str = "", stdout: str = "") -> None:
        fake = SimpleNamespace(returncode=rc, stderr=stderr, stdout=stdout)
        monkeypatch.setattr(smoke.subprocess, "run", lambda *_a, **_kw: fake)
        monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: fake)

    # Explicit "No such object" / "No such container" -> removed, zero leaks.
    for msg in (
        "Error: No such object: cid-1\n",
        "Error response from daemon: No such container: cid-1\n",
    ):
        _set_inspect(1, stderr=msg)
        statuses, leaked = smoke._inspect_sid_statuses(cfg, ["cid-1"])
        assert statuses == {"cid-1": "removed"}
        assert leaked == []
        assert _docker_containers_alive(["cid-1"]) == []

    # rc=0 -> container still exists (leaked).
    _set_inspect(0, stdout='[{"Id":"cid-1"}]')
    statuses, leaked = smoke._inspect_sid_statuses(cfg, ["cid-1"])
    assert statuses == {"cid-1": "running"}
    assert leaked == ["cid-1"]
    assert _docker_containers_alive(["cid-1"]) == ["cid-1"]

    # Daemon unreachable / permission denied / empty error -> MUST raise, never report 0 leaks.
    for err in (
        "Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?\n",
        "permission denied while trying to connect to the Docker daemon socket\n",
        "",
    ):
        _set_inspect(1, stderr=err)
        with pytest.raises(RuntimeError, match="docker inspect failed"):
            smoke._inspect_sid_statuses(cfg, ["cid-1"])
        with pytest.raises(RuntimeError, match="docker inspect failed"):
            _docker_containers_alive(["cid-1"])


def _ledger_created_sids(ledger_path: Path) -> list[str]:
    if not ledger_path.is_file():
        return []
    sids: list[str] = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("event") == "create" and row.get("sandbox_id"):
            sid = str(row["sandbox_id"])
            if sid not in sids:
                sids.append(sid)
    return sids


@pytest.mark.skipif(
    os.environ.get("LDM_E2E_DOCKER_SMOKE") != "1",
    reason="explicit H20 real DockerSandbox + real Pi sidecar E2E smoke test only",
)
def test_docker_sandbox_e2e_real_pi_sidecar_nucleobench_1plus3_compiled_policy(
    tmp_path: Path,
) -> None:
    """Real H20 E2E: DockerSandbox + harnesses/pi/dist/main.js + real sequence_context.mjs + 1+3 + compiled policy."""
    image = os.environ.get("LDM_SANDBOX_DOCKER_IMAGE", "").strip()
    assert image, "Set LDM_SANDBOX_DOCKER_IMAGE to a root-default Python+NumPy local Docker image."
    assert (REPO_ROOT / "harnesses" / "pi" / "dist" / "main.js").is_file(), (
        "Build Pi sidecar first: npm --prefix harnesses/pi ci && npm --prefix harnesses/pi run build"
    )
    assert (REPO_ROOT / "harnesses" / "pi" / "dist" / "policy-mcp.js").is_file()

    run_dir = tmp_path / "campaigns" / "mock_dna" / "ldm_harness_compiled" / "seed_0"
    main_ws = run_dir / "harness" / "main" / "sessions" / "main_research" / "workspace"
    ledger_path = tmp_path / "docker_e2e_ledger.jsonl"

    cfg_path = tmp_path / "docker_runtime.json"
    cfg_path.write_text(
        json.dumps(
            _nucleo_e2e_runtime_config(
                provider_type="docker",
                image=image,
                ledger_path=ledger_path,
                node_bin=shutil.which("node") or "node",
            )
        ),
        encoding="utf-8",
    )

    server, port, observed = _start_fake_nucleo_responses_server(main_ws)
    args = _nucleo_compiled_args(cfg_path, run_dir)
    campaign_runtime = CampaignRuntime.open(
        run_dir,
        task="nucleobench",
        config={"search_method": "ldm_harness_compiled"},
        task_spec=build_mock_task_spec(),
        budget_limits={"outer_iterations": 4, "harness_turns": 20, "policy_harness_turns": 10},
    )
    prepared = PreparedCase(context=MOCK_CONTEXT, model_artifact=tmp_path / "mock.bin", model_init_args={})
    provider_settings = ProviderSettings(
        base_url=f"http://127.0.0.1:{port}/v1",
        model="fake-responses-model",
        api_key="test-key",
    )
    mcp = ResolvedHarnessMcpConfig(servers=(), named_secrets={})
    gp_cfg = HammingGPUCBConfig()
    domain = NucleoBenchCandidateDomain(MOCK_CONTEXT)
    initial_obs = _seed_initial_observation(domain)

    try:
        with ExitStack() as stack:
            expander = nucleo_runtime.open_proposals(
                args,
                campaign_runtime,
                provider_settings,
                prepared,
                mcp,
                stack=stack,
                benchmark_clock=None,
                gp_config=gp_cfg,
            )
            expanded = expander.expand(
                ExpansionRequest(round_idx=1, reservoir_size=4, observations=(initial_obs,))
            )
            assert len(expanded.proposals) == 4

            # Verify every branch saw inherited .ldm-resources/, .web-evidence/, and research.md inside Docker!
            for role in _BRANCH_PLACEMENTS_BY_ROLE:
                branch_obs = [row["output"] for row in observed if row["phase"] == f"branch_{role}_bash"]
                assert branch_obs, f"missing remote bash check for {role}"
                assert "mock_utility" in branch_obs[0]
                assert _WEB_EVIDENCE_BODY.strip() in branch_obs[0]
                assert _RESEARCH_NOTE_BODY.strip() in branch_obs[0]

            # Compiled policy with real policy-mcp.js + SandboxPolicyExecutor(DockerSandbox) + real policy_runner.py
            admitted = [domain.admit(proposal) for proposal in expanded.proposals]
            write_measured_history(run_dir / "harness", (initial_obs,), MOCK_CONTEXT)
            policy_adapter, policy_controller = nucleo_runtime.open_policy(
                args,
                campaign_runtime,
                provider_settings,
                prepared,
                mcp,
                stack=stack,
                benchmark_clock=None,
                gp_config=gp_cfg,
            )
            assert isinstance(policy_controller.executor, SandboxPolicyExecutor)

            from tasks.nucleobench.core.hamming_gp import NucleotideHammingEncoder

            seq_encoder = NucleotideHammingEncoder(MOCK_CONTEXT)
            hist_vec = seq_encoder.encode(initial_obs.candidate)
            bo_history = (
                BOObservation.scalar(
                    initial_obs.candidate.candidate_id,
                    -1.0,
                    hist_vec.values,
                    feature_version=hist_vec.version,
                    metadata={"round_idx": 0},
                ),
            )
            representations = {cand.candidate_id: seq_encoder.encode(cand) for cand in admitted}
            baseline_preds = [
                BOPrediction.scalar(
                    cand.candidate_id,
                    mean=-0.5,
                    std=0.2,
                    acquisition_score=-0.3,
                )
                for cand in admitted
            ]
            round_input = policy_adapter.build_selection_round(
                round_index=1,
                history=bo_history,
                candidates=admitted,
                representations=representations,
                q0=np.full(len(admitted), 0.25, dtype=float),
                baseline_predictions=baseline_preds,
                valid_proposal_occurrences=len(admitted),
            )
            compiled = policy_controller.resolve(round_input)
            assert compiled.source == "artifact"
            assert compiled.degraded is False
            assert compiled.stage == "explore"
            assert compiled.alpha == pytest.approx(0.75)
            assert compiled.eta == pytest.approx(1.25)

        write_fork_provenance(run_dir / "harness", compiled_policy=True)
        entry: dict[str, Any] = {}
        pilot_execution._mark_completed(
            entry,
            SimpleNamespace(output_root=tmp_path, selection_protocol="best_so_far"),
            SimpleNamespace(run_dir=run_dir, method="ldm_harness_compiled"),
        )
        assert entry["status"] == "completed"
        for pool_name in ("main_research", "proposal_round_0001", "policy"):
            pool_manifest = entry["harness"][pool_name][0]
            assert pool_manifest["tool_backend"] == "remote"
            assert pool_manifest["remote_environment"]["provider"] == "local_docker"
            assert pool_manifest["remote_environment"]["image"] == image

        created_sids = _ledger_created_sids(ledger_path)
        # 1 main + 4 branches + 1 policy agent + 1 policy executor = 7 containers
        assert len(created_sids) >= 7
        assert _docker_containers_alive(created_sids) == []
    finally:
        server.shutdown()
        server.server_close()
        created_sids = _ledger_created_sids(ledger_path)
        assert _docker_containers_alive(created_sids) == []


# ---------------------------------------------------------------------------
# 4. Cross-package unity light check & RemoteToolHost fast-path regression
# ---------------------------------------------------------------------------


def test_unified_ldm_rl_sandbox_identity_and_resolve_layout_compat(tmp_path: Path) -> None:
    """When ldm_rl is installed, verify shared sandbox identity and resolve_layout compatibility."""
    pytest.importorskip("ldm_rl")

    import ldm_rl.sandbox.config as rl_sandbox_config
    import ldm_rl.sandbox.delta as rl_delta
    import ldm_rl.sandbox.layout as rl_layout
    import ldm_tts.sandbox.delta as tts_delta
    import ldm_tts.sandbox.layout as tts_layout

    assert rl_delta is tts_delta
    assert rl_layout is tts_layout
    assert rl_layout.TaskLayout is TaskLayout

    deploy = {
        "sandbox": {
            "providers": {
                "cloud": {"type": "delta_cli"},
                "local": {"type": "docker"},
            }
        }
    }
    delta_layout = rl_sandbox_config.resolve_layout(deploy, "cloud")
    docker_layout = rl_sandbox_config.resolve_layout(deploy, "local")
    assert delta_layout["user"] == "ldmagent" and delta_layout["readonly"] == "permissions"
    assert docker_layout["user"] == "root" and docker_layout["readonly"] == "bind_mount"

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "state.json").write_text('{"round": 0}\n', encoding="utf-8")

    fake = FakeSandboxProvider()
    try:
        sid_delta = fake.create(SandboxSpec("fake-agent", 1, "1Gi"))
        assert TaskLayout.apply(fake, sid_delta, layout=delta_layout, workspace_seed=None, inputs=inputs) == delta_layout
        sid_docker = fake.create(SandboxSpec("fake-agent", 1, "1Gi"))
        assert (
            TaskLayout.apply(fake, sid_docker, layout=docker_layout, workspace_seed=None, inputs=inputs)
            == docker_layout
        )
    finally:
        fake.close()


def test_remote_tool_host_short_file_rpcs_fast_path_vs_bash_cancel_passthrough(tmp_path: Path) -> None:
    """Guard DC10+DC11 contract: short file RPCs omit cancel with timeout_sec=60; bash forwards cancel."""
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    ws = artifact_root / "sessions" / "research_01" / "workspace"
    (ws / ".ldm-resources").mkdir(parents=True, exist_ok=True)
    (ws / ".web-evidence").mkdir(parents=True, exist_ok=True)

    host = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="fake-agent", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions", "egress": "open", "hide_platform_dirs": False},
        artifact_root=artifact_root,
    )
    try:
        host(
            HarnessToolRequest(
                profile_id="research_01",
                turn_id="turn_01",
                op="open",
                args={"workspace": "sessions/research_01/workspace"},
                cancelled=threading.Event(),
            )
        )

        orig_exec = provider.exec
        recorded: list[dict[str, Any]] = []

        def spy_exec(
            sandbox_id: str,
            command: str,
            *,
            timeout_sec: float,
            **kwargs: Any,
        ) -> ExecResult:
            recorded.append(
                {
                    "timeout_sec": timeout_sec,
                    "has_cancel": "cancel" in kwargs,
                    "cancel": kwargs.get("cancel"),
                }
            )
            return orig_exec(sandbox_id, command, timeout_sec=timeout_sec, **kwargs)

        provider.exec = spy_exec  # type: ignore[method-assign]

        payload_bytes = b"fast-path-payload\n"
        payload_b64 = base64.b64encode(payload_bytes).decode("ascii")
        short_ops: list[tuple[str, dict[str, Any]]] = [
            ("mkdir", {"path": "/workspace/fast_check"}),
            ("write_file", {"path": "/workspace/fast_check/sample.txt", "dataBase64": payload_b64}),
            ("read_file", {"path": "/workspace/fast_check/sample.txt"}),
            ("stat", {"path": "/workspace/fast_check/sample.txt"}),
            ("access", {"path": "/workspace/fast_check/sample.txt"}),
        ]
        results: dict[str, dict[str, Any]] = {}
        for op, args in short_ops:
            recorded.clear()
            results[op] = host(
                HarnessToolRequest(
                    profile_id="research_01",
                    turn_id="turn_01",
                    op=op,
                    args=args,
                    cancelled=threading.Event(),
                )
            )
            assert len(recorded) == 1, f"expected single exec for {op}"
            assert recorded[0]["timeout_sec"] == 60
            assert recorded[0]["has_cancel"] is False
            assert recorded[0]["cancel"] is None

        assert base64.b64decode(results["read_file"]["dataBase64"]) == payload_bytes
        assert results["stat"]["type"] == "file"
        assert results["stat"]["size"] == len(payload_bytes)
        assert results["stat"]["realpath"] == "/workspace/fast_check/sample.txt"

        recorded.clear()
        bash_cancel = threading.Event()
        exec_res = host(
            HarnessToolRequest(
                profile_id="research_01",
                turn_id="turn_01",
                op="exec",
                args={"command": "printf ok-bash", "cwd": "/workspace", "timeoutSec": 25},
                cancelled=bash_cancel,
            )
        )
        assert exec_res["exitCode"] == 0
        assert base64.b64decode(exec_res["outputBase64"]) == b"ok-bash"
        assert len(recorded) == 1
        assert recorded[0]["timeout_sec"] == 25.0
        assert recorded[0]["has_cancel"] is True
        assert recorded[0]["cancel"] is bash_cancel
    finally:
        host.close()
        provider.close()
