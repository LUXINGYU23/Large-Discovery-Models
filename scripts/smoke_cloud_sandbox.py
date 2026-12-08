#!/usr/bin/env python3
"""End-to-end cloud sandbox smoke runner (zero hardcoded images, hosts, or keys).

Drives a complete NucleoBench 1+3 research tree + `ldm_harness_compiled` policy
round + simulated infrastructure fault abort & clean resume through the real
`HarnessRuntime`, `RemoteToolHost`, `SandboxPolicyExecutor`, real
`tasks/nucleobench/resources/harness/tools/sequence_context.mjs` extension
(including `get_task_context`, `get_measured_history`, and
`compile_candidate_panel`), and real `harnesses/pi/policy_runner.py`.

All sandbox provider, profile, and image names come strictly from
`--runtime-config` (or `LDM_HARNESS_RUNTIME_CONFIG`), following the schema in
`config/sandbox/delta.example.yaml` and `config/sandbox/docker.example.yaml`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from collections.abc import Iterable
from contextlib import ExitStack
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ldm_tts.contracts import EvaluationResult, Observation  # noqa: E402
from ldm_tts.engine.expansion import ExpansionRequest  # noqa: E402
from ldm_tts.engine.run_store import CampaignRuntime  # noqa: E402
from ldm_tts.harness import (  # noqa: E402
    HarnessRuntime,
    PolicyInfraError,
    ProcessSidecarTransport,
    SandboxPolicyExecutor,
)
from ldm_tts.harness.mcp import ResolvedHarnessMcpConfig  # noqa: E402
from ldm_tts.harness.research_runtime import write_fork_provenance  # noqa: E402
from ldm_tts.harness.runtime import RUNTIME_CONFIG_ENV  # noqa: E402
from ldm_tts.optimization import BOObservation, BOPrediction  # noqa: E402
from ldm_tts.pilot_evaluation import execution as pilot_execution  # noqa: E402
from ldm_tts.sandbox import (  # noqa: E402
    HarnessRuntimeConfig,
    build_provider,
    load_runtime_config,
)
from tasks.nucleobench.core import harness_runtime as nucleo_runtime  # noqa: E402
from tasks.nucleobench.core.candidate import (  # noqa: E402
    NucleoBenchCandidateDomain,
    make_start_candidate,
)
from tasks.nucleobench.core.hamming_gp import (  # noqa: E402
    HammingGPUCBConfig,
    NucleotideHammingEncoder,
)
from tasks.nucleobench.core.mock import MOCK_CONTEXT, build_mock_task_spec  # noqa: E402
from tasks.nucleobench.core.oracles.official import PreparedCase  # noqa: E402
from tasks.nucleobench.core.provider import ProviderSettings  # noqa: E402
from tasks.nucleobench.core.research import write_measured_history  # noqa: E402
from tasks.nucleobench.core.workflow_args import parse_args as nucleo_parse_args  # noqa: E402

NUCLEO_SEQUENCE_EXT = (
    REPO_ROOT / "tasks" / "nucleobench" / "resources" / "harness" / "tools" / "sequence_context.mjs"
)

_PROXY_ENV_KEYS = (
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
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
# Lightweight protocol-0.5.0 sidecar (for control hosts without built Pi dist/)
# ---------------------------------------------------------------------------

_LIGHTWEIGHT_SIDECAR_SCRIPT = r'''
import base64
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NODE_BIN = os.environ["LDM_SMOKE_NODE_BIN"]
EXT_PATH = os.environ["LDM_SMOKE_NUCLEO_EXT"]
POLICY_SOURCE = os.environ["LDM_SMOKE_POLICY_SOURCE"]
WEB_REL = os.environ["LDM_SMOKE_WEB_REL"]
WEB_BODY = os.environ["LDM_SMOKE_WEB_BODY"]
RESEARCH_BODY = os.environ["LDM_SMOKE_RESEARCH_BODY"]
BRANCH_PLACEMENTS = json.loads(os.environ["LDM_SMOKE_BRANCH_PLACEMENTS"])

_send_lock = threading.Lock()
_seq_lock = threading.Lock()
_pending_lock = threading.Lock()
_pending_tools: dict[str, queue.Queue] = {}
_pending_vals: dict[str, queue.Queue] = {}
_control_frames: queue.Queue = queue.Queue()
_tool_seq = 0
_artifact_root: Path | None = None
_init_frame: dict = {}


def send(frame: dict) -> None:
    line = json.dumps(frame, separators=(",", ":")) + "\n"
    with _send_lock:
        sys.stdout.write(line)
        sys.stdout.flush()


def _reader_loop() -> None:
    for raw in sys.stdin:
        if not raw.strip():
            continue
        frame = json.loads(raw)
        ftype = frame.get("type")
        if ftype == "tool_exec_response":
            tid = frame.get("toolRequestId")
            with _pending_lock:
                q = _pending_tools.pop(tid, None)
            if q is not None:
                q.put(frame)
            continue
        if ftype == "submission_validation_result":
            vid = frame.get("validationId")
            with _pending_lock:
                q = _pending_vals.pop(vid, None)
            if q is not None:
                q.put(frame)
            continue
        _control_frames.put(frame)
    _control_frames.put(None)
    with _pending_lock:
        for q in list(_pending_tools.values()) + list(_pending_vals.values()):
            q.put(None)
        _pending_tools.clear()
        _pending_vals.clear()


def rpc(common: dict, profile_id: str, turn_id: str, op: str, args: dict) -> dict:
    global _tool_seq
    with _seq_lock:
        _tool_seq += 1
        req_id = f"{common['requestId']}-tool-{_tool_seq:06d}"
    q: queue.Queue = queue.Queue(maxsize=1)
    with _pending_lock:
        _pending_tools[req_id] = q
    send({
        "type": "tool_exec_request",
        **common,
        "toolRequestId": req_id,
        "profileId": profile_id,
        "turnId": turn_id,
        "op": op,
        "args": args,
    })
    resp = q.get()
    if resp is None:
        raise EOFError("stdin closed waiting for tool_exec_response")
    if resp.get("type") != "tool_exec_response" or resp.get("toolRequestId") != req_id:
        raise RuntimeError(f"unexpected tool_exec_response: {resp!r}")
    if not resp.get("ok"):
        err = resp.get("error") or {}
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
const out = await tool.execute("smoke", params, undefined, undefined, { cwd });
process.stdout.write(JSON.stringify(out.details));
"""
    proc = subprocess.run(
        [NODE_BIN, "--input-type=module", "-e", js, EXT_PATH, tool_name, json.dumps(params), str(host_ws)],
        stdin=subprocess.DEVNULL,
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
    if st.get("type") != "file" or st.get("realpath") != remote_path:
        raise RuntimeError(f"unexpected stat for {remote_path}: {st!r}")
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
    vid = f"{turn_id}-val-1"
    q: queue.Queue = queue.Queue(maxsize=1)
    with _pending_lock:
        _pending_vals[vid] = q
    send({
        "type": "submission_validation_requested",
        **common,
        "validationId": vid,
        "profileId": profile_id,
        "turnId": turn_id,
        "attemptIndex": 1,
        "submission": submission,
        "artifacts": artifacts,
        "submissionJson": sub_json,
        "submissionDigest": digest,
    })
    decision = q.get()
    if decision is None:
        raise EOFError("stdin closed waiting for submission_validation_result")
    if decision.get("type") != "submission_validation_result" or decision.get("submissionDigest") != digest:
        raise RuntimeError(f"unexpected submission_validation_result: {decision!r}")
    return decision, sub_json, digest


def execute_single_turn(common: dict, contract_tool: str, item: dict) -> dict:
    assert _artifact_root is not None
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
        web_host = host_ws / ".web-evidence" / WEB_REL
        web_host.parent.mkdir(parents=True, exist_ok=True)
        web_host.write_text(WEB_BODY, encoding="utf-8")
        rpc(common, pid, tid, "put_resource", {
            "root": ".web-evidence",
            "relativePath": WEB_REL,
            "dataBase64": base64.b64encode(WEB_BODY.encode("utf-8")).decode("ascii"),
        })
        ctx_guest = ctx_details["guest_file"]["path"]
        check_cmd = (
            f"test -r {ctx_guest} && test -r /workspace/.web-evidence/{WEB_REL} && "
            f"cat {ctx_guest} && printf '|WEB|' && cat /workspace/.web-evidence/{WEB_REL}"
        )
        ex = rpc(common, pid, tid, "exec", {"command": check_cmd, "cwd": "/workspace"})
        if ex.get("exitCode") != 0:
            raise RuntimeError(f"main remote exec failed: {ex!r}")
        out_text = base64.b64decode(ex["outputBase64"]).decode("utf-8", errors="replace")
        if "mock_utility" not in out_text or WEB_BODY.strip() not in out_text:
            raise RuntimeError(f"main remote verification mismatch: {out_text[:300]!r}")
        rpc(common, pid, tid, "write_file", {
            "path": "/workspace/research.md",
            "dataBase64": base64.b64encode(RESEARCH_BODY.encode("utf-8")).decode("ascii"),
        })
        submission = {"brief": "Exported context and literature notes for 4 branches."}
        artifacts = []
    elif contract_tool == "submit_candidates":
        verify_cmd = (
            "set -e; "
            "cat /workspace/.ldm-resources/research/*.json; "
            "printf '|WEB|'; "
            f"cat /workspace/.web-evidence/{WEB_REL}; "
            "printf '|RES|'; "
            "cat /workspace/research.md"
        )
        ex = rpc(common, pid, tid, "exec", {"command": verify_cmd, "cwd": "/workspace"})
        if ex.get("exitCode") != 0:
            raise RuntimeError(f"branch {pid} remote verification failed: {ex!r}")
        out_text = base64.b64decode(ex["outputBase64"]).decode("utf-8", errors="replace")
        if (
            "mock_utility" not in out_text
            or WEB_BODY.strip() not in out_text
            or RESEARCH_BODY.strip() not in out_text
        ):
            raise RuntimeError(f"branch {pid} missing inherited resources: {out_text[:300]!r}")

        msg_json = json.loads(item["message"].split("\n\n", 1)[1])
        role = msg_json["research_branch"]["role"]
        start_pos, base = BRANCH_PLACEMENTS[role]
        designs_payload = {
            "designs": [
                {
                    "placements": [{"start": start_pos, "bases": base}],
                    "change_summary": f"Branch {role} edit at position {start_pos}->{base}.",
                    "rationale": f"Role {role} explores editable position {start_pos}.",
                }
            ]
        }
        rpc(common, pid, tid, "mkdir", {"path": "/workspace/sub"})
        rpc(common, pid, tid, "write_file", {
            "path": "/workspace/sub/designs.json",
            "dataBase64": base64.b64encode(json.dumps(designs_payload).encode("utf-8")).decode("ascii"),
        })
        pulled = base64.b64decode(
            rpc(common, pid, tid, "read_file", {"path": "/workspace/sub/designs.json"})["dataBase64"]
        )
        host_designs = host_ws / "sub" / "designs.json"
        host_designs.parent.mkdir(parents=True, exist_ok=True)
        host_designs.write_bytes(pulled)

        compiled = run_nucleo_tool(
            host_ws,
            "compile_candidate_panel",
            {"designs_path": "/workspace/sub/designs.json"},
        )
        if compiled.get("artifact_path") != "candidates.json" or compiled.get("candidate_count") != 1:
            raise RuntimeError(f"compile_candidate_panel failed: {compiled!r}")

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

    return {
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
    }


reader = threading.Thread(target=_reader_loop, daemon=True)
reader.start()
send({"type": "ready", "protocolVersion": "0.5.0"})

while True:
    frame = _control_frames.get()
    if frame is None:
        break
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
        contract_tool = json.loads(_init_frame["submissionContractJson"])["toolName"]
        turn_items = frame["turns"]
        if len(turn_items) <= 1:
            turns_out = [execute_single_turn(common, contract_tool, item) for item in turn_items]
        else:
            with ThreadPoolExecutor(max_workers=len(turn_items)) as pool:
                futures = [pool.submit(execute_single_turn, common, contract_tool, item) for item in turn_items]
                turns_out = [fut.result() for fut in futures]
        send({"type": "turn_committed", **common, "turns": turns_out})
    elif ftype == "close":
        send({"type": "closed", **common})
        break
    else:
        send({"type": "error", **common, "error": {"message": f"unknown frame: {ftype}"}})
'''


class _LightweightSidecarTransport(ProcessSidecarTransport):
    """ProcessSidecarTransport using the lightweight protocol-0.5.0 Python sidecar."""

    def __init__(self, script_path: Path, *, harness_dir: Path, node_bin: str) -> None:
        super().__init__(harness_dir=harness_dir, node=node_bin)
        self._script_path = script_path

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
        mount_map = {container: Path(host).resolve() for host, container, _ in mounts}
        mount_map.setdefault("/artifacts", artifact_root)
        remapped_env: dict[str, str] = {}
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
            "LDM_SMOKE_NODE_BIN": self.node,
            "LDM_SMOKE_NUCLEO_EXT": str(NUCLEO_SEQUENCE_EXT.resolve()),
            "LDM_SMOKE_POLICY_SOURCE": VALID_POLICY_SOURCE,
            "LDM_SMOKE_WEB_REL": _WEB_EVIDENCE_REL,
            "LDM_SMOKE_WEB_BODY": _WEB_EVIDENCE_BODY,
            "LDM_SMOKE_RESEARCH_BODY": _RESEARCH_NOTE_BODY,
            "LDM_SMOKE_BRANCH_PLACEMENTS": json.dumps(_BRANCH_PLACEMENTS_BY_ROLE),
        })
        env_args = [f"{k}={v}" for k, v in sorted(remapped_env.items())]
        return ["env", *env_args, sys.executable, "-u", str(self._script_path)]


# ---------------------------------------------------------------------------
# Local fake OpenAI Responses SSE server (for real harnesses/pi/dist/main.js)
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


def _parse_branch_role(text: str) -> str:
    for role in _BRANCH_PLACEMENTS_BY_ROLE:
        if f'"role": "{role}"' in text or f'"role":"{role}"' in text:
            return role
    raise RuntimeError(f"could not determine branch role from prompt: {text[:300]!r}")


def _extract_tool_output_text(output: Any) -> str:
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        parts = [
            part["text"]
            for part in output
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        if parts:
            return "\n".join(parts)
    return json.dumps(output)


def _completed_tool_calls(turn_items: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Pair function_call names with their decoded function_call_output text within the current turn."""
    call_names: dict[str, str] = {}
    completed: list[tuple[str, str]] = []
    for item in turn_items:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "function_call" and isinstance(item.get("call_id"), str):
            call_names[item["call_id"]] = str(item.get("name", ""))
        elif item.get("type") == "function_call_output" and isinstance(item.get("call_id"), str):
            name = call_names.get(item["call_id"], "")
            completed.append((name, _extract_tool_output_text(item.get("output", ""))))
    return completed


def _branch_verify_command() -> str:
    return (
        "set -e; "
        "ls /workspace/.ldm-resources/research/*.json >/dev/null; "
        "cat /workspace/.ldm-resources/research/*.json; "
        f"printf '|WEB|'; cat /workspace/.web-evidence/{_WEB_EVIDENCE_REL}; "
        "printf '|NOTE|'; cat /workspace/research.md"
    )


def _validate_main_bash_outputs(
    main_bash_outputs: list[str],
    *,
    expected_resource_marker: str = "mock_utility",
    expected_web_body: str = _WEB_EVIDENCE_BODY.strip(),
) -> None:
    if not main_bash_outputs:
        raise RuntimeError("main research turn missing remote bash verification output")
    combined = "\n".join(main_bash_outputs)
    if expected_resource_marker not in combined:
        raise RuntimeError(
            f"main research turn did not read exported .ldm-resources content "
            f"(missing {expected_resource_marker!r}): {combined[:300]!r}"
        )
    if expected_web_body not in combined:
        raise RuntimeError(
            f"main research turn did not read exported .web-evidence content "
            f"(missing {expected_web_body!r}): {combined[:300]!r}"
        )


def _validate_leaf_inherited_outputs(
    leaf_bash_outputs: dict[str, list[str]],
    *,
    expected_roles: Iterable[str] = _BRANCH_PLACEMENTS_BY_ROLE.keys(),
    expected_resource_marker: str = "mock_utility",
    expected_web_body: str = _WEB_EVIDENCE_BODY.strip(),
    expected_research_body: str = _RESEARCH_NOTE_BODY.strip(),
) -> None:
    for role in expected_roles:
        outputs = leaf_bash_outputs.get(role) or []
        if not outputs:
            raise RuntimeError(f"branch {role!r} missing remote bash inheritance check output")
        combined = "\n".join(outputs)
        if expected_resource_marker not in combined:
            raise RuntimeError(
                f"branch {role!r} did not read inherited .ldm-resources content "
                f"(missing {expected_resource_marker!r}): {combined[:300]!r}"
            )
        if expected_web_body not in combined:
            raise RuntimeError(
                f"branch {role!r} did not read inherited .web-evidence content "
                f"(missing {expected_web_body!r}): {combined[:300]!r}"
            )
        if expected_research_body not in combined:
            raise RuntimeError(
                f"branch {role!r} did not read inherited research.md content "
                f"(missing {expected_research_body!r}): {combined[:300]!r}"
            )


def _start_fake_responses_server(
    main_ws: Path,
) -> tuple[ThreadingHTTPServer, int, list[str], dict[str, list[str]]]:
    seq_lock = threading.Lock()
    seq_box = {"n": 0}
    observed_main_bash: list[str] = []
    observed_leaf_bash: dict[str, list[str]] = {}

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
            completed = _completed_tool_calls(turn_items)
            done_names = [name for name, _ in completed]

            with seq_lock:
                seq_box["n"] += 1
                seq = seq_box["n"]

            if "submit_research" in tools:
                if "get_task_context" not in done_names:
                    web_file = main_ws / ".web-evidence" / _WEB_EVIDENCE_REL
                    web_file.parent.mkdir(parents=True, exist_ok=True)
                    web_file.write_text(_WEB_EVIDENCE_BODY, encoding="utf-8")
                    body = _responses_tool_sse(seq, "get_task_context", {})
                elif "bash" not in done_names:
                    ctx_raw = next(out for name, out in completed if name == "get_task_context")
                    match = re.search(r"/workspace/\.ldm-resources/research/[0-9a-f]{64}\.json", ctx_raw)
                    if match is None:
                        raise RuntimeError(f"missing guest_file path in get_task_context output: {ctx_raw[:300]}")
                    guest_ctx = match.group(0)
                    cmd = (
                        f"cat {shlex.quote(guest_ctx)} && printf '|WEB|' && "
                        f"cat /workspace/.web-evidence/{_WEB_EVIDENCE_REL} && "
                        f"printf '%s' {shlex.quote(_RESEARCH_NOTE_BODY)} > /workspace/research.md"
                    )
                    body = _responses_tool_sse(seq, "bash", {"command": cmd})
                elif "submit_research" not in done_names:
                    bash_outs = [out for name, out in completed if name == "bash"]
                    with seq_lock:
                        observed_main_bash.extend(bash_outs)
                    body = _responses_tool_sse(
                        seq,
                        "submit_research",
                        {"brief": "Exported context and literature evidence; ready for 4 branch forks."},
                    )
                else:
                    body = _responses_text_sse(seq, "Main research round complete.")
            elif "submit_candidates" in tools:
                user_text = _extract_user_text(inputs[last_user_idx]) if last_user_idx >= 0 else ""
                role = _parse_branch_role(user_text)
                start_pos, base = _BRANCH_PLACEMENTS_BY_ROLE[role]
                if "bash" not in done_names:
                    body = _responses_tool_sse(seq, "bash", {"command": _branch_verify_command()})
                elif "write" not in done_names:
                    bash_outs = [out for name, out in completed if name == "bash"]
                    with seq_lock:
                        observed_leaf_bash.setdefault(role, []).extend(bash_outs)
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
                elif "compile_candidate_panel" not in done_names:
                    body = _responses_tool_sse(
                        seq,
                        "compile_candidate_panel",
                        {"designs_path": "/workspace/sub/designs.json"},
                    )
                elif "submit_candidates" not in done_names:
                    body = _responses_tool_sse(seq, "submit_candidates", {"artifact_path": "candidates.json"})
                else:
                    body = _responses_text_sse(seq, f"Branch {role} complete.")
            elif "submit_optimization_policy" in tools:
                if "mcp__ldm_policy__inspect_policy_contract" not in done_names:
                    body = _responses_tool_sse(seq, "mcp__ldm_policy__inspect_policy_contract", {})
                elif "write" not in done_names:
                    body = _responses_tool_sse(
                        seq,
                        "write",
                        {"path": "optimization_policy.py", "content": VALID_POLICY_SOURCE},
                    )
                elif "mcp__ldm_policy__validate_policy_draft" not in done_names:
                    body = _responses_tool_sse(
                        seq,
                        "mcp__ldm_policy__validate_policy_draft",
                        {"artifact_path": "/workspace/optimization_policy.py"},
                    )
                elif "submit_optimization_policy" not in done_names:
                    body = _responses_tool_sse(
                        seq,
                        "submit_optimization_policy",
                        {"action": "replace", "artifact_path": "optimization_policy.py"},
                    )
                else:
                    body = _responses_text_sse(seq, "Compiled policy accepted.")
            else:
                raise RuntimeError(f"unexpected tools in fake OpenAI server: {sorted(tools)}")

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port, observed_main_bash, observed_leaf_bash


# ---------------------------------------------------------------------------
# One-shot fault injector & SID status verification (strictly self-created SIDs)
# ---------------------------------------------------------------------------


@dataclass
class _OneShotInfraFaultExecutor:
    inner: Any
    fired: bool = False

    def execute(self, artifact_path: Path, input_directory: Path, output_directory: Path) -> Any:
        if not self.fired:
            self.fired = True
            raise PolicyInfraError("simulated policy infrastructure interruption for resume verification")
        return self.inner.execute(artifact_path, input_directory, output_directory)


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


def _delta_cli_env(provider_cfg: dict[str, Any]) -> dict[str, str]:
    env = os.environ.copy()
    if provider_cfg.get("bypass_proxy"):
        for key in _PROXY_ENV_KEYS:
            env.pop(key, None)
    no_proxy = provider_cfg.get("no_proxy")
    if no_proxy:
        entries = [no_proxy] if isinstance(no_proxy, str) else list(no_proxy)
        existing = env.get("no_proxy") or env.get("NO_PROXY") or ""
        merged = ",".join(part for part in (existing, *entries) if part)
        env["no_proxy"] = env["NO_PROXY"] = merged
    return env


def _is_docker_not_found(stderr: str, stdout: str = "") -> bool:
    combined = f"{stderr}\n{stdout}".lower()
    return "no such object" in combined or "no such container" in combined


def _inspect_sid_statuses(
    cfg: HarnessRuntimeConfig,
    sids: list[str],
) -> tuple[dict[str, str], list[str]]:
    provider_cfg = dict(cfg.sandbox.providers[cfg.sandbox.provider])
    provider_type = str(provider_cfg["type"])
    statuses: dict[str, str] = {}
    leaked: list[str] = []

    if provider_type == "delta_cli":
        cli_bin = os.path.expanduser(str(provider_cfg.get("cli_bin", "delta-cli")))
        cli_env = _delta_cli_env(provider_cfg)
        for sid in sids:
            proc = subprocess.run(
                [cli_bin, "sandbox", "status", sid],
                capture_output=True,
                text=True,
                timeout=60,
                env=cli_env,
                check=False,
            )
            status = "unknown"
            try:
                envelope = json.loads(proc.stdout)
            except json.JSONDecodeError:
                envelope = {}
            if isinstance(envelope, dict) and envelope.get("ok") is True:
                data = envelope.get("data") or {}
                status = str(data.get("status") or "unknown")
            elif isinstance(envelope, dict):
                err = envelope.get("error") or {}
                if err.get("type") == "not_found":
                    status = "not_found"
                else:
                    status = f"error:{err.get('type', proc.returncode)}"
            statuses[sid] = status
            if status not in {"killed", "not_found"}:
                leaked.append(sid)
    elif provider_type == "docker":
        docker_bin = os.path.expanduser(str(provider_cfg.get("docker_bin", "docker")))
        docker_host = str(provider_cfg.get("docker_host") or "")
        base_cmd = [docker_bin] + (["--host", docker_host] if docker_host else [])
        for sid in sids:
            proc = subprocess.run(
                [*base_cmd, "inspect", sid],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0:
                statuses[sid] = "running"
                leaked.append(sid)
            elif _is_docker_not_found(proc.stderr or "", proc.stdout or ""):
                statuses[sid] = "removed"
            else:
                detail = (proc.stderr or proc.stdout or "").strip() or f"exit {proc.returncode}"
                raise RuntimeError(f"docker inspect failed for {sid}: {detail}")
    else:
        raise ValueError(f"unsupported sandbox provider type: {provider_type!r}")
    return statuses, leaked


def _cleanup_own_sids(cfg: HarnessRuntimeConfig, sids: list[str]) -> None:
    if not sids:
        return
    provider = build_provider(cfg.sandbox.provider, cfg, ledger_path=None)
    for sid in sids:
        try:
            provider.kill(sid)
        except Exception as exc:  # noqa: BLE001
            print(f"[smoke] warning: cleanup kill failed for {sid}: {exc}", file=sys.stderr)


def _runtime_config_to_dict(cfg: HarnessRuntimeConfig, *, ledger_path: Path) -> dict[str, Any]:
    return {
        "mode": cfg.mode,
        "sidecar": {
            "transport": cfg.sidecar.transport,
            **({"harness_dir": cfg.sidecar.harness_dir} if cfg.sidecar.harness_dir is not None else {}),
            "node": cfg.sidecar.node,
            "image": cfg.sidecar.image,
            "docker_host": cfg.sidecar.docker_host,
            "container_user": cfg.sidecar.container_user,
        },
        "sandbox": {
            "provider": cfg.sandbox.provider,
            "profile": cfg.sandbox.profile,
            **({"policy_profile": cfg.sandbox.policy_profile} if cfg.sandbox.policy_profile else {}),
            "ledger": str(ledger_path),
            "providers": {name: dict(val) for name, val in cfg.sandbox.providers.items()},
            "profiles": {name: dict(val) for name, val in cfg.sandbox.profiles.items()},
            "images": {pname: dict(imgs) for pname, imgs in cfg.sandbox.images.items()},
            **({"layout": dict(cfg.sandbox.layout)} if cfg.sandbox.layout is not None else {}),
        },
        "policy_executor": {
            "backend": cfg.policy_executor.backend,
            "timeout_seconds": cfg.policy_executor.timeout_seconds,
        },
    }


def _resolve_harness_dir(cfg: HarnessRuntimeConfig) -> Path:
    raw = cfg.sidecar.harness_dir
    if raw is None:
        return (REPO_ROOT / "harnesses" / "pi").resolve()
    return Path(raw.replace("{repo_root}", str(REPO_ROOT))).expanduser().resolve()


def _build_nucleo_args(runtime_cfg_path: Path, run_dir: Path) -> argparse.Namespace:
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
        "--harness-wall-time-seconds", "600",
        "--harness-response-timeout", "600",
        "--harness-runtime-config", str(runtime_cfg_path),
        "--out-dir", str(run_dir.parent),
        "--run-name", run_dir.name,
    ])


def run_smoke(
    runtime_config_path: Path,
    *,
    sidecar_mode: str = "auto",
    work_dir: Path | None = None,
    keep_work_dir: bool = False,
    skip_fault_resume: bool = False,
) -> dict[str, Any]:
    cfg = load_runtime_config(runtime_config_path)
    if cfg.mode != "remote_sandbox":
        raise ValueError(f"smoke requires mode='remote_sandbox', got {cfg.mode!r}")
    if cfg.policy_executor.backend != "sandbox":
        raise ValueError(
            f"smoke requires policy_executor.backend='sandbox', got {cfg.policy_executor.backend!r}"
        )

    harness_dir = _resolve_harness_dir(cfg)
    main_js = harness_dir / "dist" / "main.js"
    if sidecar_mode == "auto":
        effective_sidecar = "real" if main_js.is_file() else "lightweight"
    else:
        effective_sidecar = sidecar_mode
    if effective_sidecar == "real" and not main_js.is_file():
        raise FileNotFoundError(
            f"--sidecar real requires built Pi sidecar: {main_js}. "
            "Build it with: npm --prefix harnesses/pi ci && npm --prefix harnesses/pi run build"
        )

    node_bin = shutil.which(os.path.expanduser(cfg.sidecar.node))
    if not node_bin:
        raise RuntimeError(f"Node.js >= 22.15 not found: {cfg.sidecar.node}")

    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if work_dir is None:
        if keep_work_dir:
            root = Path(tempfile.mkdtemp(prefix="ldm-cloud-smoke-"))
        else:
            temp_ctx = tempfile.TemporaryDirectory(prefix="ldm-cloud-smoke-")
            root = Path(temp_ctx.name)
    else:
        root = work_dir.expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)

    invocation_dir = root / f"smoke-{uuid.uuid4().hex[:12]}"
    invocation_dir.mkdir(parents=True, exist_ok=False)

    ledger_path = invocation_dir / "sandbox_ledger.jsonl"
    run_cfg_path = invocation_dir / "effective_runtime.json"
    run_cfg_path.write_text(
        json.dumps(_runtime_config_to_dict(cfg, ledger_path=ledger_path), indent=2),
        encoding="utf-8",
    )
    effective_cfg = load_runtime_config(run_cfg_path)

    run_dir = invocation_dir / "campaigns" / "mock_dna" / "ldm_harness_compiled" / "seed_0"
    main_ws = run_dir / "harness" / "main" / "sessions" / "main_research" / "workspace"

    server: ThreadingHTTPServer | None = None
    observed_main_bash: list[str] = []
    observed_leaf_bash: dict[str, list[str]] = {}
    orig_from_args = HarnessRuntime.from_args
    try:
        if effective_sidecar == "real":
            server, port, observed_main_bash, observed_leaf_bash = _start_fake_responses_server(main_ws)
            base_url = f"http://127.0.0.1:{port}/v1"
        else:
            sidecar_script = invocation_dir / "lightweight_sidecar.py"
            sidecar_script.write_text(_LIGHTWEIGHT_SIDECAR_SCRIPT, encoding="utf-8")
            lw_transport = _LightweightSidecarTransport(
                sidecar_script,
                harness_dir=harness_dir,
                node_bin=node_bin,
            )
            lw_runtime = HarnessRuntime(effective_cfg, transport=lw_transport)
            HarnessRuntime.from_args = classmethod(lambda cls, *_a, **_kw: lw_runtime)  # type: ignore[method-assign]
            base_url = "http://127.0.0.1:9/v1"

        args = _build_nucleo_args(run_cfg_path, run_dir)
        campaign_runtime = CampaignRuntime.open(
            run_dir,
            task="nucleobench",
            config={"search_method": "ldm_harness_compiled"},
            task_spec=build_mock_task_spec(),
            budget_limits={"outer_iterations": 4, "harness_turns": 20, "policy_harness_turns": 10},
        )
        prepared = PreparedCase(context=MOCK_CONTEXT, model_artifact=invocation_dir / "mock.bin", model_init_args={})
        provider_settings = ProviderSettings(base_url=base_url, model="smoke-model", api_key="smoke-key")
        mcp = ResolvedHarnessMcpConfig(servers=(), named_secrets={})
        gp_cfg = HammingGPUCBConfig()
        domain = NucleoBenchCandidateDomain(MOCK_CONTEXT)
        start_cand = make_start_candidate(MOCK_CONTEXT)
        initial_obs = Observation(
            round_idx=0,
            candidate=start_cand,
            evaluation=EvaluationResult(
                candidate_id=start_cand.candidate_id,
                status="succeeded",
                metrics={"utility": -1.0, "energy": 1.0},
            ),
        )

        print(
            f"[smoke] starting NucleoBench 1+3 + compiled-policy smoke "
            f"(provider={cfg.sandbox.provider}, sidecar={effective_sidecar})",
            flush=True,
        )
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
            if len(expanded.proposals) != 4:
                raise RuntimeError(f"expected 4 proposals from 1+3 tree, got {len(expanded.proposals)}")
            if effective_sidecar == "real":
                _validate_main_bash_outputs(observed_main_bash)
                _validate_leaf_inherited_outputs(observed_leaf_bash)
            print(
                "[smoke] 1+3 tree completed: 4 proposals compiled via sequence_context.mjs; "
                "all 4 leaves verified inherited .ldm-resources/.web-evidence/research.md",
                flush=True,
            )

            admitted = [domain.admit(proposal) for proposal in expanded.proposals]
            write_measured_history(run_dir / "harness", (initial_obs,), MOCK_CONTEXT)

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

            policy_root = run_dir / "policy_harness"
            round_result_file = policy_root / "rounds" / "round_001" / "result.json"

        fault_resume_verified = False
        if not skip_fault_resume:
            print("[smoke] verifying PolicyInfraError abort without runtime_fallback...", flush=True)
            with ExitStack() as fault_stack:
                fault_adapter, fault_controller = nucleo_runtime.open_policy(
                    args,
                    campaign_runtime,
                    provider_settings,
                    prepared,
                    mcp,
                    stack=fault_stack,
                    benchmark_clock=None,
                    gp_config=gp_cfg,
                )
                round_input = fault_adapter.build_selection_round(
                    round_index=1,
                    history=bo_history,
                    candidates=admitted,
                    representations=representations,
                    q0=np.full(len(admitted), 0.25, dtype=float),
                    baseline_predictions=baseline_preds,
                    valid_proposal_occurrences=len(admitted),
                )
                fault_controller.executor = _OneShotInfraFaultExecutor(fault_controller.executor)
                try:
                    fault_controller.resolve(round_input)
                except PolicyInfraError:
                    pass
                else:
                    raise RuntimeError("expected PolicyInfraError during simulated fault injection")
            if round_result_file.exists() or (policy_root / "active_policy.json").exists():
                raise RuntimeError("PolicyInfraError must not write result.json or active_policy.json")
            fault_resume_verified = True
            print("[smoke] PolicyInfraError aborted cleanly without fallback; resuming...", flush=True)

        with ExitStack() as resume_stack:
            policy_adapter, policy_controller = nucleo_runtime.open_policy(
                args,
                campaign_runtime,
                provider_settings,
                prepared,
                mcp,
                stack=resume_stack,
                benchmark_clock=None,
                gp_config=gp_cfg,
            )
            if not isinstance(policy_controller.executor, SandboxPolicyExecutor):
                raise RuntimeError(f"expected SandboxPolicyExecutor, got {type(policy_controller.executor).__name__}")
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
            if compiled.source != "artifact" or compiled.degraded:
                raise RuntimeError(f"unexpected compiled policy result: source={compiled.source}, degraded={compiled.degraded}")
            print(
                f"[smoke] compiled policy accepted via SandboxPolicyExecutor "
                f"(stage={compiled.stage}, alpha={compiled.alpha}, eta={compiled.eta})",
                flush=True,
            )

        write_fork_provenance(run_dir / "harness", compiled_policy=True)
        provenance_entry: dict[str, Any] = {}
        pilot_execution._mark_completed(
            provenance_entry,
            SimpleNamespace(output_root=invocation_dir, selection_protocol="best_so_far"),
            SimpleNamespace(run_dir=run_dir, method="ldm_harness_compiled"),
        )
        for pool_name in ("main_research", "proposal_round_0001", "policy"):
            pool_manifest = provenance_entry["harness"][pool_name][0]
            if pool_manifest.get("tool_backend") != "remote":
                raise RuntimeError(f"pool {pool_name} missing tool_backend='remote' provenance")

        created_sids = _ledger_created_sids(ledger_path)
        statuses, leaked = _inspect_sid_statuses(effective_cfg, created_sids)
        if leaked:
            _cleanup_own_sids(effective_cfg, leaked)
            statuses, leaked = _inspect_sid_statuses(effective_cfg, created_sids)
            raise RuntimeError(f"detected leaked self-created sandboxes: {leaked} (statuses={statuses})")

        provider_type = str(effective_cfg.sandbox.providers[effective_cfg.sandbox.provider]["type"])
        return {
            "ok": True,
            "provider": effective_cfg.sandbox.provider,
            "provider_type": provider_type,
            "sidecar_mode": effective_sidecar,
            "proposals": len(expanded.proposals),
            "leaf_inheritance_verified": True,
            "policy_stage": compiled.stage,
            "policy_alpha": compiled.alpha,
            "policy_eta": compiled.eta,
            "fault_resume_verified": fault_resume_verified,
            "created_sids": created_sids,
            "sid_statuses": statuses,
            "leaked_sids": leaked,
        }
    except BaseException:
        created_sids = _ledger_created_sids(ledger_path)
        if created_sids:
            _cleanup_own_sids(effective_cfg, created_sids)
        raise
    finally:
        HarnessRuntime.from_args = orig_from_args  # type: ignore[method-assign]
        if server is not None:
            server.shutdown()
            server.server_close()
        if temp_ctx is not None:
            temp_ctx.cleanup()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run an end-to-end cloud sandbox smoke (NucleoBench 1+3 + compiled policy + "
            "fault-abort/resume + zero-leak SID verification) driven strictly by --runtime-config."
        )
    )
    parser.add_argument(
        "--runtime-config",
        type=Path,
        default=None,
        help=f"Path to runtime YAML/JSON config (defaults to ${RUNTIME_CONFIG_ENV}).",
    )
    parser.add_argument(
        "--sidecar",
        choices=("auto", "real", "lightweight"),
        default="auto",
        help="Sidecar mode: 'real' (harnesses/pi/dist/main.js), 'lightweight' (protocol 0.5.0 Python driver), or 'auto'.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Optional working directory for smoke artifacts and ledger.",
    )
    parser.add_argument(
        "--keep-work-dir",
        action="store_true",
        help="Preserve temporary working directory after completion.",
    )
    parser.add_argument(
        "--skip-fault-resume",
        action="store_true",
        help="Skip the simulated PolicyInfraError abort-and-resume check.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config_path = args.runtime_config
    if config_path is None:
        raw_env = os.environ.get(RUNTIME_CONFIG_ENV, "").strip()
        if not raw_env:
            parser.error(f"pass --runtime-config PATH or set {RUNTIME_CONFIG_ENV}")
        config_path = Path(raw_env)
    summary = run_smoke(
        config_path,
        sidecar_mode=args.sidecar,
        work_dir=args.work_dir,
        keep_work_dir=args.keep_work_dir,
        skip_fault_resume=args.skip_fault_resume,
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
