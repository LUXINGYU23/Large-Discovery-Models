"""Tests for generic resident JSONL Docker scorers, pools, routing, and core generalizations."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

import ldm_rl.cases.warm_scorer as warm_mod
import ldm_rl.cli as cli_mod
import ldm_rl.scheduler.runtime as runtime_mod
from ldm_rl.cases.config import CaseConfig, resolve_case_config_path
from ldm_rl.cases.db import db_evaluate
from ldm_rl.cases.resident_scorer import (
    ResidentJsonlDockerScorer,
    ResidentScorerCollection,
    ResidentScorerPool,
    RoutingScorerRunner,
    build_resident_scorer_pool,
    load_resident_scorers_config,
)
from ldm_rl.cases.scorer import (
    ScorerInfraError,
    build_scorer_runner,
    format_docker_gpu_arg,
    scorer_dispatch_hook,
)
from ldm_rl.episode.runners import _count_matching_pending_episodes
from ldm_rl.sandbox.config import Execution


def _write_fake_worker_script(path: Path) -> Path:
    script = """\
import json
import os
import sys
import time
from pathlib import Path

mode = os.environ.get("FAKE_WORKER_MODE", "normal")
if mode == "exit_before_ready":
    sys.stderr.write("fatal startup crash\\n")
    sys.stderr.flush()
    sys.exit(7)
if mode == "bad_ready":
    sys.stdout.write("NOT JSON\\n")
    sys.stdout.flush()
    sys.exit(0)
if mode == "missing_rev_ready":
    sys.stdout.write(json.dumps({"type": "ready", "device": "cuda:0"}) + "\\n")
    sys.stdout.flush()
    time.sleep(5)
    sys.exit(0)
if mode == "wrong_rev_ready":
    sys.stdout.write(json.dumps({"type": "ready", "model_revision": "rev-mismatch", "device": "cuda:0"}) + "\\n")
    sys.stdout.flush()
    time.sleep(5)
    sys.exit(0)
if mode == "hang_ready":
    time.sleep(30)
    sys.exit(0)

rev = os.environ.get("FAKE_WORKER_REV", "rev-esmfold2-abc123")
ready = {"type": "ready", "model_revision": rev, "device": "cuda:0"}
sys.stdout.write(json.dumps(ready) + "\\n")
sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    job_id = req["id"]
    cand = json.loads(Path(req["candidate_path"]).read_text(encoding="utf-8"))
    out_dir = Path(req["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seq = cand.get("sequence", "")
    action = cand.get("action")
    if seq.startswith("CRASH"):
        sys.stderr.write("worker segfaulting now\\n")
        sys.stderr.flush()
        os._exit(139)
    if seq.startswith("MALFORMED"):
        sys.stdout.write("{broken json\\n")
        sys.stdout.flush()
        continue
    if seq.startswith("MISSINGSTATUS"):
        sys.stdout.write(json.dumps({"type": "result", "id": job_id, "exit_code": 0}) + "\\n")
        sys.stdout.flush()
        continue
    if seq.startswith("BADCODE"):
        report_path = out_dir / "report.json"
        report_path.write_text(json.dumps({"status": "succeeded", "metrics": {"objective": 0.5}}), encoding="utf-8")
        sys.stdout.write(json.dumps({
            "type": "result",
            "id": job_id,
            "status": "succeeded",
            "exit_code": 1,
            "report_path": str(report_path),
            "reward_path": None,
        }) + "\\n")
        sys.stdout.flush()
        continue
    if seq.startswith("INFRAREWARD"):
        report_path = out_dir / "report.json"
        reward_path = out_dir / "reward.json"
        report_path.write_text(json.dumps({"status": "infra_error", "metrics": {}}), encoding="utf-8")
        reward_path.write_text(json.dumps({"reward": 0.0}), encoding="utf-8")
        sys.stdout.write(json.dumps({
            "type": "result",
            "id": job_id,
            "status": "infra_error",
            "exit_code": 2,
            "report_path": str(report_path),
            "reward_path": str(reward_path),
        }) + "\\n")
        sys.stdout.flush()
        continue
    if seq.startswith("BADREWARDTYPE"):
        report_path = out_dir / "report.json"
        report_path.write_text(json.dumps({"status": "succeeded", "metrics": {"objective": 0.5}}), encoding="utf-8")
        sys.stdout.write(json.dumps({
            "type": "result",
            "id": job_id,
            "status": "succeeded",
            "exit_code": 0,
            "report_path": str(report_path),
            "reward_path": 123,
        }) + "\\n")
        sys.stdout.flush()
        continue
    if seq.startswith("MISSINGREPORT"):
        sys.stdout.write(json.dumps({
            "type": "result",
            "id": job_id,
            "status": "succeeded",
            "exit_code": 0,
            "report_path": str(out_dir / "does_not_exist.json"),
            "reward_path": None,
        }) + "\\n")
        sys.stdout.flush()
        continue
    if seq.startswith("WRONGID"):
        sys.stdout.write(json.dumps({
            "type": "result",
            "id": "wrong",
            "status": "succeeded",
            "exit_code": 0,
            "report_path": str(out_dir / "report.json"),
        }) + "\\n")
        sys.stdout.flush()
        continue
    if seq.startswith("SLEEP"):
        time.sleep(10)
        continue
    if seq.startswith("SPAM"):
        for i in range(4000):
            sys.stderr.write(f"job noise {i:04d} " + ("y" * 60) + "\\n")
        sys.stderr.flush()
    if seq.startswith("INFRA") or action == "infra":
        (out_dir / "reward.json").write_text(json.dumps({"reward": 999.0}), encoding="utf-8")
        (out_dir / "reward.txt").write_text("999.0\\n", encoding="utf-8")
        report_path = out_dir / "report.json"
        report_path.write_text(
            json.dumps({"status": "infra_error", "metrics": {}, "error": "cuda oom", "pid": os.getpid()}),
            encoding="utf-8",
        )
        sys.stdout.write(json.dumps({
            "type": "result",
            "id": job_id,
            "status": "infra_error",
            "exit_code": 2,
            "report_path": str(report_path),
            "reward_path": None,
            "timing_sec": 0.01,
        }) + "\\n")
        sys.stdout.flush()
        continue
    if seq.startswith("CUSTOMBAD"):
        report_path = out_dir / "report.json"
        reward_path = out_dir / "reward.json"
        report_path.write_text(
            json.dumps({"status": "invalid", "reason": "domain_reject", "metrics": {}, "pid": os.getpid()}),
            encoding="utf-8",
        )
        reward_path.write_text(json.dumps({"reward": 0.0}), encoding="utf-8")
        sys.stdout.write(json.dumps({
            "type": "result",
            "id": job_id,
            "status": "invalid",
            "exit_code": 0,
            "report_path": str(report_path),
            "reward_path": str(reward_path),
        }) + "\\n")
        sys.stdout.flush()
        continue

    score = float(len(seq)) / 100.0
    report_path = out_dir / "report.json"
    reward_path = out_dir / "reward.json"
    report_path.write_text(
        json.dumps({
            "status": "succeeded",
            "metrics": {"objective": score},
            "details": {"pid": os.getpid(), "has_task_spec": bool(req.get("task_spec_path"))},
        }),
        encoding="utf-8",
    )
    reward_path.write_text(json.dumps({"reward": score}), encoding="utf-8")
    sys.stdout.write(json.dumps({
        "type": "result",
        "id": job_id,
        "status": "succeeded",
        "exit_code": 0,
        "report_path": str(report_path),
        "reward_path": str(reward_path),
        "timing_sec": 0.02,
    }) + "\\n")
    sys.stdout.flush()
"""
    path.write_text(script, encoding="utf-8")
    return path


def _make_minimal_case(tmp_path: Path, *, failure_reasons=None, model_revision: str = "rev-esmfold2-abc123") -> CaseConfig:
    case_dir = tmp_path / "case_res"
    (case_dir / "public").mkdir(parents=True, exist_ok=True)
    spec_path = case_dir / "verifier" / "task_spec.json"
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(json.dumps({"model_revision": model_revision}), encoding="utf-8")
    spec_path.chmod(0o644)
    return CaseConfig(
        case_id="c001",
        version="1",
        metric="objective",
        direction="maximize",
        candidate={"type": "json", "max_bytes": 16384},
        images={"agent": "agent:v1", "scorer": "my-verifier:v1"},
        scorer={
            "argv": ["python3", "/opt/bench/worker.py", "--candidate", "{candidate}", "--report", "{report}"],
            "static_ro_mounts": [{"source": str(spec_path), "target": "/verifier/task_spec.json"}],
            "infra_exit_codes": [2],
            "timeout_sec": 2,
            "gpu": "4",
        },
        bo={},
        reward={},
        public={
            "metric_keys": ["objective"],
            "failure_reasons": list(failure_reasons or ["invalid_candidate", "domain_reject", "scorer_failed", "timeout"]),
        },
        campaign={},
        root=case_dir,
        backend="discovery_bench",
    )


def test_resident_scorer_docker_command_flags_gpu_and_cpu_modes(tmp_path):
    models_dir = tmp_path / "models" / "weights"
    assets_dir = tmp_path / "assets" / "data"
    work_dir = tmp_path / "work"
    models_dir.mkdir(parents=True)
    assets_dir.mkdir(parents=True)
    work_dir.mkdir()

    with pytest.raises(ValueError, match="entrypoint"):
        ResidentJsonlDockerScorer(image="my-verifier:v1")

    scorer = ResidentJsonlDockerScorer(
        image="my-verifier:v1",
        entrypoint=["python3", "/opt/bench/worker.py", "--worker-jsonl"],
        static_mounts=[(models_dir, "/models/weights"), (assets_dir, "/assets/data")],
        run_dir=work_dir,
        run_id="run-xyz",
    )
    gpu_cmd = scorer._build_docker_command(
        image="my-verifier:v1",
        container_name="ldm-resident-worker-test",
        work_dir=work_dir,
        static_mounts=scorer._static_mounts,
        gpu_arg="device=4",
        resources={"gpu": "4"},
    )
    assert gpu_cmd[:6] == ["docker", "run", "-i", "--rm", "--pull=never", "--name"]
    assert "--network=none" in gpu_cmd
    assert "--read-only" in gpu_cmd
    assert "--cap-drop=ALL" in gpu_cmd
    assert "--security-opt=no-new-privileges" in gpu_cmd
    assert gpu_cmd[gpu_cmd.index("--user") + 1] == "65534:65534"
    assert gpu_cmd[gpu_cmd.index("--tmpfs") + 1] == "/tmp:rw,exec,size=4g,mode=1777"
    assert gpu_cmd[gpu_cmd.index("--gpus") + 1] == "device=4"
    assert "ldm-rl-resident=1" in gpu_cmd
    assert "ldm-run-id=run-xyz" in gpu_cmd
    assert f"{models_dir.resolve()}:/models/weights:ro" in gpu_cmd
    assert f"{assets_dir.resolve()}:/assets/data:ro" in gpu_cmd
    assert f"{work_dir.resolve()}:/work:rw" in gpu_cmd
    assert gpu_cmd[-4:] == ["my-verifier:v1", "python3", "/opt/bench/worker.py", "--worker-jsonl"]

    # CPU-only worker omits --gpus cleanly
    cpu_cmd = scorer._build_docker_command(
        image="my-verifier:v1",
        container_name="ldm-resident-worker-cpu",
        work_dir=work_dir,
        static_mounts=scorer._static_mounts,
        gpu_arg=None,
        resources=None,
    )
    assert "--gpus" not in cpu_cmd

    # Conflicting constructor gpu vs resources['gpu'] rejected
    scorer_gpu4 = ResidentJsonlDockerScorer(
        image="my-verifier:v1",
        entrypoint=["python3", "/opt/bench/worker.py", "--worker-jsonl"],
        gpu="4",
        run_dir=work_dir,
    )
    with pytest.raises(ScorerInfraError, match="GPU mismatch"):
        scorer_gpu4._resolve_gpu_arg({"gpu": "3"})


def test_resident_scorer_lifecycle_infra_error_crash_timeout_and_stderr(tmp_path):
    worker_script = _write_fake_worker_script(tmp_path / "fake_worker.py")
    case = _make_minimal_case(tmp_path)
    run_dir = tmp_path / "worker_run"
    dispatches = []

    with ResidentJsonlDockerScorer(
        image="my-verifier:v1",
        run_dir=run_dir,
        init_timeout_sec=10,
        command_override=[sys.executable, "-u", str(worker_script)],
        stderr_buffer_lines=20,
    ) as scorer:
        with scorer_dispatch_hook(lambda info: dispatches.append(dict(info))):
            pub1, rec1 = db_evaluate(case, scorer, {"sequence": "A" * 110})
            assert pub1 == {"status": "succeeded", "reason": None, "metrics": {"objective": 1.1}}
            assert rec1["details"]["has_task_spec"] is True
            pid1 = rec1["details"]["pid"]
            assert scorer.ready_info == {"type": "ready", "model_revision": "rev-esmfold2-abc123", "device": "cuda:0"}
            assert scorer.descriptor("my-verifier:v1")["model_revision"] == "rev-esmfold2-abc123"
            assert len(dispatches) == 1 and "job_id" in dispatches[0] and "container" in dispatches[0]

            # Heavy stderr spam does not deadlock and keeps bounded tail
            pub2, rec2 = db_evaluate(case, scorer, {"sequence": "SPAM" + "A" * 106})
            assert pub2["status"] == "succeeded"
            assert rec2["details"]["pid"] == pid1
            assert len(scorer.stderr_tail) == 20

            # Custom declared failure reason passes through and keeps worker alive
            pub_bad, rec_bad = db_evaluate(case, scorer, {"sequence": "CUSTOMBAD" + "A" * 100})
            assert pub_bad == {"status": "invalid", "reason": "domain_reject", "metrics": {}}
            assert rec_bad["pid"] == pid1

            # Per-job exit_code=2 raises ScorerInfraError(ambiguous=False) and keeps worker alive
            with pytest.raises(ScorerInfraError) as exc_infra:
                db_evaluate(case, scorer, {"sequence": "INFRA" + "A" * 105})
            assert exc_infra.value.ambiguous is False
            pub_after_infra, rec_after_infra = db_evaluate(case, scorer, {"sequence": "C" * 120})
            assert pub_after_infra["status"] == "succeeded"
            assert rec_after_infra["details"]["pid"] == pid1

            # Crash post-dispatch raises ambiguous=True and replaces worker
            with pytest.raises(ScorerInfraError) as exc_crash:
                db_evaluate(case, scorer, {"sequence": "CRASH" + "A" * 105})
            assert exc_crash.value.ambiguous is True and exc_crash.value.job_id is not None
            pub_after_crash, rec_after_crash = db_evaluate(case, scorer, {"sequence": "E" * 115})
            assert pub_after_crash["status"] == "succeeded"
            pid2 = rec_after_crash["details"]["pid"]
            assert pid2 != pid1

            # Malformed JSON post-dispatch replaces worker
            with pytest.raises(ScorerInfraError) as exc_bad:
                db_evaluate(case, scorer, {"sequence": "MALFORMED" + "A" * 101})
            assert exc_bad.value.ambiguous is True
            pub_after_bad, rec_after_bad = db_evaluate(case, scorer, {"sequence": "F" * 112})
            assert pub_after_bad["status"] == "succeeded"
            pid3 = rec_after_bad["details"]["pid"]
            assert pid3 != pid2

            # Timeout kills worker, raises ambiguous ScorerInfraError (H6a/H6b), replaces worker
            with pytest.raises(ScorerInfraError, match="timed out") as exc_to:
                db_evaluate(case, scorer, {"sequence": "SLEEP" + "A" * 105})
            assert exc_to.value.ambiguous is True
            pub_after_to, rec_after_to = db_evaluate(case, scorer, {"sequence": "G" * 108})
            assert pub_after_to["status"] == "succeeded"
            assert rec_after_to["details"]["pid"] != pid3

            # Concurrent calls serialize cleanly
            results: list[float] = []
            errors: list[Exception] = []

            def _call(idx: int) -> None:
                try:
                    p, _ = db_evaluate(case, scorer, {"sequence": "A" * (100 + idx)})
                    results.append(p["metrics"]["objective"])
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=_call, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert not errors and sorted(results) == [1.0, 1.01, 1.02, 1.03]

    assert list(run_dir.iterdir()) == []


@pytest.mark.parametrize(
    "bad_seq_prefix",
    ["MISSINGSTATUS", "BADCODE", "INFRAREWARD", "BADREWARDTYPE", "MISSINGREPORT", "WRONGID"],
)
def test_resident_scorer_strict_envelope_validation_triggers_replacement(tmp_path, bad_seq_prefix):
    worker_script = _write_fake_worker_script(tmp_path / "fake_worker.py")
    cand = tmp_path / "candidate.json"
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    with ResidentJsonlDockerScorer(
        image="my-verifier:v1",
        init_timeout_sec=10,
        command_override=[sys.executable, "-u", str(worker_script)],
    ) as scorer:
        cand.write_text(json.dumps({"sequence": "A" * 50}), encoding="utf-8")
        assert scorer.run("my-verifier:v1", [(cand, "/input/candidate.json", True), (out_dir, "/output", False)], [], 5, {}) == 0
        pid_before = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))["details"]["pid"]

        cand.write_text(json.dumps({"sequence": bad_seq_prefix + "A" * 40}), encoding="utf-8")
        with pytest.raises(ScorerInfraError) as exc_info:
            scorer.run("my-verifier:v1", [(cand, "/input/candidate.json", True), (out_dir, "/output", False)], [], 5, {})
        assert exc_info.value.ambiguous is True

        cand.write_text(json.dumps({"sequence": "B" * 50}), encoding="utf-8")
        assert scorer.run("my-verifier:v1", [(cand, "/input/candidate.json", True), (out_dir, "/output", False)], [], 5, {}) == 0
        pid_after = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))["details"]["pid"]
        assert pid_after != pid_before


def test_resident_scorer_reuse_rejects_incompatible_gpu_image_mounts_and_revision(tmp_path):
    worker_script = _write_fake_worker_script(tmp_path / "fake_worker.py")
    models_a = tmp_path / "models_a" / "weights"
    models_b = tmp_path / "models_b" / "weights"
    assets_a = tmp_path / "assets_a" / "data"
    assets_b = tmp_path / "assets_b" / "data"
    item_ok = assets_a / "t1"
    item_other = assets_b / "t2"
    for p in (models_a, models_b, assets_a, assets_b, item_ok, item_other):
        p.mkdir(parents=True)

    cand = tmp_path / "candidate.json"
    cand.write_text(json.dumps({"sequence": "A" * 50}), encoding="utf-8")
    spec_ok = tmp_path / "task_spec_ok.json"
    spec_ok.write_text(json.dumps({"model_revision": "rev-esmfold2-abc123"}), encoding="utf-8")
    spec_other = tmp_path / "task_spec_other.json"
    spec_other.write_text(json.dumps({"model_revision": "rev-esmfold2-other"}), encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    base_mounts = [
        (cand, "/input/candidate.json", True),
        (out_dir, "/output", False),
        (spec_ok, "/verifier/task_spec.json", True),
        (item_ok, "/assets/current", True),
    ]

    with ResidentJsonlDockerScorer(
        image="my-verifier:v1",
        static_mounts={"/models/weights": models_a, "/assets/data": assets_a},
        init_timeout_sec=10,
        command_override=[sys.executable, "-u", str(worker_script)],
    ) as scorer:
        assert scorer.run("my-verifier:v1", base_mounts, [], 5, {}, resources={"gpu": "4"}) == 0

        with pytest.raises(ScorerInfraError, match="gpu="):
            scorer.run("my-verifier:v1", base_mounts, [], 5, {}, resources={"gpu": "5"})
        with pytest.raises(ScorerInfraError, match="image"):
            scorer.run("my-verifier:v2", base_mounts, [], 5, {}, resources={"gpu": "4"})
        with pytest.raises(ScorerInfraError, match="static mount mismatch"):
            scorer.run(
                "my-verifier:v1",
                [(cand, "/input/candidate.json", True), (out_dir, "/output", False), (models_b, "/models/weights", True)],
                [], 5, {}, resources={"gpu": "4"},
            )
        with pytest.raises(ScorerInfraError, match="not backed by a compatible configured static mount"):
            scorer.run(
                "my-verifier:v1",
                [(cand, "/input/candidate.json", True), (out_dir, "/output", False), (item_other, "/assets/current", True)],
                [], 5, {}, resources={"gpu": "4"},
            )
        with pytest.raises(ScorerInfraError, match="model_revision"):
            scorer.run(
                "my-verifier:v1",
                [(cand, "/input/candidate.json", True), (out_dir, "/output", False), (spec_other, "/verifier/task_spec.json", True)],
                [], 5, {}, resources={"gpu": "4"},
            )


@pytest.mark.parametrize(
    "worker_mode",
    ["exit_before_ready", "bad_ready", "missing_rev_ready", "wrong_rev_ready", "hang_ready"],
)
def test_resident_scorer_startup_failures_are_not_ambiguous(monkeypatch, tmp_path, worker_mode):
    worker_script = _write_fake_worker_script(tmp_path / "fake_worker.py")
    monkeypatch.setenv("FAKE_WORKER_MODE", worker_mode)
    cand = tmp_path / "candidate.json"
    cand.write_text(json.dumps({"sequence": "A" * 50}), encoding="utf-8")
    spec = tmp_path / "task_spec.json"
    spec.write_text(json.dumps({"model_revision": "rev-esmfold2-abc123"}), encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    with ResidentJsonlDockerScorer(
        image="my-verifier:v1",
        init_timeout_sec=0.5,
        command_override=[sys.executable, "-u", str(worker_script)],
    ) as scorer:
        with pytest.raises(ScorerInfraError) as exc_info:
            scorer.run(
                "my-verifier:v1",
                [(cand, "/input/candidate.json", True), (spec, "/verifier/task_spec.json", True), (out_dir, "/output", False)],
                [], 5, {},
            )
        assert exc_info.value.ambiguous is False


def test_resident_scorer_no_reward_copied_on_infra_error_even_with_stale_files(tmp_path):
    worker_script = _write_fake_worker_script(tmp_path / "fake_worker.py")
    cand = tmp_path / "candidate.json"
    cand.write_text(json.dumps({"sequence": "INFRA" + "A" * 45}), encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    with ResidentJsonlDockerScorer(
        image="my-verifier:v1",
        init_timeout_sec=10,
        command_override=[sys.executable, "-u", str(worker_script)],
    ) as scorer:
        rc = scorer.run("my-verifier:v1", [(cand, "/input/candidate.json", True), (out_dir, "/output", False)], [], 5, {})
        assert rc == 2
        assert (out_dir / "report.json").is_file()
        assert not (out_dir / "reward.json").exists()
        assert not (out_dir / "reward.txt").exists()


def test_resident_scorer_rejects_succeeded_envelope_with_infra_report(tmp_path):
    worker_script = tmp_path / "lying_worker.py"
    worker_script.write_text(
        """\
import json, sys
from pathlib import Path
sys.stdout.write(json.dumps({"type": "ready", "model_revision": "rev-1"}) + "\\n")
sys.stdout.flush()
for line in sys.stdin:
    req = json.loads(line)
    out = Path(req["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    report = out / "report.json"
    report.write_text(json.dumps({"status": "infra_error", "error": "hidden oom"}), encoding="utf-8")
    (out / "reward.json").write_text(json.dumps({"reward": 1.0}), encoding="utf-8")
    (out / "reward.txt").write_text("1.0\\n", encoding="utf-8")
    sys.stdout.write(json.dumps({
        "type": "result",
        "id": req["id"],
        "status": "succeeded",
        "exit_code": 0,
        "report_path": str(report),
        "reward_path": str(out / "reward.json"),
    }) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )
    cand = tmp_path / "cand.json"
    cand.write_text(json.dumps({"sequence": "A" * 60}), encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    with ResidentJsonlDockerScorer(
        image="my-verifier:v1",
        expected_model_revision="rev-1",
        run_dir=tmp_path / "work",
        command_override=[sys.executable, str(worker_script)],
        init_timeout_sec=10.0,
    ) as scorer:
        with pytest.raises(ScorerInfraError, match="protocol mismatch") as exc_info:
            scorer.run("my-verifier:v1", [(cand, "/input/candidate.json", True), (out_dir, "/output", False)], [], 10.0, {})
        assert exc_info.value.ambiguous is True
        assert not (out_dir / "reward.json").exists()
        assert not (out_dir / "reward.txt").exists()


def test_resident_scorer_docker_cleanup_failure_blocks_replacement_until_cleaned(monkeypatch, tmp_path):
    rm_calls = []
    rm_responses = [
        SimpleNamespace(returncode=1, stdout="", stderr="Error response from daemon: busy"),
        SimpleNamespace(returncode=1, stdout="", stderr="Error: No such container: ldm-resident-worker-deadbeef"),
    ]

    class _FakeProc:
        stdin = SimpleNamespace(close=lambda: None)
        stdout = SimpleNamespace(close=lambda: None)
        stderr = SimpleNamespace(close=lambda: None)

        def poll(self):
            return 0

    def fake_run(cmd, **kw):
        rm_calls.append(cmd)
        return rm_responses.pop(0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    scorer = ResidentJsonlDockerScorer(
        image="my-verifier:v1",
        entrypoint=["python3", "/opt/bench/worker.py", "--worker-jsonl"],
        gpu="4",
    )
    scorer._proc = _FakeProc()
    scorer._container_name = "ldm-resident-worker-deadbeef"

    assert scorer._kill_locked() is False
    assert scorer.cleanup_failed is True
    assert scorer._container_name == "ldm-resident-worker-deadbeef"

    cand = tmp_path / "candidate.json"
    cand.write_text(json.dumps({"sequence": "A" * 50}), encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    with pytest.raises(ScorerInfraError, match="failed cleanup"):
        scorer.run("my-verifier:v1", [(cand, "/input/candidate.json", True), (out_dir, "/output", False)], [], 5, {})

    assert scorer.retry_cleanup() is True
    assert scorer.cleanup_failed is False
    assert scorer._container_name is None
    assert rm_calls == [
        ["docker", "rm", "-f", "ldm-resident-worker-deadbeef"],
        ["docker", "rm", "-f", "ldm-resident-worker-deadbeef"],
    ]


def test_resident_scorer_close_raises_on_failed_container_removal(monkeypatch, tmp_path):
    class _FakeProc:
        stdin = SimpleNamespace(close=lambda: None)
        stdout = SimpleNamespace(close=lambda: None)
        stderr = SimpleNamespace(close=lambda: None)

        def poll(self):
            return 0

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: SimpleNamespace(returncode=1, stdout="", stderr="daemon unreachable"),
    )
    scorer = ResidentJsonlDockerScorer(
        image="my-verifier:v1",
        entrypoint=["python3", "/opt/bench/worker.py", "--worker-jsonl"],
        gpu="4",
    )
    scorer._proc = _FakeProc()
    scorer._container_name = "ldm-resident-worker-stuck123"
    with pytest.raises(ScorerInfraError, match="failed to remove resident worker container ldm-resident-worker-stuck123") as exc_info:
        scorer.close()
    assert exc_info.value.ambiguous is True
    assert scorer.cleanup_failed is True


def test_resident_scorer_defaults_cpus_8_and_checks_expected_image_id(monkeypatch, tmp_path):
    scorer = ResidentJsonlDockerScorer(
        image="my-verifier:v1",
        entrypoint=["python3", "/opt/bench/worker.py", "--worker-jsonl"],
        gpu="4",
        expected_image_id="sha256:" + "a" * 64,
    )
    assert scorer._cpus == 8
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: SimpleNamespace(returncode=0, stdout="sha256:" + "b" * 64 + "\n", stderr=""),
    )
    with pytest.raises(ScorerInfraError, match="image ID mismatch") as exc_info:
        scorer.start()
    assert exc_info.value.ambiguous is False


def test_resident_scorer_pool_collection_and_routing_runner(tmp_path):
    assert load_resident_scorers_config(None) == []
    assert build_resident_scorer_pool({}) is None

    # Invalid configs
    with pytest.raises(ValueError, match="entrypoint"):
        load_resident_scorers_config({"scorers": {"resident": [{"image": "img:v1"}]}})
    with pytest.raises(ValueError, match="duplicate enabled"):
        load_resident_scorers_config({
            "scorers": {
                "resident": [
                    {"image": "img:v1", "entrypoint": ["py"]},
                    {"image": "img:v1", "entrypoint": ["py"]},
                ]
            }
        })
    with pytest.raises(ValueError, match="boolean GPU ID"):
        load_resident_scorers_config({"scorers": {"resident": [{"image": "img:v1", "entrypoint": ["py"], "gpus": [True]}]}})
    with pytest.raises(ValueError, match="must match len\\(gpus\\)"):
        load_resident_scorers_config({
            "scorers": {"resident": [{"image": "img:v1", "entrypoint": ["py"], "gpus": [0, 1], "workers": 3}]}
        })

    # GPU 0 normalized to "0" (never treated as falsy/disabled)
    cfgs = load_resident_scorers_config({
        "scorers": {
            "resident": [
                {
                    "name": "gpu-pool",
                    "image": "gpu-ver:v1",
                    "entrypoint": ["python3", "/w.py"],
                    "gpus": [0, 1],
                    "mounts": [{"source": str(tmp_path), "target": "/assets/data"}],
                },
                {
                    "name": "cpu-pool",
                    "image": "cpu-ver:v1",
                    "entrypoint": ["python3", "/cpu.py"],
                    "workers": 2,
                },
                {
                    "name": "disabled-pool",
                    "enabled": False,
                    "image": "skip:v1",
                    "entrypoint": ["python3", "/skip.py"],
                },
            ]
        }
    })
    assert [c["name"] for c in cfgs] == ["gpu-pool", "cpu-pool"]
    assert cfgs[0]["gpus"] == ["0", "1"]
    assert format_docker_gpu_arg(cfgs[0]["gpus"][0]) == "device=0"
    assert cfgs[1]["gpus"] == [] and cfgs[1]["workers"] == 2

    built = build_resident_scorer_pool({
        "scorers": {
            "resident": [
                {"image": "gpu-ver:v1", "entrypoint": ["python3", "/w.py"], "gpus": [0]},
                {"image": "cpu-ver:v1", "entrypoint": ["python3", "/cpu.py"], "workers": 1},
            ]
        }
    })
    assert isinstance(built, ResidentScorerCollection)
    assert built.images == ("gpu-ver:v1", "cpu-ver:v1")
    assert built.max_workers == 2

    class FakeWorker:
        def __init__(self, label: str, *, fail_close: bool = False):
            self.label = label
            self.fail_close = fail_close
            self.calls: list[dict[str, Any]] = []
            self.closed = False

        def run(self, image, mounts, command, seconds, env, *, resources=None):
            self.calls.append({"image": image, "resources": resources})
            time.sleep(0.03)
            return 0

        def close(self):
            self.closed = True
            if self.fail_close:
                raise RuntimeError(f"{self.label} stuck")

    w0, w1 = FakeWorker("w0"), FakeWorker("w1")
    gpu_pool = ResidentScorerPool(gpus=["4", "6"], image="gpu-ver:v1", workers=[w0, w1])
    w_cpu = FakeWorker("cpu", fail_close=True)
    cpu_pool = ResidentScorerPool(image="cpu-ver:v1", workers=[w_cpu])
    coll = ResidentScorerCollection([gpu_pool, cpu_pool])

    def _invoke():
        assert gpu_pool.run("gpu-ver:v1", [], ["python3", "/w.py"], 30, {}, resources={"gpu": "0", "threads": 8}) == 0

    t1 = threading.Thread(target=_invoke)
    t2 = threading.Thread(target=_invoke)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert len(w0.calls) + len(w1.calls) == 2
    assert all("gpu" not in c["resources"] for c in (w0.calls + w1.calls))

    runner = build_scorer_runner(Execution(), {}, resident_pool=coll)
    assert isinstance(runner, RoutingScorerRunner)
    sem = threading.Semaphore(3)
    runner._slot_semaphore = sem
    assert runner.fallback._slot_semaphore is sem
    assert runner.needs_world_accessible_mounts is True
    assert runner.descriptor("gpu-ver:v1")["runner"] == "resident_jsonl_pool"
    assert runner.descriptor("other-ver:v1")["runner"] == "local_docker"
    assert runner.run("cpu-ver:v1", [], [], 10, {}, resources={"gpu": "2"}) == 0
    assert w_cpu.calls[0]["resources"] == {"gpu": "2"}

    with pytest.raises(ScorerInfraError, match="cpu stuck"):
        coll.close()
    assert w0.closed and w1.closed and w_cpu.closed
    with pytest.raises(ScorerInfraError, match="closed"):
        gpu_pool.run("gpu-ver:v1", [], [], 10, {})


def test_warm_scorer_oversized_ro_dir_rejects_and_file_falls_back(monkeypatch, tmp_path):
    big_dir = tmp_path / "big_assets"
    big_dir.mkdir()
    (big_dir / "weights.bin").write_bytes(b"x" * 2048)

    big_file = tmp_path / "single.bin"
    big_file.write_bytes(b"y" * 2048)

    encode_calls = []
    eph_calls = []
    monkeypatch.setattr(warm_mod, "_encode_mounts", lambda m: encode_calls.append(m) or [])
    dummy_pool = SimpleNamespace(max_body_bytes=1024, ephemeral_memory_threshold_gb=20.0)
    runner = warm_mod.WarmServiceScorerRunner(dummy_pool, {"cpu": 2, "memory": "8Gi"}, "docker", {})
    monkeypatch.setattr(runner, "_run_ephemeral", lambda *a, **kw: eph_calls.append(a) or 0)

    # Oversized RO directory fails closed BEFORE _encode_mounts or _run_ephemeral
    with pytest.raises(ScorerInfraError, match="exceeds warm_http transfer limit"):
        runner.run(
            "any-verifier:v1",
            [(big_dir, "/arbitrary/ro_dir", True)],
            ["python3", "/opt/bench/score.py"],
            30,
            {},
        )
    assert encode_calls == []
    assert eph_calls == []

    # Oversized single RO file skips _encode_mounts and falls back to ephemeral
    rc = runner.run(
        "any-verifier:v1",
        [(big_file, "/input/single.bin", True)],
        ["python3", "/opt/bench/score.py", "/input/single.bin"],
        30,
        {},
    )
    assert rc == 0
    assert encode_calls == []
    assert len(eph_calls) == 1


def test_cli_propagates_resident_scorer_pool_close_error(monkeypatch, tmp_path):
    class FailingPool:
        def close(self):
            raise ScorerInfraError("container stuck", ambiguous=True)

    fake_ctx = SimpleNamespace(
        data_root=tmp_path,
        storage=SimpleNamespace(),
        index=SimpleNamespace(query=lambda table: []),
        providers={},
        deploy={},
        warm_scorer_pool=None,
        standby_pool=None,
        resident_scorer_pool=FailingPool(),
    )
    monkeypatch.setattr(runtime_mod, "open_deployment", lambda path: (fake_ctx, None))
    with pytest.raises(ScorerInfraError, match="container stuck"):
        cli_mod.main(["index", "export", "--deploy", str(tmp_path / "d.yaml"), "--table", "snapshots"])


def test_resolve_case_config_path_ldm_cases_dirs(monkeypatch, tmp_path):
    root1 = tmp_path / "ext1"
    root2 = tmp_path / "ext2"
    (root1 / "ALPHA").mkdir(parents=True)
    (root1 / "ALPHA" / "case.yaml").write_text("case_id: alpha\n", encoding="utf-8")
    (root2 / "beta").mkdir(parents=True)
    (root2 / "beta" / "case.yaml").write_text("case_id: beta\n", encoding="utf-8")
    monkeypatch.setenv("LDM_CASES_DIRS", os.pathsep.join([str(root1), "", str(root2)]))
    assert resolve_case_config_path("alpha") == root1 / "ALPHA" / "case.yaml"
    assert resolve_case_config_path("BETA") == root2 / "beta" / "case.yaml"


def test_db_evaluate_generic_failure_reason_passthrough(tmp_path):
    case = _make_minimal_case(tmp_path, failure_reasons=["invalid_candidate", "custom_bad", "custom_status", "scorer_failed"])

    class StubScorer:
        name = "stub"
        supports_resources = False

        def __init__(self, doc: dict[str, Any]):
            self.doc = doc

        def descriptor(self, image: str):
            return {"runner": "stub", "image": image}

        def run(self, image, mounts, command, seconds, env):
            out_dir = mounts[1][0]
            (out_dir / "report.json").write_text(json.dumps(self.doc), encoding="utf-8")
            return 0

    pub1, _ = db_evaluate(case, StubScorer({"status": "invalid", "reason": "custom_bad"}), {"x": 1})
    assert pub1["reason"] == "custom_bad"

    pub2, _ = db_evaluate(case, StubScorer({"status": "invalid", "reason": "undeclared_reason"}), {"x": 1})
    assert pub2["reason"] == "invalid_candidate"

    pub3, _ = db_evaluate(case, StubScorer({"status": "custom_status"}), {"x": 1})
    assert pub3["reason"] == "custom_status"

    with pytest.raises(ScorerInfraError, match="invalid scorer report status 'mystery'"):
        db_evaluate(case, StubScorer({"status": "mystery"}), {"x": 1})


def test_standby_rem_after_groups_by_mapped_agent_image(tmp_path):
    def _write_case(name: str, agent_image: str) -> Path:
        cdir = tmp_path / name
        cdir.mkdir()
        (cdir / "public").mkdir()
        cfg = {
            "case_id": name,
            "version": "1",
            "metric": "objective",
            "direction": "maximize",
            "backend": "discovery_bench",
            "candidate": {"type": "json", "max_bytes": 1024, "submit_max": 1},
            "images": {"agent": agent_image, "scorer": "ver:v1"},
            "scorer": {"argv": ["true"], "timeout_sec": 10},
            "bo": {"selector": {"pool_size": 2}},
            "reward": {},
            "public": {},
            "campaign": {"leaves": 1},
        }
        yp = cdir / "case.yaml"
        yp.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        return yp

    p1 = _write_case("t1", "img-a:v1")
    p2 = _write_case("t2", "img-a:v1")
    p3 = _write_case("t3", "img-b:v1")
    deploy = {"sandbox": {"images": {"cloud": {"img-a:v1": "cloud/shared-a:v1", "img-b:v1": "cloud/b:v1"}}}}

    rows = [
        {"task_id": "episode:r1/t1/g0/p0-a0", "payload": {"case": str(p1)}},
        {"task_id": "episode:r1/t2/g0/p0-a0", "payload": {"case": str(p2)}},
        {"task_id": "episode:r1/t3/g0/p0-a0", "payload": {"case": str(p3)}},
    ]
    assert (
        _count_matching_pending_episodes(
            rows,
            run_id="r1",
            mapped_img="cloud/shared-a:v1",
            cur_case_id="t1",
            cur_backend="discovery_bench",
            prov_name="cloud",
            deploy=deploy,
        )
        == 2
    )
    # Without payload.case falls back to legacy DB36 heuristic
    legacy_rows = [
        {"task_id": "episode:r1/d101/g0/p0-a0"},
        {"task_id": "episode:r1/d202/g0/p0-a0"},
        {"task_id": "episode:r1/dev_d085/g0/p0-a0"},
    ]
    assert (
        _count_matching_pending_episodes(
            legacy_rows,
            run_id="r1",
            mapped_img="unused",
            cur_case_id="d101",
            cur_backend="discovery_bench",
            prov_name="cloud",
            deploy={},
        )
        == 2
    )


def test_resident_scorer_hardening_regressions(monkeypatch, tmp_path):
    from ldm_rl.scheduler.paths import plan_path
    from ldm_rl.testing.fake_campaign import synthetic_db_candidate

    # H6: unrelated parent basename still rejected against configured static_mounts
    assets_root = tmp_path / "assets" / "struct"
    other_root = tmp_path / "other" / "t2"
    assets_root.mkdir(parents=True)
    other_root.mkdir(parents=True)
    cand = tmp_path / "cand.json"
    cand.write_text(json.dumps({"sequence": "A" * 50}), encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    s_mount = ResidentJsonlDockerScorer(
        image="ver:v1",
        entrypoint=["python3", "/w.py"],
        static_mounts={"/assets/struct": assets_root},
        command_override=[sys.executable, "-c", "pass"],
    )
    with pytest.raises(ScorerInfraError, match="not backed by a compatible configured static mount"):
        s_mount._resolve_static_mounts([(other_root, "/assets/current", True)])

    # H6: /assets/current backed by /models/esmfold2 namespace rejected; empty reuse rejects new mount
    models_root = tmp_path / "models" / "esmfold2"
    models_sub = models_root / "sub"
    models_sub.mkdir(parents=True)
    s_ns = ResidentJsonlDockerScorer(
        image="ver:v1",
        entrypoint=["python3", "/w.py"],
        static_mounts={"/models/esmfold2": models_root, "/assets/struct": assets_root},
        command_override=[sys.executable, "-c", "pass"],
    )
    with pytest.raises(ScorerInfraError, match="not backed by a compatible configured static mount"):
        s_ns._resolve_static_mounts([(models_sub, "/assets/current", True)])
    with pytest.raises(ScorerInfraError, match="no active static mount"):
        s_ns._validate_job_mounts([(assets_root, "/assets/struct", True)], {}, strict_empty=True)

    # M2: direct host path containing intermediate symlink inside job_out_dir rejected
    job_out = tmp_path / "job_out"
    real_sub = job_out / "real_sub"
    real_sub.mkdir(parents=True)
    real_rep = real_sub / "report.json"
    real_rep.write_text("{}", encoding="utf-8")
    (job_out / "sym_sub").symlink_to(real_sub)
    assert s_ns._resolve_job_out_file(
        str(job_out / "sym_sub" / "report.json"),
        container_out_dir="/work/j1/out",
        host_job_out_dir=job_out,
    ) is None

    # H8: OSError or ValueError (NUL / unpaired surrogate) during _resolve_job_out_file -> ambiguous ScorerInfraError
    for bad_exc in (OSError("ENAMETOOLONG"), ValueError("embedded null byte")):
        with ResidentJsonlDockerScorer(
            image="ver:v1",
            command_override=[sys.executable, "-u", "-c", (
                "import json, sys\n"
                "print(json.dumps({'type':'ready','model_revision':'r1'}), flush=True)\n"
                "req=json.loads(sys.stdin.readline())\n"
                "print(json.dumps({'type':'result','id':req['id'],'status':'succeeded','exit_code':0,'report_path':req['out_dir']+'/report.json','reward_path':None}), flush=True)\n"
            )],
            init_timeout_sec=10,
        ) as sc_err:
            monkeypatch.setattr(sc_err, "_resolve_job_out_file", lambda *a, _e=bad_exc, **kw: (_ for _ in ()).throw(_e))
            with pytest.raises(ScorerInfraError, match="failed to resolve resident worker report_path") as ei_err:
                sc_err.run("ver:v1", [(cand, "/input/candidate.json", True), (out_dir, "/output", False)], [], 5, {})
            assert ei_err.value.ambiguous is True

    # H6: exact subpath mapping required for nested targets and '..' rejected in POSIX target
    nested_root = tmp_path / "mnt_assets"
    nested_b = nested_root / "b"
    nested_b.mkdir(parents=True)
    s_nested = ResidentJsonlDockerScorer(
        image="ver:v1",
        entrypoint=["python3", "/w.py"],
        static_mounts={"/assets": nested_root},
        command_override=[sys.executable, "-c", "pass"],
    )
    with pytest.raises(ScorerInfraError, match="not backed by a compatible configured static mount"):
        s_nested._resolve_static_mounts([(nested_b, "/assets/a", True)])
    with pytest.raises(ValueError, match="parent traversal"):
        s_nested._resolve_static_mounts([(nested_b, "/assets/../etc", True)])

    # Overlapping mount mappings use longest matching prefix (reject broader mount fallback)
    ov_base = tmp_path / "mnt_base"
    ov_override = tmp_path / "mnt_override"
    (ov_base / "a" / "x").mkdir(parents=True)
    (ov_override / "x").mkdir(parents=True)
    s_ov = ResidentJsonlDockerScorer(
        image="ver:v1",
        entrypoint=["python3", "/w.py"],
        static_mounts={"/assets": ov_base, "/assets/a": ov_override},
        command_override=[sys.executable, "-c", "pass"],
    )
    with pytest.raises(ScorerInfraError, match="not backed by a compatible configured static mount"):
        s_ov._resolve_static_mounts([(ov_base / "a" / "x", "/assets/a/x", True)])
    assert s_ov._resolve_static_mounts([(ov_override / "x", "/assets/a/x", True)]) == {
        "/assets": ov_base.resolve(),
        "/assets/a": ov_override.resolve(),
    }
    # Reserved basename under nested static mount target must NOT bypass validation
    (ov_base / "a" / "candidate.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ScorerInfraError, match="not backed by a compatible configured static mount"):
        s_ov._resolve_static_mounts([(ov_base / "a" / "candidate.json", "/assets/a/candidate.json", True)])

    # H7: oversized regular file followed by oversized directory still raises ScorerInfraError
    big_file = tmp_path / "big.bin"
    big_file.write_bytes(b"a" * 2048)
    big_dir = tmp_path / "big_dir"
    big_dir.mkdir()
    (big_dir / "w.bin").write_bytes(b"b" * 2048)
    eph_calls = []
    enc_calls = []
    monkeypatch.setattr(warm_mod, "_encode_mounts", lambda m: enc_calls.append(m) or [])
    dummy_pool = SimpleNamespace(max_body_bytes=1024, ephemeral_memory_threshold_gb=20.0)
    warm_runner = warm_mod.WarmServiceScorerRunner(dummy_pool, {"cpu": 2, "memory": "8Gi"}, "docker", {})
    monkeypatch.setattr(warm_runner, "_run_ephemeral", lambda *a, **kw: eph_calls.append(a) or 0)
    with pytest.raises(ScorerInfraError, match="exceeds warm_http transfer limit"):
        warm_runner.run(
            "ver:v1",
            [(big_file, "/input/big.bin", True), (big_dir, "/arbitrary/dir", True)],
            ["python3", "/w.py"],
            30,
            {},
        )
    assert enc_calls == [] and eph_calls == []

    # H8 + M2: mismatched infra/succeeded report, missing report status, escaped report_path, and OSError
    bad_worker = tmp_path / "bad_report_worker.py"
    bad_worker.write_text(
        """\
import json, sys
from pathlib import Path
sys.stdout.write(json.dumps({"type": "ready", "model_revision": "r1"}) + "\\n")
sys.stdout.flush()
for line in sys.stdin:
    req = json.loads(line)
    out = Path(req["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    seq = json.loads(Path(req["candidate_path"]).read_text())["sequence"]
    if seq == "INFRA_OK_REPORT":
        rp = out / "report.json"
        rp.write_text(json.dumps({"status": "succeeded", "metrics": {"objective": 1.0}}))
        sys.stdout.write(json.dumps({"type": "result", "id": req["id"], "status": "infra_error", "exit_code": 2, "report_path": str(rp), "reward_path": None}) + "\\n")
    elif seq == "EMPTY_REPORT":
        rp = out / "report.json"
        rp.write_text(json.dumps({}))
        (out / "reward.json").write_text(json.dumps({"reward": 1.0}))
        sys.stdout.write(json.dumps({"type": "result", "id": req["id"], "status": "succeeded", "exit_code": 0, "report_path": str(rp), "reward_path": str(out / "reward.json")}) + "\\n")
    elif seq == "ESCAPE_REPORT":
        rp = out.parent / "candidate.json"
        sys.stdout.write(json.dumps({"type": "result", "id": req["id"], "status": "succeeded", "exit_code": 0, "report_path": str(rp), "reward_path": None}) + "\\n")
    elif seq == "OSERR_REPORT":
        rp = out / "report.json"
        rp.write_text(json.dumps({"status": "succeeded", "metrics": {"objective": 1.0}}))
        sys.stdout.write(json.dumps({"type": "result", "id": req["id"], "status": "succeeded", "exit_code": 0, "report_path": str(rp), "reward_path": None}) + "\\n")
    elif seq == "INVALID_REASON_ENVELOPE":
        rp = out / "report.json"
        rp.write_text(json.dumps({"status": "invalid", "reason": "domain_reject", "metrics": {}}))
        sys.stdout.write(json.dumps({"type": "result", "id": req["id"], "status": "domain_reject", "exit_code": 0, "report_path": str(rp), "reward_path": None}) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )
    for seq_key, err_match in (
        ("INFRA_OK_REPORT", "protocol mismatch"),
        ("EMPTY_REPORT", "missing non-empty status"),
        ("ESCAPE_REPORT", "missing or invalid report_path"),
    ):
        cand.write_text(json.dumps({"sequence": seq_key}), encoding="utf-8")
        out_i = tmp_path / f"out_{seq_key}"
        out_i.mkdir()
        with ResidentJsonlDockerScorer(
            image="ver:v1",
            command_override=[sys.executable, str(bad_worker)],
            init_timeout_sec=10,
        ) as sc:
            with pytest.raises(ScorerInfraError, match=err_match) as ei:
                sc.run("ver:v1", [(cand, "/input/candidate.json", True), (out_i, "/output", False)], [], 5, {})
            assert ei.value.ambiguous is True
            assert not (out_i / "reward.json").exists()

    # Envelope status matching report.json invalid reason is accepted without hardcoding domain names
    cand.write_text(json.dumps({"sequence": "INVALID_REASON_ENVELOPE"}), encoding="utf-8")
    out_reason = tmp_path / "out_reason"
    out_reason.mkdir()
    with ResidentJsonlDockerScorer(
        image="ver:v1",
        command_override=[sys.executable, str(bad_worker)],
        init_timeout_sec=10,
    ) as sc:
        assert sc.run("ver:v1", [(cand, "/input/candidate.json", True), (out_reason, "/output", False)], [], 5, {}) == 0
        assert json.loads((out_reason / "report.json").read_text(encoding="utf-8")) == {
            "status": "invalid",
            "reason": "domain_reject",
            "metrics": {},
        }

    # OSError during output write becomes ambiguous ScorerInfraError
    cand.write_text(json.dumps({"sequence": "OSERR_REPORT"}), encoding="utf-8")
    orig_write_bytes = Path.write_bytes

    def fail_report_write(self, data):
        if self.name == "report.json":
            raise OSError("disk full")
        return orig_write_bytes(self, data)

    with ResidentJsonlDockerScorer(
        image="ver:v1",
        command_override=[sys.executable, str(bad_worker)],
        init_timeout_sec=10,
    ) as sc:
        monkeypatch.setattr(Path, "write_bytes", fail_report_write)
        with pytest.raises(ScorerInfraError, match="failed to collect") as ei:
            sc.run("ver:v1", [(cand, "/input/candidate.json", True), (out_dir, "/output", False)], [], 5, {})
        assert ei.value.ambiguous is True
    monkeypatch.setattr(Path, "write_bytes", orig_write_bytes)

    # M1: expected_image_id launches pinned immutable sha256 ID (not mutable tag)
    pinned_id = "sha256:" + "d" * 64
    launched_cmds = []

    class DummyPopen:
        def __init__(self):
            self._ready_sent = False
            self.stdin = SimpleNamespace(write=lambda b: None, flush=lambda: None, close=lambda: None)
            self.stdout = SimpleNamespace(readline=self._readline, close=lambda: None)
            self.stderr = SimpleNamespace(readline=lambda: b"", close=lambda: None)

        def _readline(self):
            if not self._ready_sent:
                self._ready_sent = True
                return json.dumps({"type": "ready", "model_revision": "r1"}).encode() + b"\n"
            return b""

        def poll(self):
            return 0

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    def fake_sub_run(cmd, **kw):
        if cmd[:3] == ["docker", "image", "inspect"]:
            return SimpleNamespace(returncode=0, stdout=pinned_id + "\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_sub_run)
    monkeypatch.setattr(subprocess, "Popen", lambda argv, **kw: launched_cmds.append(argv) or DummyPopen())
    s_pin = ResidentJsonlDockerScorer(
        image="mutable:v1",
        entrypoint=["python3", "/w.py"],
        expected_image_id=pinned_id,
        cpus=4,
        memory_gb=4,
        pids_limit=128,
        gpu="0",
    )
    assert s_pin.start()["type"] == "ready"
    assert pinned_id in launched_cmds[0] and "mutable:v1" not in launched_cmds[0]
    s_pin.close()

    # M3: per-job resources cannot raise configured worker cpus/memory/pids
    cmd_clamped = s_pin._build_docker_command(
        image=pinned_id,
        container_name="ldm-test",
        work_dir=tmp_path,
        static_mounts={},
        gpu_arg="device=0",
        resources={"threads": 64, "memory_gb": 512, "pids_limit": 9999},
    )
    assert "--cpus=4" in cmd_clamped
    assert "--memory=4g" in cmd_clamped
    assert "--pids-limit=128" in cmd_clamped

    # M3: second pool.close() retries failed worker
    attempts = {"n": 0}

    class FlakyCloseWorker:
        def run(self, *a, **kw):
            return 0

        def close(self):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("transient rm error")

    flaky_pool = ResidentScorerPool(image="ver:v1", workers=[FlakyCloseWorker()])
    with pytest.raises(ScorerInfraError, match="transient rm error"):
        flaky_pool.close()
    flaky_pool.close()
    assert attempts["n"] == 2

    # M4: RoutingScorerRunner acquires _slot_semaphore for resident pool calls
    sem_events = []

    class TrackingSem:
        def __enter__(self):
            sem_events.append("enter")

        def __exit__(self, *a):
            sem_events.append("exit")

    class StubPool:
        def handles(self, image, command):
            return image == "res:v1"

        def run(self, *a, **kw):
            assert sem_events == ["enter"]
            return 0

    class StubFallback:
        name = "local_docker"
        supports_resources = True
        _slot_semaphore = None

        def descriptor(self, image):
            return {"runner": "local_docker", "image": image}

        def run(self, *a, **kw):
            return 0

    routed = RoutingScorerRunner(StubFallback(), StubPool())
    routed._slot_semaphore = TrackingSem()
    assert routed.run("res:v1", [], [], 5, {}) == 0
    assert sem_events == ["enter", "exit"]

    # M4: RoutingScorerRunner wrapping warm_http keeps its own semaphore without polluting warm_http
    warm_stub = SimpleNamespace(name="warm_http", supports_resources=True, _slot_semaphore=None)
    routed_warm = RoutingScorerRunner(warm_stub, StubPool())
    routed_warm._slot_semaphore = TrackingSem()
    assert routed_warm._slot_semaphore is not None
    assert warm_stub._slot_semaphore is None

    # M7: task_family='V' without scaffold='vhh' does NOT trigger hardcoded VHH framework
    non_vhh_case = SimpleNamespace(
        root=tmp_path,
        metadata={"task_family": "V"},
        bo={"encoder": {"name": "ProteinSequenceEncoder", "params": {"mode": "variable_length", "seq_key": "sequence", "min_length": 40, "max_length": 150}}},
        public={},
        campaign={},
    )
    cand_non_vhh = synthetic_db_candidate(non_vhh_case, 0)
    assert not cand_non_vhh["sequence"].startswith("QVQLVESGGGLVQAGGSLRLSCAAS")

    # L1: @rl/... persisted bundled case path is resolved before CaseConfig.load()
    bundled = Path(__file__).resolve().parents[1] / "src/ldm_rl/cases/db36/D689/case.yaml"
    if bundled.is_file():
        bundled_case = CaseConfig.load(bundled, m=1)
        rel_plan = plan_path(bundled)
        assert rel_plan.startswith("@rl/")
        rows_bundled = [{"task_id": "episode:r1/d689/g0/p0-a0", "payload": {"case": rel_plan}}]
        assert (
            _count_matching_pending_episodes(
                rows_bundled,
                run_id="r1",
                mapped_img=bundled_case.images["agent"],
                cur_case_id="d689",
                cur_backend="discovery_bench",
                prov_name="docker",
                deploy={},
            )
            == 1
        )
