import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import ldm_rl.cases.adapter as adapter_module
import ldm_rl.cases.scorer as scorer_module
from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import load_case
from ldm_rl.cases.scorer import (
    LocalDockerScorer,
    SandboxScorerRunner,
    ScorerInfraError,
    build_scorer_runner,
)
from ldm_rl.sandbox.base import (
    ExecResult,
    SandboxCreateError,
    SandboxGone,
    SandboxTransferError,
    SandboxUnknownState,
)
from ldm_rl.sandbox.config import Execution


def test_local_docker_arguments_and_timeout(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(scorer_module.uuid, "uuid4", lambda: SimpleNamespace(hex="abc"))
    monkeypatch.setattr(scorer_module.os, "getuid", lambda: 123)
    monkeypatch.setattr(scorer_module.os, "getgid", lambda: 456)

    class Process:
        def wait(self, timeout=None):
            calls.append(("wait", timeout))
            if timeout is not None:
                raise subprocess.TimeoutExpired("docker", timeout)
            return 137

    def popen(args, **kwargs):
        calls.append((args, kwargs))
        return Process()

    monkeypatch.setattr(scorer_module.subprocess, "Popen", popen)
    monkeypatch.setattr(scorer_module.subprocess, "run", lambda *a, **kw: calls.append((a, kw)))
    runner = LocalDockerScorer()
    with pytest.raises(TimeoutError, match="scorer timed out"):
        runner.run("image", [(tmp_path, "/in", True), (tmp_path, "/out", False)],
                   ["cmd", "arg"], 7, {"VAR": "a b"})
    assert calls[0] == ([
        "docker", "run", "--rm", "--pull=never", "--name", "ldm-case-abc",
        "--network=none", "--cpus=4", "--memory=8g", "--pids-limit=128",
        "--cap-drop=ALL", "--security-opt=no-new-privileges", "--read-only",
        "--tmpfs", "/tmp:rw,size=512m,mode=1777", "--tmpfs", "/workspace:rw,size=128m,mode=1777",
        "--user", "123:456", "--env", "VAR=a b", "-v", f"{tmp_path}:/in:ro",
        "-v", f"{tmp_path}:/out:rw", "image", "cmd", "arg",
    ], {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL})
    assert calls[1:] == [("wait", 7), ((["docker", "rm", "-f", "ldm-case-abc"],),
                                         {"capture_output": True, "check": False}), ("wait", None)]
    assert runner.descriptor("image") == {"runner": "local_docker", "image": "image"}


class FakeSandboxProvider:
    def __init__(self, *, create_error=None, exec_error=None, result=None):
        self.create_error = create_error
        self.exec_error = exec_error
        self.result = result or ExecResult(0, b"", b"", False, 0)
        self.specs = []
        self.killed = []
        self.commands = []
        self.writes = []

    def create(self, spec):
        self.specs.append(spec)
        if self.create_error:
            raise self.create_error
        return str(len(self.specs))

    def exec(self, sid, command, *, timeout_sec):
        self.commands.append((sid, command, timeout_sec))
        if command.startswith("env "):
            if self.exec_error:
                raise self.exec_error
            return self.result
        return ExecResult(0, b"", b"", False, 0)

    def write(self, sid, remote, local):
        self.writes.append((sid, remote, Path(local)))

    def kill(self, sid):
        self.killed.append(sid)


def runner(provider, **kwargs):
    return SandboxScorerRunner(provider, {"cpu": 2, "memory": "4Gi", "max_life_min": 1}, "p",
                               {"sandbox": {"images": {"p": {"logical": "mapped"}}}}, **kwargs)


def test_sandbox_mounts_environment_and_nonzero(monkeypatch, tmp_path):
    provider = FakeSandboxProvider(result=ExecResult(7, b"", b"", False, 0))
    uploads, downloads = [], []
    monkeypatch.setattr(scorer_module, "put_tree", lambda *args: uploads.append(args))
    monkeypatch.setattr(scorer_module, "get_tree", lambda *args: downloads.append(args))
    file = tmp_path / "candidate"
    file.write_text("input")
    directory = tmp_path / "dir"
    directory.mkdir()
    (directory / "data").write_text("initial")
    output = tmp_path / "out"
    output.mkdir()
    r = runner(provider)
    assert r.run("logical", [(file, "/in/candidate", True), (directory, "/input", True),
                              (directory, "/initial", False), (output, "/results", False)],
                 ["python", "a b"], 100, {"X": "a b"}) == 7
    assert r.descriptor("logical") == {"runner": "sandbox", "image": "mapped"}
    assert provider.specs[0].image == "mapped" and provider.specs[0].max_life_min == 7
    assert not provider.specs[0].shared_workspace
    assert provider.writes == [("1", "/in/candidate", file)]
    assert [x[3] for x in uploads] == ["/input", "/initial"]
    assert [x[2:] for x in downloads] == [("/initial", directory), ("/results", output)]
    assert provider.commands[-1][1:] == ("env 'X=a b' python 'a b'", 100)
    assert provider.killed == ["1"]


@pytest.mark.parametrize("error", [SandboxCreateError("retry", retryable=True),
                                   SandboxTransferError("transfer"), SandboxUnknownState("unknown"),
                                   SandboxGone("gone")])
def test_sandbox_retries_and_cleanup(error):
    provider = FakeSandboxProvider(create_error=error) if isinstance(error, SandboxCreateError) else FakeSandboxProvider(exec_error=error)
    with pytest.raises(ScorerInfraError) as raised:
        runner(provider).run("logical", [], ["cmd"], 1, {})
    assert raised.value.__cause__ is error
    assert len(provider.specs) == 3 and len({s.key for s in provider.specs}) == 1
    assert provider.killed == ([] if provider.create_error else ["1", "2", "3"])


def test_sandbox_nonretryable_and_execution_states():
    provider = FakeSandboxProvider(create_error=SandboxCreateError("quota"))
    with pytest.raises(ScorerInfraError):
        runner(provider).run("logical", [], ["cmd"], 1, {})
    assert len(provider.specs) == 1
    provider = FakeSandboxProvider(result=ExecResult(None, b"", b"", True, 1))
    with pytest.raises(TimeoutError):
        runner(provider).run("logical", [], ["cmd"], 1, {})
    assert provider.killed == ["1"]
    provider = FakeSandboxProvider(result=ExecResult(None, b"", b"", False, 1))
    with pytest.raises(ScorerInfraError):
        runner(provider).run("logical", [], ["cmd"], 1, {})
    assert provider.killed == ["1", "2", "3"]


def test_factory_and_adapter_infra(monkeypatch):
    assert isinstance(build_scorer_runner(None, {}), LocalDockerScorer)
    with pytest.raises(ValueError):
        build_scorer_runner(Execution(scorer="sandbox"), {})
    with pytest.raises(ValueError):
        build_scorer_runner(Execution(scorer="other"), {})
    provider = FakeSandboxProvider()
    monkeypatch.setattr(scorer_module, "build_provider", lambda name, deploy: provider)
    deploy = {"sandbox": {"scorer_profile": "scorer", "profiles": {"scorer": {"provider": "p", "cpu": 2, "memory": "4Gi"}}}}
    assert build_scorer_runner(Execution(scorer="sandbox", profile="ignored"), deploy).provider is provider
    case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
    adapter = CaseAdapter(case)
    failure = ScorerInfraError("offline")
    monkeypatch.setattr(adapter_module, "score", lambda *args: (_ for _ in ()).throw(failure))
    with pytest.raises(ScorerInfraError) as raised:
        adapter.evaluate({"model_weights": [1, 1, 1], "model_share": 1, "memory": 1,
                          "penetration": 1, "surface_share": 0, "mix": 1, "wind_power": 1,
                          "strat": 1, "mix_depth": 1, "weather": 0})
    assert raised.value is failure


def test_upload_failure_retries_and_cleans_up(monkeypatch, tmp_path):
    provider = FakeSandboxProvider()
    source = tmp_path / "input"
    source.mkdir()
    failure = SandboxTransferError("upload failed")

    def fail(*args):
        raise failure

    monkeypatch.setattr(scorer_module, "put_tree", fail)
    with pytest.raises(ScorerInfraError) as raised:
        runner(provider).run("logical", [(source, "/in", True)], ["cmd"], 1, {})
    assert raised.value.__cause__ is failure
    assert provider.killed == ["1", "2", "3"]


def test_adapter_passes_environment_and_records_descriptor(monkeypatch):
    from ldm_tts.contracts import EvaluationResult

    case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
    calls = []

    class Runner:
        def run(self, *args):
            calls.append(args)
            return 0

        def descriptor(self, image):
            return {"runner": "custom", "image": image}

    adapter = CaseAdapter(case, Runner())
    assert adapter._docker([], ["command"], case.scorer["timeout_sec"] + 10) == 0
    image, mounts, command, seconds, env = calls[0]
    assert image == case.images["scorer"] and mounts == [] and command == ["command"]
    assert seconds == case.scorer["timeout_sec"]
    assert all(env[name] == "4" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                               "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                                               "TORCH_NUM_THREADS"))
    monkeypatch.setattr(adapter_module, "score", lambda sandbox, candidate:
                        EvaluationResult(candidate.candidate_id, "succeeded", metrics={"objective": 1.0}))
    public, private = adapter.evaluate({"model_weights": [1, 1, 1], "model_share": 1, "memory": 1,
                                        "penetration": 1, "surface_share": 0, "mix": 1,
                                        "wind_power": 1, "strat": 1, "mix_depth": 1, "weather": 0})
    assert public == {"status": "succeeded", "reason": None, "metrics": {"objective": 1.0}}
    assert private["scorer"] == {"runner": "custom", "image": case.images["scorer"]}
