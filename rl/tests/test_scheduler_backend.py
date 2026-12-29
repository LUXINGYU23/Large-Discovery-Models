import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ldm_rl.index import SqliteQueue, Task
from ldm_rl.providers import load_deploy
from ldm_rl.scheduler import (
    CompositeBackend,
    LocalDockerBackend,
    TaskResult,
    build_backend,
    register_backend,
    runtime,
)
from ldm_rl.scheduler import backend as backend_mod

ROOT = Path(__file__).resolve().parents[1]


class FakeBackend:
    def __init__(self, name: str, limits: dict[str, int]):
        self.name = name
        self.limits = {
            "episode": limits.get("episode", 0),
            "campaign": limits.get("campaign", 0),
            "close": limits.get("close", limits.get("scorer", 0)),
        }
        self.seen: list[str] = []

    def slots(self) -> dict[str, int]:
        return dict(self.limits)

    def run(self, task: Task, ctx) -> TaskResult:
        self.seen.append(task.task_id)
        return TaskResult(task.task_id, "done", {"backend": self.name, "status": "ok", "failure": None})


def _make_fake_factory(name: str):
    def factory(cfg: dict, deploy: dict) -> FakeBackend:
        return FakeBackend(cfg.get("label", name), cfg["slots"])

    return factory


def test_default_backend_is_local_docker_matching_scheduler_slots():
    deploy = {"scheduler": {"slots": {"episode": 6, "campaign": 2, "scorer": 3}}}
    backend = build_backend(deploy)
    assert isinstance(backend, LocalDockerBackend)
    assert backend.slots() == {"episode": 6, "campaign": 2, "close": 3, "advance": 2}

    example_deploy = load_deploy(ROOT / "config/deploy.example.yaml")
    example_backend = build_backend(example_deploy)
    assert isinstance(example_backend, LocalDockerBackend)
    assert example_backend.slots() == {"episode": 16, "campaign": 2, "close": 4, "advance": 2}


def test_explicit_local_docker_inherits_and_overrides_slots():
    base = {"scheduler": {"slots": {"episode": 8, "campaign": 2, "scorer": 4},
                          "backend": {"type": "local_docker"}}}
    inherited = build_backend(base)
    assert isinstance(inherited, LocalDockerBackend)
    assert inherited.slots() == {"episode": 8, "campaign": 2, "close": 4, "advance": 2}

    custom = {"scheduler": {"slots": {"episode": 8, "campaign": 2, "scorer": 4},
                            "backend": {"type": "local_docker",
                                        "slots": {"episode": 3, "campaign": 1, "scorer": 2}}}}
    overridden = build_backend(custom)
    assert isinstance(overridden, LocalDockerBackend)
    assert overridden.slots() == {"episode": 3, "campaign": 1, "close": 2, "advance": 2}

    close_key = {"scheduler": {"backend": {"type": "local_docker", "slots": {"episode": 2, "close": 5}}}}
    assert build_backend(close_key).slots() == {"episode": 2, "campaign": 0, "close": 5, "advance": 2}


def test_register_backend_and_custom_registry(monkeypatch):
    seen_args = []

    def custom_factory(cfg: dict, deploy: dict) -> FakeBackend:
        seen_args.append((cfg, deploy))
        return FakeBackend(cfg["endpoint"], cfg["slots"])

    deploy = {
        "scheduler": {
            "slots": {"episode": 5, "campaign": 1, "scorer": 2},
            "backend": {"type": "remote_test", "endpoint": "cluster-a"},
        }
    }
    via_registry = build_backend(deploy, registry={"remote_test": custom_factory})
    assert isinstance(via_registry, FakeBackend)
    assert via_registry.name == "cluster-a"
    assert via_registry.slots() == {"episode": 5, "campaign": 1, "close": 2}
    assert "remote_test" not in backend_mod._BACKENDS
    assert seen_args[0][0]["slots"] == {"episode": 5, "campaign": 1, "scorer": 2}
    assert seen_args[0][1] is deploy

    monkeypatch.setattr(backend_mod, "_BACKENDS", dict(backend_mod._BACKENDS))
    register_backend("remote_test", custom_factory)
    via_global = build_backend(deploy)
    assert isinstance(via_global, FakeBackend)
    assert via_global.name == "cluster-a"
    assert via_global.slots() == {"episode": 5, "campaign": 1, "close": 2}


def test_composite_routes_by_kind_and_aggregates_slots():
    deploy = {
        "scheduler": {
            "slots": {"episode": 10, "campaign": 2, "scorer": 4},
            "backend": {
                "type": "composite",
                "backends": {
                    "local": {"type": "fake_a", "label": "local-a"},
                    "remote": {
                        "type": "fake_b",
                        "label": "remote-b",
                        "slots": {"episode": 7, "campaign": 9, "close": 3},
                    },
                },
                "by_kind": {"campaign": "local", "episode": "remote", "close": "remote"},
            },
        }
    }
    registry = {"fake_a": _make_fake_factory("a"), "fake_b": _make_fake_factory("b")}
    backend = build_backend(deploy, registry=registry)
    assert isinstance(backend, CompositeBackend)
    # campaign inherits scheduler.slots (2); episode (7) and close (3) come from remote.
    assert backend.slots() == {"episode": 7, "campaign": 2, "close": 3, "advance": 0}
    # Shared target name instantiates one sub-backend instance.
    assert backend.by_kind["episode"] is backend.by_kind["close"]

    ctx = SimpleNamespace()
    ep_res = backend.run(Task("ep-1", "episode", "run", "p", {}), ctx)
    camp_res = backend.run(Task("camp-1", "campaign", "run", "p", {}), ctx)
    close_res = backend.run(Task("close-1", "close", "run", None, {}), ctx)
    assert ep_res.result["backend"] == "remote-b"
    assert camp_res.result["backend"] == "local-a"
    assert close_res.result["backend"] == "remote-b"
    assert backend.by_kind["campaign"].seen == ["camp-1"]
    assert backend.by_kind["episode"].seen == ["ep-1", "close-1"]


def test_composite_scorer_alias_and_partial_coverage():
    deploy = {
        "scheduler": {
            "slots": {"episode": 4, "campaign": 2, "scorer": 3},
            "backend": {
                "type": "composite",
                "backends": {
                    "ep": {"type": "fake", "label": "ep-runner", "slots": {"episode": 5}},
                    "sc": {"type": "fake", "label": "scorer-runner", "slots": {"scorer": 2}},
                },
                "by_kind": {"episode": "ep", "scorer": "sc"},
            },
        }
    }
    backend = build_backend(deploy, registry={"fake": _make_fake_factory("fake")})
    assert isinstance(backend, CompositeBackend)
    assert backend.slots() == {"episode": 5, "campaign": 0, "close": 2, "advance": 0}
    res = backend.run(Task("close-1", "close", "run", None, {}), SimpleNamespace())
    assert res.result["backend"] == "scorer-runner"
    with pytest.raises(ValueError, match="no execution backend configured"):
        backend.run(Task("camp-1", "campaign", "run", "p", {}), SimpleNamespace())

    # Identical close and scorer targets do not conflict.
    deploy["scheduler"]["backend"]["by_kind"]["close"] = "sc"
    same_target = build_backend(deploy, registry={"fake": _make_fake_factory("fake")})
    assert same_target.slots() == {"episode": 5, "campaign": 0, "close": 2, "advance": 0}


@pytest.mark.parametrize(
    "backend_cfg,match",
    [
        ({"type": "missing_backend"}, "unknown execution backend: missing_backend"),
        ("local_docker", "must be a mapping"),
        (
            {
                "type": "composite",
                "backends": {"a": {"type": "local_docker"}},
                "by_kind": {"episode": "nonexistent"},
            },
            "unknown backend 'nonexistent'",
        ),
        (
            {
                "type": "composite",
                "backends": {"a": {"type": "local_docker"}},
                "by_kind": {"invalid_kind": "a"},
            },
            "unknown task kind",
        ),
        (
            {
                "type": "composite",
                "backends": {
                    "a": {"type": "local_docker"},
                    "b": {"type": "local_docker"},
                },
                "by_kind": {"close": "a", "scorer": "b"},
            },
            "conflicting backends",
        ),
        (
            {
                "type": "composite",
                "backends": {"a": {"type": "no_such_sub"}},
                "by_kind": {"episode": "a"},
            },
            "unknown execution backend: no_such_sub",
        ),
        (
            {
                "type": "composite",
                "backends": {"a": {"type": "local_docker", "slots": {"episode": 4, "campaign": 0, "scorer": 0}}},
                "by_kind": {"campaign": "a"},
            },
            "at least 1 slot",
        ),
        (
            {"type": "composite", "backends": {}, "by_kind": {"episode": "a"}},
            "non-empty 'backends'",
        ),
        (
            {"type": "composite", "backends": {"a": {"type": "local_docker"}}, "by_kind": {}},
            "non-empty 'by_kind'",
        ),
    ],
)
def test_invalid_backend_configs_raise_value_error(backend_cfg, match):
    deploy = {
        "scheduler": {
            "slots": {"episode": 2, "campaign": 1, "scorer": 1},
            "backend": backend_cfg,
        }
    }
    with pytest.raises(ValueError, match=match):
        build_backend(deploy)


def test_composite_direct_validation_and_register_reserved():
    with pytest.raises(ValueError, match="unknown task kind"):
        CompositeBackend({"bogus": FakeBackend("x", {"episode": 1})})
    with pytest.raises(ValueError, match="composite"):
        register_backend("composite", _make_fake_factory("bad"))


def test_runtime_scheduler_runs_tasks_with_configured_composite_backend(tmp_path, monkeypatch):
    created: dict[str, FakeBackend] = {}

    def make_backend(cfg: dict, deploy: dict) -> FakeBackend:
        instance = FakeBackend(cfg["label"], cfg["slots"])
        created[cfg["label"]] = instance
        return instance

    monkeypatch.setattr(backend_mod, "_BACKENDS", dict(backend_mod._BACKENDS))
    register_backend("fake_exec", make_backend)

    class FakeOpener:
        def open(self, url, timeout=10):
            return io.BytesIO(json.dumps({"providers": {"p": {}}}).encode())

    monkeypatch.setattr(runtime, "build_opener", lambda *args, **kwargs: FakeOpener())
    monkeypatch.setattr("ldm_rl.scheduler.loop.time.sleep", lambda _: None)

    queue = SqliteQueue(tmp_path / "queue.sqlite")
    queue.put([
        Task("episode:run/s/g/p0-a0", "episode", "run", "p", {"spec": {"attempt": 0}}),
        Task("close:run/s/g", "close", "run", None, {}),
    ])
    ctx = SimpleNamespace(
        data_root=tmp_path,
        gateway_url="http://127.0.0.1:8900",
        providers={"p": SimpleNamespace(limits={"max_inflight": 2})},
        deploy={
            "scheduler": {
                "slots": {"episode": 2, "campaign": 1, "scorer": 1},
                "backend": {
                    "type": "composite",
                    "backends": {
                        "ep": {"type": "fake_exec", "label": "ep-pool", "slots": {"episode": 2}},
                        "sc": {"type": "fake_exec", "label": "close-pool", "slots": {"close": 1}},
                    },
                    "by_kind": {"episode": "ep", "scorer": "sc"},
                },
                "duty_cycle": 1.0,
                "lease_sec": 30,
                "heartbeat_sec": 5,
                "retry_backoff_sec": 0,
            }
        },
    )

    sched = runtime.scheduler(ctx, queue)
    assert isinstance(sched.backend, CompositeBackend)
    assert sched.capacity == {"episode": 2, "campaign": 0, "close": 1, "advance": 0}
    sched.run("run")

    assert created["ep-pool"].seen == ["episode:run/s/g/p0-a0"]
    assert created["close-pool"].seen == ["close:run/s/g"]
    tasks = {task.task_id: task for task in queue.list("run")}
    assert tasks["episode:run/s/g/p0-a0"].state == "done"
    assert tasks["episode:run/s/g/p0-a0"].result["backend"] == "ep-pool"
    assert tasks["close:run/s/g"].state == "done"
    assert tasks["close:run/s/g"].result["backend"] == "close-pool"


@pytest.mark.parametrize("name", ["sandbox", "delta_sandbox"])
def test_sandbox_execution_config_and_composite_routing(tmp_path, monkeypatch, name):
    from ldm_rl.sandbox.config import Execution
    from ldm_rl.scheduler import RunContext, SandboxBackend

    deploy = {"data_root": str(tmp_path), "sandbox": {"default_profile": "cpu"},
              "tts": {"sidecar": {"transport": "docker"}, "tool_backend": "gondolin"},
              "scheduler": {"slots": {"episode": 2, "campaign": 1, "close": 1}}}
    deploy["scheduler"]["backend"] = {"type": name}
    sandbox = build_backend(deploy)
    assert isinstance(sandbox, SandboxBackend)
    assert sandbox.execution == Execution("sandbox", "sandbox", "docker", "gondolin", "cpu")
    deploy["scheduler"]["backend"]["execution"] = {"scorer": "local_docker", "tts_sidecar": "docker"}
    assert build_backend(deploy).execution == Execution("sandbox", "local_docker", "docker", "gondolin", "cpu")
    deploy["scheduler"]["backend"]["execution"] = {"scorer": "invalid"}
    with pytest.raises(ValueError, match="scorer"):
        build_backend(deploy)

    deploy["scheduler"]["backend"] = {"type": "composite", "backends": {
        "local": {"type": "local_docker"}, "remote": {"type": name}},
        "by_kind": {"campaign": "local", "episode": "remote", "close": "remote"}}
    composite = build_backend(deploy)
    seen = {}
    monkeypatch.setattr(LocalDockerBackend, "_run", lambda self, task, ctx:
                        seen.setdefault(task.kind, ctx.execution) or TaskResult(task.task_id, "done", {}))
    ctx = RunContext(tmp_path, None, None, {}, "http://gateway", deploy)
    for kind in ("campaign", "episode", "close"):
        composite.run(Task(kind, kind, "run", None, {}), ctx)
    assert seen == {"campaign": Execution(), "episode": sandbox.execution, "close": sandbox.execution}
    assert ctx.execution == Execution()


def test_close_infra_retries_are_bounded_and_runner_injected(tmp_path, monkeypatch):
    from ldm_rl import cli
    from ldm_rl.cases import adapter, scorer
    from ldm_rl.sandbox.config import Execution
    from ldm_rl.scheduler import RunContext

    backend = LocalDockerBackend({"close": 1})
    deploy = {"scheduler": {"close_infra_retries": 2}}
    ctx = RunContext(tmp_path, None, None, {}, "http://gateway", deploy)
    marker = object()
    monkeypatch.setattr("ldm_rl.cases.config.load_case", lambda *a, **kw: object())
    monkeypatch.setattr(scorer, "build_scorer_runner", lambda execution, config:
                        marker if execution == Execution() and config is deploy else None)
    monkeypatch.setattr(adapter, "CaseAdapter", lambda case, scorer: scorer)
    def fail(args, case, runner):
        assert runner is marker
        raise scorer.ScorerInfraError("offline")
    monkeypatch.setattr(cli, "close", fail)
    task = Task("close-id", "close", "run", None, {"case": "case.yaml", "reward_types": []})
    for _ in range(2):
        result = backend.run(task, ctx)
        assert result.state == "done" and result.result == {"status": "pending", "failure": "scorer_infra"}
    result = backend.run(task, ctx)
    assert result.state == "failed" and result.result == {"error": "offline"}


def test_open_deployment_dynamic_gateway_and_proxy(tmp_path, monkeypatch):
    import yaml

    url_file, token_file = tmp_path / "url", tmp_path / "token"
    url_file.write_text("http://sandbox-gateway:9000\n")
    token_file.write_text("abc token\n")
    deploy = {"data_root": str(tmp_path), "providers": str(tmp_path / "providers.yaml"),
              "storage": {"backend": "local"}, "database": {"url": f"sqlite:///{tmp_path}/db.sqlite"},
              "gateway": {"url": "http://fallback", "url_file": str(url_file),
                          "access_token_file": str(token_file), "local_url": "http://local-gateway:9000"}}
    (tmp_path / "providers.yaml").write_text("providers: {}\n")
    path = tmp_path / "deploy.yaml"
    path.write_text(yaml.safe_dump(deploy))
    monkeypatch.setenv("NO_PROXY", "existing")
    monkeypatch.setenv("no_proxy", "existing")
    ctx, _ = runtime.open_deployment(path)
    assert ctx.gateway_url == "http://sandbox-gateway:9000/k/abc%20token"
    import os
    assert os.environ["NO_PROXY"] == os.environ["no_proxy"] == "existing,sandbox-gateway,local-gateway"


def test_composite_docker_integration(tmp_path):
    """Exercise real sandbox episodes, scoring and reward conservation on H20."""
    import math
    import os
    import socket
    import subprocess
    import sys
    import time
    from dataclasses import asdict

    import yaml

    from ldm_rl import cli
    from ldm_rl.cases.adapter import CaseAdapter
    from ldm_rl.cases.config import load_case
    from ldm_rl.episode.spec import EpisodeSpec, ModelEndpoint
    from ldm_rl.index import SqliteIndex
    from ldm_rl.profile import PROFILE_DIR
    from ldm_rl.providers.config import load_providers
    from ldm_rl.scheduler import RunContext
    from ldm_rl.snapshot.make_snapshot import make_snapshot
    from ldm_rl.storage import LocalStorage

    if os.environ.get("C7_COMPOSITE_DOCKER") != "1":
        pytest.skip("explicit H20 Docker regression only")

    def port():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    def ready(number):
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", number), timeout=0.2):
                    return
            except OSError:
                time.sleep(0.1)
        raise AssertionError("server did not start")

    def containers():
        output = subprocess.check_output(["docker", "ps", "-aq", "--filter", "name=^ldmsb-"], text=True)
        return set(output.splitlines())

    before = containers()
    root = tmp_path / "data"
    root.mkdir()
    host = subprocess.check_output(["docker", "network", "inspect", "bridge", "--format",
                                    "{{range .IPAM.Config}}{{.Gateway}}{{end}}"], text=True).strip()
    upstream_port, gateway_port = port(), port()
    gateway_url = f"http://{host}:{gateway_port}"
    base_candidate = {"model_weights": [1, 1, 1], "model_share": 1, "memory": 1,
                      "penetration": 1, "surface_share": 0, "mix": 1, "wind_power": 1,
                      "strat": 1, "mix_depth": 1, "weather": 0}
    routes = {}
    for i in range(4):
        candidate = {**base_candidate, "model_weights": [1, 1 + i, 1]}
        routes[f"ep{i}"] = {"turns": [
            {"function_calls": [{"name": "bash", "arguments": {"command":
                f"printf '%s' '{json.dumps(candidate)}' > /workspace/candidate.json"}}]},
            {"function_calls": [{"name": "submit_candidates", "arguments": {"candidates": ["candidate.json"]}}]},
            {"text": "Done."}], "compaction": {"text": "Summary."}}
    script = tmp_path / "script.yaml"
    script.write_text(yaml.safe_dump({"routes": routes}))
    model = {"context_window": 262144, "max_output_tokens": 32768, "thinking": "high",
             "reasoning_visibility": "plaintext", "capabilities": {},
             "pi": {"reasoning": True, "input": ["text"]}}
    provider_path = tmp_path / "providers.yaml"
    provider_path.write_text(yaml.safe_dump({"providers": {
        f"fake{i}": {"api": "openai-responses", "base_url": f"http://127.0.0.1:{upstream_port}/ep{i}",
                    "auth": {"scheme": "none"}, "models": {"fake": model}} for i in range(4)}}))
    case_path = Path("src/ldm_rl/cases/dev_d085/case.yaml").resolve()
    case = load_case(case_path)
    deploy = {"data_root": str(root), "providers": str(provider_path), "storage": {"backend": "local"},
              "gateway": {"listen": f"0.0.0.0:{gateway_port}", "url": gateway_url,
                          "state_dir": str(root / "gateway")},
              "sandbox": {"providers": {"docker": {"type": "docker", "network": "bridge"}},
                          "profiles": {"cpu": {"provider": "docker", "cpu": 2, "memory": "4Gi",
                              "layout": {"user": "ldmagent", "readonly": "permissions", "egress": "open"}}},
                          "runtime": {"pi": {"mode": "image"}}},
              "scheduler": {"slots": {"episode": 2, "campaign": 1, "close": 1},
                            "backend": {"type": "composite", "backends": {
                                "local": {"type": "local_docker"}, "sandbox": {"type": "sandbox", "profile": "cpu"}},
                                "by_kind": {"campaign": "local", "episode": "sandbox", "close": "sandbox"}}}}
    deploy_path = tmp_path / "deploy.yaml"
    deploy_path.write_text(yaml.safe_dump(deploy))
    processes = []
    try:
        processes.append(subprocess.Popen([sys.executable, "-m", "ldm_rl.testing.fake_upstream", "--api", "openai-responses",
            "--listen", f"127.0.0.1:{upstream_port}", "--script", str(script)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        ready(upstream_port)
        processes.append(subprocess.Popen([sys.executable, "-m", "ldm_rl.gateway", "--deploy", str(deploy_path)],
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        ready(gateway_port)
        ctx = RunContext(root, LocalStorage(root), SqliteIndex(root / "index.sqlite"),
                         load_providers(provider_path), gateway_url, deploy)
        backend = build_backend(deploy)
        snapshot = "dev_d085/reg/r0"
        make_snapshot(CaseAdapter(case), [], 0, case.campaign["rounds"], root / "snapshots" / snapshot, ctx=ctx)
        for round_index in range(2):
            for position in range(2):
                provider = f"fake{2 * round_index + position}"
                spec = EpisodeSpec("reg", snapshot, ModelEndpoint(provider, "fake", gateway_url),
                                   42 + position, "g", position)
                payload = {"case": str(case_path), "profile": str(PROFILE_DIR), "spec": asdict(spec), "m": 2}
                result = backend.run(Task(f"episode-{round_index}-{position}", "episode", "reg", provider, payload), ctx)
                assert result.result["status"] == "ok", result
            payload = {"case": str(case_path), "snapshot": snapshot, "group_id": "g", "m": 2,
                       "failure_reward": 0, "reward_types": [] if round_index == 0 else
                       ["qei_single", "qei_marginal", "measured"], "n_mc": 64, "seed": 1}
            result = backend.run(Task(f"close-{round_index}", "close", "reg", None, payload), ctx)
            group = root / "groups/reg" / snapshot / "g"
            if result.state != "done" or result.result["status"] != "complete":
                receipt_path = group / "close.json"
                pytest.fail(f"{result}; close={receipt_path.read_text() if receipt_path.exists() else 'missing'}")
            closed = json.loads((group / "close.json").read_text())
            assert closed["scorer"]["runner"] in ("sandbox", "warm_http")
            assert closed["scorer"]["image"] == case.images["scorer"]
            assert len(closed["Y_t"]) == 2
            if round_index == 0:
                args = SimpleNamespace(data_root=root, from_snapshot=snapshot, run_id="reg", group_id="g", ctx=ctx)
                advanced = cli.next_snapshot(args, case, CaseAdapter(case))
                assert advanced["meta"]["gp_available"]
                snapshot = advanced["snapshot_id"]
            else:
                rewards = [json.loads(line) for line in (group / "rewards.jsonl").read_text().splitlines()]
                assert {row["type"] for row in rewards} == {"qei_single", "qei_marginal", "measured_attribution"}
                incumbent = json.loads((root / "snapshots" / snapshot / "private/incumbent.json").read_text())["I_t"]
                expected = math.fsum(max(value - incumbent, 0) for value in closed["Y_t"].values())
                actual = math.fsum(row["value"] for row in rewards if row["type"] == "measured_attribution")
                assert math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12)
                print(f"C7_CONSERVATION actual={actual} expected={expected} rewards={len(rewards)}", flush=True)
    finally:
        for process in reversed(processes):
            process.terminate()
            process.wait(timeout=10)
        assert containers() == before


def test_scheduler_releases_close_for_infra_backoff(tmp_path, monkeypatch):
    from ldm_rl import cli
    from ldm_rl.cases import adapter, scorer
    from ldm_rl.scheduler import RunContext
    from ldm_rl.scheduler.loop import Scheduler

    queue = SqliteQueue(tmp_path / "queue.sqlite")
    task = Task("close-retry", "close", "run", None, {"case": "case.yaml", "reward_types": []})
    queue.put([task])
    attempts = []
    monkeypatch.setattr("ldm_rl.cases.config.load_case", lambda *args, **kwargs: object())
    monkeypatch.setattr(adapter, "CaseAdapter", lambda case, scorer: scorer)
    monkeypatch.setattr(scorer, "build_scorer_runner", lambda *args: object())
    def close(*args):
        attempts.append(1)
        if len(attempts) < 3:
            raise scorer.ScorerInfraError("transient")
        return {"status": "complete"}
    monkeypatch.setattr(cli, "close", close)
    releases = []
    original_release = queue.release
    def release(*args, **kwargs):
        releases.append((args, kwargs))
        return original_release(*args, **kwargs)
    monkeypatch.setattr(queue, "release", release)
    deploy = {"scheduler": {"slots": {"close": 1}, "duty_cycle": 1, "lease_sec": 30,
                            "heartbeat_sec": 5, "retry_backoff_sec": 0}}
    ctx = RunContext(tmp_path, None, None, {}, "http://gateway", deploy)
    Scheduler(queue, LocalDockerBackend({"close": 1}), ctx, lambda: {"providers": {}}).run("run")
    assert len(attempts) == 3 and len(releases) == 2
    assert queue.list("run")[0].result["status"] == "complete"


@pytest.mark.parametrize("tts,execution,expected", [
    ({}, {}, ("process", "remote")),
    ({"sidecar_transport": "docker", "tool_backend": "gondolin"}, {}, ("docker", "gondolin")),
    ({"sidecar": {"transport": "docker"}, "tool_backend": "gondolin"}, {}, ("docker", "gondolin")),
    ({"sidecar_transport": "docker", "tool_backend": "gondolin"},
     {"tts_sidecar": "process", "tts_tools": "remote"}, ("process", "remote")),
    ({"sidecar_transport": "docker", "tool_backend": "gondolin"},
     {"tts_sidecar": None, "tts_tools": None}, (None, None)),
])
def test_sandbox_tts_execution_precedence(tmp_path, tts, execution, expected):
    deploy = {"data_root": str(tmp_path), "tts": tts,
              "scheduler": {"slots": {"campaign": 1}, "backend": {"type": "sandbox", "execution": execution}}}
    actual = build_backend(deploy).execution
    assert (actual.tts_sidecar, actual.tts_tools) == expected


def test_campaign_pause_released_and_resumed(tmp_path, monkeypatch):
    from ldm_tts.contracts.evaluation import EvaluationPaused

    from ldm_rl.scheduler import RunContext
    from ldm_rl.scheduler.loop import Scheduler
    from ldm_rl.storage import LocalStorage

    case = SimpleNamespace(campaign={"rounds": 1})
    monkeypatch.setattr("ldm_rl.cases.config.load_case", lambda *args, **kwargs: case)
    attempts = []
    def campaign(case, teacher, run_dir, ctx, *, seed, resume):
        attempts.append(resume)
        if len(attempts) == 1:
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "checkpoint.json").write_text('{"next_round": 0}')
            raise EvaluationPaused("temporary")
        return SimpleNamespace(engine=SimpleNamespace(state=SimpleNamespace(next_round=1)))
    monkeypatch.setattr("ldm_rl.tts.campaign.run_tts_campaign", campaign)
    queue = SqliteQueue(tmp_path / "queue.sqlite")
    task = Task("campaign-run", "campaign", "run", "p", {"case": "case.yaml", "run_dir": str(tmp_path / "run"),
                                                                "teacher": "p/model"})
    queue.put([task])
    releases = []
    original = queue.release
    def release(*args, **kwargs):
        releases.append((args, kwargs))
        return original(*args, **kwargs)
    monkeypatch.setattr(queue, "release", release)
    deploy = {"scheduler": {"duty_cycle": 1, "lease_sec": 30, "heartbeat_sec": 5, "retry_backoff_sec": 0}}
    ctx = RunContext(tmp_path, LocalStorage(tmp_path), None, {"p": SimpleNamespace(limits={})}, "", deploy)
    Scheduler(queue, LocalDockerBackend({"campaign": 1}), ctx, lambda: {"providers": {}}).run("run")
    assert attempts == [False, True] and len(releases) == 1
    assert queue.list("run")[0].result["status"] == "completed"


def test_campaign_pause_retry_limit_is_per_task(tmp_path, monkeypatch):
    from ldm_tts.contracts.evaluation import EvaluationPaused

    from ldm_rl.scheduler import RunContext
    from ldm_rl.storage import LocalStorage

    monkeypatch.setattr("ldm_rl.cases.config.load_case", lambda *a, **kw: object())
    def pause(*args, **kwargs):
        raise EvaluationPaused("still paused")
    monkeypatch.setattr("ldm_rl.tts.campaign.run_tts_campaign", pause)
    ctx = RunContext(tmp_path, LocalStorage(tmp_path), None, {}, "", {"scheduler": {"campaign_infra_retries": 2}})
    backend = LocalDockerBackend({"campaign": 1})
    def task(name):
        return Task(name, "campaign", "run", "p", {"case": "case.yaml", "run_dir": str(tmp_path / name),
                                                       "teacher": "p/model"})
    first, second = task("first"), task("second")
    for current in (first, first, second):
        result = backend.run(current, ctx)
        assert result.state == "done" and result.result == {"status": "pending", "failure": "paused_evaluation"}
    result = backend.run(first, ctx)
    assert result.state == "failed" and result.result == {"error": "still paused"}
    assert backend.run(second, ctx).state == "done"


def test_campaign_quota_error_pauses_and_cleans_r0_shell(tmp_path, monkeypatch):
    from ldm_rl.scheduler import RunContext
    from ldm_rl.storage import LocalStorage

    monkeypatch.setattr("ldm_rl.cases.config.load_case", lambda *a, **kw: SimpleNamespace(campaign={"rounds": 1}, case_id="c1"))
    run_dir = tmp_path / "campaigns" / "c1" / "r1"
    run_dir.mkdir(parents=True)
    # Stale uncommitted R0 shell (campaign.json without checkpoint.json or round_* dirs)
    (run_dir / "campaign.json").write_text('{"task":"c1"}')
    seen_exists = []

    def fake_campaign(case, teacher, rdir, ctx, *, seed, resume):
        seen_exists.append(((rdir / "campaign.json").exists(), resume))
        raise RuntimeError('OpenAI API error (403): {"message":"用户额度不足, 剩余额度: $-0.13"}')

    monkeypatch.setattr("ldm_rl.tts.campaign.run_tts_campaign", fake_campaign)
    ctx = RunContext(tmp_path, LocalStorage(tmp_path), None, {}, "", {"scheduler": {"quota_retry_backoff_sec": 300}})
    backend = LocalDockerBackend({"campaign": 1})
    task = Task("campaign:c1/r1", "campaign", "r1", "p", {"case": "case.yaml", "run_dir": str(run_dir), "teacher": "p/m"})
    res = backend.run(task, ctx)
    assert seen_exists == [(False, False)]
    assert res.state == "done"
    assert res.result["status"] == "pending"
    assert res.result["failure"] == "paused_quota"
    assert isinstance(res.result["not_before"], float)
    assert backend.campaign_infra_failures == {}

    # Non-quota errors still propagate.
    monkeypatch.setattr("ldm_rl.tts.campaign.run_tts_campaign", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("unexpected crash")))
    with pytest.raises(RuntimeError, match="unexpected crash"):
        backend.run(task, ctx)

    # HIGH #2: Harness-style 401 unauthorized and insufficient_quota both pause as paused_quota.
    for msg in ("provider response failed: 401 unauthorized", "provider response failed: insufficient_quota: Check billing."):
        monkeypatch.setattr("ldm_rl.tts.campaign.run_tts_campaign", lambda *a, _m=msg, **kw: (_ for _ in ()).throw(RuntimeError(_m)))
        res_q = backend.run(task, ctx)
        assert res_q.state == "done" and res_q.result["status"] == "pending" and res_q.result["failure"] == "paused_quota"

    # HIGH #5: Paid R0 session (200 in gateway/index.jsonl, no checkpoint.json) resumes instead of unlinking campaign.json.
    paid_dir = tmp_path / "campaigns" / "c1" / "r_paid"
    (paid_dir / "gateway").mkdir(parents=True)
    (paid_dir / "campaign.json").write_text('{"task":"c1"}')
    (paid_dir / "run.json").write_text('{"state":"failed"}')
    (paid_dir / "gateway" / "index.jsonl").write_text('{"seq":1,"status":200}\n')
    seen_paid = []

    def fake_paid(case, teacher, rdir, ctx, *, seed, resume):
        seen_paid.append(((rdir / "campaign.json").exists(), resume))
        return SimpleNamespace(engine=SimpleNamespace(state=SimpleNamespace(next_round=1)))

    monkeypatch.setattr("ldm_rl.tts.campaign.run_tts_campaign", fake_paid)
    paid_task = Task("campaign:c1/r_paid", "campaign", "r_paid", "p", {"case": "case.yaml", "run_dir": str(paid_dir), "teacher": "p/m"})
    res_p = backend.run(paid_task, ctx)
    assert res_p.state == "done" and res_p.result["status"] == "completed"
    assert seen_paid == [(True, True)]

    # R2 HIGH #4: Last-round checkpoint with run.json state="running" must NOT short-circuit to completed.
    stale_dir = tmp_path / "campaigns" / "c1" / "r_stale"
    stale_dir.mkdir(parents=True)
    (stale_dir / "campaign.json").write_text('{"task":"c1"}')
    (stale_dir / "checkpoint.json").write_text('{"state":{"next_round":1}}')
    (stale_dir / "run.json").write_text('{"state":"running"}')
    seen_stale = []

    def fake_stale(case, teacher, rdir, ctx, *, seed, resume):
        seen_stale.append(resume)
        return SimpleNamespace(engine=SimpleNamespace(state=SimpleNamespace(next_round=1)))

    monkeypatch.setattr("ldm_rl.tts.campaign.run_tts_campaign", fake_stale)
    stale_task = Task("campaign:c1/r_stale", "campaign", "r_stale", "p", {"case": "case.yaml", "run_dir": str(stale_dir), "teacher": "p/m"})
    res_s = backend.run(stale_task, ctx)
    assert res_s.state == "done" and res_s.result["status"] == "completed"
    assert seen_stale == [True]

    # H12/H20: terminal completed publish() scrubs legacy sandbox_env.json (incl. arbitrary configured env_from_file key TOK) and run.json BEFORE storage.put_tree().
    term_dir = tmp_path / "campaigns" / "c1" / "r_term"
    term_dir.mkdir(parents=True)
    (term_dir / "checkpoint.json").write_text('{"state":{"next_round":1}}')
    (term_dir / "sandbox_env.json").write_text('{"PATH":"/usr/bin","BIO_TOOL_GATEWAY_TOKEN":"legacy-tok","TOK":"arb-secret"}')
    (term_dir / "run.json").write_text('{"state":"completed","alignment":{"guestEnv":{"PATH":"/usr/bin","BIO_TOOL_GATEWAY_URL":"http://old:1","TOK":"arb-secret"}}}')
    seen_uploaded = []

    class _SpyStorage(LocalStorage):
        def put_tree(self, pfx, local_dir, plain=()):
            seen_uploaded.append((
                (local_dir / "sandbox_env.json").read_text(),
                (local_dir / "run.json").read_text(),
            ))

    deploy_h20 = {"scheduler": {}, "sandbox": {"providers": {"d": {"type": "docker", "env_from_file": {"TOK": str(tmp_path / "nonexistent.tok")}}}}}
    term_ctx = RunContext(tmp_path, _SpyStorage(tmp_path), SimpleNamespace(upsert=lambda *a, **kw: None), {}, "", deploy_h20)
    term_task = Task("campaign:c1/r_term", "campaign", "r_term", "p", {"case": "case.yaml", "run_dir": str(term_dir), "teacher": "p/m"})
    res_t = backend.run(term_task, term_ctx)
    assert res_t.state == "done" and res_t.result["status"] == "completed"
    assert len(seen_uploaded) == 1
    assert "legacy-tok" not in seen_uploaded[0][0]
    assert "arb-secret" not in seen_uploaded[0][0]
    assert "BIO_TOOL_GATEWAY_URL" not in seen_uploaded[0][1]
    assert "arb-secret" not in seen_uploaded[0][1]
