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
    assert backend.slots() == {"episode": 6, "campaign": 2, "close": 3}

    example_deploy = load_deploy(ROOT / "config/deploy.example.yaml")
    example_backend = build_backend(example_deploy)
    assert isinstance(example_backend, LocalDockerBackend)
    assert example_backend.slots() == {"episode": 16, "campaign": 2, "close": 4}


def test_explicit_local_docker_inherits_and_overrides_slots():
    base = {"scheduler": {"slots": {"episode": 8, "campaign": 2, "scorer": 4},
                          "backend": {"type": "local_docker"}}}
    inherited = build_backend(base)
    assert isinstance(inherited, LocalDockerBackend)
    assert inherited.slots() == {"episode": 8, "campaign": 2, "close": 4}

    custom = {"scheduler": {"slots": {"episode": 8, "campaign": 2, "scorer": 4},
                            "backend": {"type": "local_docker",
                                        "slots": {"episode": 3, "campaign": 1, "scorer": 2}}}}
    overridden = build_backend(custom)
    assert isinstance(overridden, LocalDockerBackend)
    assert overridden.slots() == {"episode": 3, "campaign": 1, "close": 2}

    close_key = {"scheduler": {"backend": {"type": "local_docker", "slots": {"episode": 2, "close": 5}}}}
    assert build_backend(close_key).slots() == {"episode": 2, "campaign": 0, "close": 5}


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
    assert backend.slots() == {"episode": 7, "campaign": 2, "close": 3}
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
    assert backend.slots() == {"episode": 5, "campaign": 0, "close": 2}
    res = backend.run(Task("close-1", "close", "run", None, {}), SimpleNamespace())
    assert res.result["backend"] == "scorer-runner"
    with pytest.raises(ValueError, match="no execution backend configured"):
        backend.run(Task("camp-1", "campaign", "run", "p", {}), SimpleNamespace())

    # Identical close and scorer targets do not conflict.
    deploy["scheduler"]["backend"]["by_kind"]["close"] = "sc"
    same_target = build_backend(deploy, registry={"fake": _make_fake_factory("fake")})
    assert same_target.slots() == {"episode": 5, "campaign": 0, "close": 2}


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
    assert sched.capacity == {"episode": 2, "campaign": 0, "close": 1}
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
    assert sandbox.execution == Execution("sandbox", "sandbox", "process", "remote", "cpu")
    deploy["scheduler"]["backend"]["execution"] = {"scorer": "local_docker", "tts_sidecar": "docker"}
    assert build_backend(deploy).execution == Execution("sandbox", "local_docker", "docker", "remote", "cpu")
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
