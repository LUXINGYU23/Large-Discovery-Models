"""Cross-package unified architecture invariants between ldm_rl and ldm_tts."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest
from ldm_tts.sandbox.base import SandboxSpec
from ldm_tts.sandbox.fake import FakeSandboxProvider
from ldm_tts.sandbox.layout import TaskLayout

from ldm_rl.sandbox.config import resolve_layout

REPO_ROOT = Path(__file__).resolve().parents[2]
_ALIASED_SANDBOX_MODULES = ("base", "delta", "docker", "fake", "layout", "ledger", "transfer")


def test_sandbox_module_aliases_and_symbol_identity() -> None:
    """ldm_rl.sandbox.* modules and core symbols must be object-identical to ldm_tts.sandbox.*."""
    for name in _ALIASED_SANDBOX_MODULES:
        rl_mod = importlib.import_module(f"ldm_rl.sandbox.{name}")
        tts_mod = importlib.import_module(f"ldm_tts.sandbox.{name}")
        assert rl_mod is tts_mod
        assert sys.modules[f"ldm_rl.sandbox.{name}"] is tts_mod
        assert sys.modules[f"ldm_tts.sandbox.{name}"] is tts_mod

    import ldm_tts.sandbox.base as tts_base
    import ldm_tts.sandbox.delta as tts_delta
    import ldm_tts.sandbox.docker as tts_docker
    import ldm_tts.sandbox.fake as tts_fake
    import ldm_tts.sandbox.layout as tts_layout
    import ldm_tts.sandbox.ledger as tts_ledger
    import ldm_tts.sandbox.transfer as tts_transfer

    import ldm_rl.sandbox.base as rl_base
    import ldm_rl.sandbox.delta as rl_delta
    import ldm_rl.sandbox.docker as rl_docker
    import ldm_rl.sandbox.fake as rl_fake
    import ldm_rl.sandbox.layout as rl_layout
    import ldm_rl.sandbox.ledger as rl_ledger
    import ldm_rl.sandbox.transfer as rl_transfer

    assert rl_base.SandboxSpec is tts_base.SandboxSpec
    assert rl_base.ExecResult is tts_base.ExecResult
    assert rl_base.SandboxError is tts_base.SandboxError
    assert rl_base._signal_handler is tts_base._signal_handler
    assert rl_delta.DeltaCliSandbox is tts_delta.DeltaCliSandbox
    assert rl_docker.DockerSandbox is tts_docker.DockerSandbox
    assert rl_fake.FakeSandboxProvider is tts_fake.FakeSandboxProvider
    assert rl_layout.TaskLayout is tts_layout.TaskLayout
    assert rl_layout.apply is tts_layout.apply
    assert rl_layout.agent_command is tts_layout.agent_command
    assert rl_layout.put_resource is tts_layout.put_resource
    assert rl_layout.capture_env is tts_layout.capture_env
    assert rl_transfer.put_tree is tts_transfer.put_tree
    assert rl_transfer.get_tree is tts_transfer.get_tree
    assert rl_transfer.platform_exclude_dirs is tts_transfer.platform_exclude_dirs
    assert rl_ledger.LedgerProvider is tts_ledger.LedgerProvider
    assert rl_ledger.append is tts_ledger.append
    assert rl_ledger.reap is tts_ledger.reap


def test_monkeypatch_through_ldm_rl_hits_ldm_tts_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    """Monkeypatching ldm_rl.sandbox.* must mutate the shared ldm_tts.sandbox.* globals directly."""
    import ldm_tts.sandbox.delta as tts_delta
    import ldm_tts.sandbox.layout as tts_layout

    import ldm_rl.sandbox.delta as rl_delta
    import ldm_rl.sandbox.layout as rl_layout

    sleep_sentinel = lambda _seconds: None
    monkeypatch.setattr("ldm_rl.sandbox.delta.time.sleep", sleep_sentinel)
    assert rl_delta.time.sleep is sleep_sentinel
    assert tts_delta.time.sleep is sleep_sentinel

    put_tree_sentinel = lambda *_args, **_kwargs: None
    monkeypatch.setattr("ldm_rl.sandbox.layout.put_tree", put_tree_sentinel)
    assert rl_layout.put_tree is put_tree_sentinel
    assert tts_layout.put_tree is put_tree_sentinel


def test_shared_entrypoints_and_sidecar_pin_zero_duplication() -> None:
    """Remote runner and pinned Pi 0.5.0 sidecar must live once at the repository root."""
    assert not (REPO_ROOT / "rl" / "scripts" / "remote_run.py").exists()
    assert not (REPO_ROOT / "rl" / "scripts" / "sidecar.pinned.Dockerfile").exists()

    assert (REPO_ROOT / "scripts" / "remote_run.sh").is_file()
    assert (REPO_ROOT / "scripts" / "remote_run.py").is_file()

    rl_remote_sh = REPO_ROOT / "rl" / "scripts" / "remote_run.sh"
    assert rl_remote_sh.is_file()
    wrapper_text = rl_remote_sh.read_text(encoding="utf-8")
    assert "../../scripts/remote_run.sh" in wrapper_text
    assert 'exec "$root_runner"' in wrapper_text

    assert (REPO_ROOT / "harnesses" / "pi" / "Dockerfile.pinned").is_file()
    pkg = json.loads((REPO_ROOT / "harnesses" / "pi" / "package.json").read_text(encoding="utf-8"))
    assert pkg["version"] == "0.5.0"


def test_2b_exclusions_absent() -> None:
    """Excluded case-specific and vendor-specific assets must remain absent."""
    forbidden = (
        REPO_ROOT / "rl" / "src" / "ldm_rl" / "cases" / "d609",
        REPO_ROOT / "rl" / "docker" / "d609",
        REPO_ROOT / "rl" / "scripts" / "build_d609_images.sh",
        REPO_ROOT / "rl" / "scripts" / "oss_sts.py",
        REPO_ROOT / "rl" / "docs" / "runbook" / "oss.md",
        REPO_ROOT / "rl" / "tests" / "test_oss_sts.py",
    )
    for path in forbidden:
        assert not path.exists(), f"excluded path unexpectedly exists: {path}"
    assert list((REPO_ROOT / "rl" / "tests").glob("test_d609_*.py")) == []


def test_resolve_layout_defaults_and_task_layout_compatibility(tmp_path: Path) -> None:
    """resolve_layout outputs must match provider defaults and apply losslessly via TaskLayout."""
    deploy = {
        "sandbox": {
            "providers": {
                "cloud": {"type": "delta_cli"},
                "local": {"type": "docker"},
            }
        }
    }
    delta_layout = resolve_layout(deploy, "cloud")
    assert delta_layout == {
        "user": "ldmagent",
        "readonly": "permissions",
        "egress": "open",
        "hide_platform_dirs": False,
    }

    docker_layout = resolve_layout(deploy, "local")
    assert docker_layout == {
        "user": "root",
        "readonly": "bind_mount",
        "egress": "open",
        "hide_platform_dirs": False,
    }

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "state.json").write_text('{"round": 0}\n', encoding="utf-8")

    fake = FakeSandboxProvider()
    try:
        sid_delta = fake.create(SandboxSpec("fake-agent", 1, "1Gi"))
        applied_delta = TaskLayout.apply(
            fake,
            sid_delta,
            layout=delta_layout,
            workspace_seed=None,
            inputs=inputs,
        )
        assert applied_delta == delta_layout

        sid_docker = fake.create(SandboxSpec("fake-agent", 1, "1Gi"))
        applied_docker = TaskLayout.apply(
            fake,
            sid_docker,
            layout=docker_layout,
            workspace_seed=None,
            inputs=inputs,
        )
        assert applied_docker == docker_layout
    finally:
        fake.close()

    delta_cmd = TaskLayout.agent_command(delta_layout, "true", cwd="/workspace", env=None)
    assert "setpriv" in delta_cmd and "ldmagent" in delta_cmd
    docker_cmd = TaskLayout.agent_command(docker_layout, "true", cwd="/workspace", env=None)
    assert "setpriv" not in docker_cmd
