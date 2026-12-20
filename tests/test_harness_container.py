from __future__ import annotations

from types import SimpleNamespace

import pytest

import ldm_tts.harness.container as container


def test_timeout_repair_is_explicit_and_scoped(monkeypatch,tmp_path):
    monkeypatch.delenv('LDM_PI_RECOVER_TIMEOUT_TURN',raising=False)
    command=container.pi_sidecar_command(tmp_path,'fixture',cache_root=tmp_path/'cache')
    assert not any('LDM_PI_RECOVER_TIMEOUT_TURN=' in arg for arg in command)
    monkeypatch.setenv('LDM_PI_RECOVER_TIMEOUT_TURN','decision_epoch_00001')
    monkeypatch.setenv('PRIVATE_TEST_SECRET','never-forward')
    command=container.pi_sidecar_command(tmp_path,'fixture',cache_root=tmp_path/'cache')
    assert 'LDM_PI_RECOVER_TIMEOUT_TURN=decision_epoch_00001' in command
    assert not any('PRIVATE_TEST_SECRET' in arg or 'never-forward' in arg for arg in command)


def test_recovery_image_requires_authorization_and_records_version(monkeypatch, tmp_path):
    import json
    monkeypatch.setenv('LDM_PI_RECOVERY_IMAGE', 'harness:repaired')
    monkeypatch.delenv('LDM_PI_RECOVER_TIMEOUT_TURN', raising=False)
    with pytest.raises(ValueError, match='explicitly authorized'):
        container.pi_sidecar_command(tmp_path, 'original', cache_root=tmp_path/'cache')
    monkeypatch.setenv('LDM_PI_RECOVER_TIMEOUT_TURN', 'turn1')
    monkeypatch.setenv('LDM_PI_PRIOR_IMPLEMENTATION_SHA256', 'a'*64)
    command = container.pi_sidecar_command(tmp_path, 'original', cache_root=tmp_path/'cache')
    assert command[-1] == 'harness:repaired'
    assert 'LDM_PI_PRIOR_IMPLEMENTATION_SHA256='+'a'*64 in command
    assert json.loads((tmp_path/'recovery-runtime.json').read_text()) == {
        'configured_image': 'original', 'recovery_image': 'harness:repaired', 'authorized_turn': 'turn1',
        'prior_implementation_sha256': 'a'*64}


def test_provider_network_is_opt_in_and_keeps_internal_proxy_local(tmp_path):
    assert container.provider_network_options({}) == {"network": "bridge", "provider_environment": {}}
    options = container.provider_network_options({"sidecar_network": "host", "provider_proxy_url": "http://127.0.0.1:7897"})
    command = container.pi_sidecar_command(tmp_path, "fixture", cache_root=tmp_path / "cache", **options)
    assert command[command.index("--network") + 1] == "host"
    assert "NODE_USE_ENV_PROXY=1" in command
    assert "NO_PROXY=127.0.0.1,localhost,::1" in command
    assert "HTTPS_PROXY=http://127.0.0.1:7897" in command


@pytest.mark.parametrize("proxy", ["socks5://localhost:1", "http://user:secret@localhost:1", "http://localhost:1/?key=secret", "http://localhost:1/path"])
def test_provider_proxy_rejects_credentials_and_non_proxy_urls(proxy):
    with pytest.raises(ValueError, match="credential-free"):
        container.provider_network_options({"provider_proxy_url": proxy})


def test_local_identity_includes_the_kvm_group(monkeypatch) -> None:
    monkeypatch.setattr(container.os, "getuid", lambda: 1001, raising=False)
    monkeypatch.setattr(container.os, "getgid", lambda: 1002, raising=False)
    monkeypatch.setattr(
        container.os,
        "stat",
        lambda _: SimpleNamespace(st_gid=108),
    )

    user = container.resolve_container_user(None)

    assert user == "1001:1002"
    assert container.docker_identity_args(user) == (
        "--user",
        "1001:1002",
        "--group-add",
        "108",
    )


def test_remote_docker_does_not_use_local_identity_or_kvm_group(monkeypatch) -> None:
    monkeypatch.setattr(container.os, "getuid", lambda: 1001, raising=False)
    monkeypatch.setattr(container.os, "getgid", lambda: 1002, raising=False)
    docker_host = "tcp://docker.example.test:2376"

    assert container.resolve_container_user(None, docker_host) == ""
    assert container.docker_identity_args("2001:2002", docker_host) == (
        "--user",
        "2001:2002",
    )


def test_identity_works_without_kvm(monkeypatch) -> None:
    def missing_kvm(_):
        raise FileNotFoundError

    monkeypatch.setattr(container.os, "stat", missing_kvm)

    assert container.docker_identity_args("1001:1002") == (
        "--user",
        "1001:1002",
    )


def test_pi_sidecar_keeps_runtime_mounts_separate_from_task_resources(tmp_path):
    artifacts = tmp_path / "sample artifacts"
    cache = tmp_path / "cache"
    resources = tmp_path / "public resources"
    socket = tmp_path / "host socket"
    command = container.pi_sidecar_command(
        artifacts, "pi-fixture:1", cache_root=cache,
        environment={"LDM_TASK_CONTEXT": "/artifacts/context.json"},
        mounts=((resources, "/resources", True), (socket, "/task-host", False)),
    )
    mounts = [command[i + 1] for i, arg in enumerate(command) if arg == "--mount"]
    assert mounts == [
        f"type=bind,src={artifacts},dst=/artifacts",
        f"type=bind,src={cache},dst=/runtime-home/.cache/gondolin",
        f"type=bind,src={resources},dst=/resources,readonly",
        f"type=bind,src={socket},dst=/task-host",
    ]
    env = dict(command[i + 1].split("=", 1) for i, arg in enumerate(command) if arg == "--env")
    assert env == {
        "HOME": "/runtime-home",
        "XDG_CACHE_HOME": "/runtime-home/.cache",
        "GONDOLIN_IMAGE_STORE": "/runtime-home/.cache/gondolin/images",
        "GONDOLIN_SESSIONS_DIR": "/runtime-home/.cache/gondolin/sessions",
        "LDM_HARNESS_CACHE_ROOT": "/runtime-home/.cache/gondolin",
        "TMPDIR": "/runtime-home/.cache/gondolin/runtime-overlays",
        "LDM_TASK_CONTEXT": "/artifacts/context.json",
    }
    assert (cache / "runtime-overlays").is_dir()
    assert command[:4] == ["docker", "run", "--rm", "-i"]
    assert command[command.index("--device") + 1] == "/dev/kvm"
    assert command[-1] == "pi-fixture:1"


def test_local_sidecar_uses_the_current_cpu_affinity(tmp_path, monkeypatch):
    monkeypatch.setattr(container.os, "sched_getaffinity", lambda pid: {9, 5, 13}, raising=False)
    command = container.pi_sidecar_command(tmp_path / "artifacts", "pi-fixture:1", cache_root=tmp_path / "cache")
    assert command[command.index("--cpuset-cpus") + 1] == "5,9,13"


def test_cpu_affinity_is_not_guessed_without_a_local_affinity_api(monkeypatch):
    monkeypatch.delattr(container.os, "sched_getaffinity", raising=False)
    assert container.docker_cpu_args() == ()


@pytest.mark.parametrize("user", [None, "2001:2002"])
def test_pi_sidecar_remote_launch_uses_remote_identity(tmp_path, user, monkeypatch):
    monkeypatch.setattr(container.os, "sched_getaffinity", lambda pid: {5, 9}, raising=False)
    host = "tcp://docker.example.test:2376"
    command = container.pi_sidecar_command(
        tmp_path / "artifacts", "pi-fixture:1", cache_root=tmp_path / "cache",
        docker_host=host, container_user=user,
    )
    assert command[:6] == ["docker", "--host", host, "run", "--rm", "-i"]
    assert "--group-add" not in command
    assert "--cpuset-cpus" not in command  # local CPU numbers need not exist on the remote daemon
    assert ("--user" in command) is (user is not None)
    if user is not None:
        assert command[command.index("--user") + 1] == user
