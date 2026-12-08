import os
import subprocess

import pytest

from ldm_rl.sandbox.base import SandboxSpec
from ldm_rl.sandbox.docker import DockerSandbox
from ldm_rl.sandbox.layout import apply
from ldm_rl.sandbox.transfer import get_tree, put_tree


@pytest.mark.skipif(os.environ.get("LDM_SANDBOX_DOCKER_SMOKE") != "1", reason="explicit Docker smoke only")
def test_docker_real(tmp_path):
    provider = DockerSandbox(caps=["SYS_ADMIN"])
    sid = provider.create(SandboxSpec("ldmrl-dev-agent:d085", 2, "4Gi"))
    try:
        inputs = tmp_path / "inputs"
        inputs.mkdir()
        (inputs / "data").write_text("input")
        layout = {"user": "root", "readonly": "bind_mount", "egress": "open"}
        apply(provider, sid, layout=layout, workspace_seed=None, inputs=inputs)
        assert provider.exec(sid, "cat /workspace/inputs/data", timeout_sec=10).stdout == b"input"
        result = provider.exec(sid, "echo denied > /workspace/inputs/data", timeout_sec=10)
        assert result.exit_code != 0
        source = tmp_path / "source"
        source.mkdir()
        (source / "file").write_text("content")
        put_tree(provider, sid, source, "/workspace/tree")
        get_tree(provider, sid, "/workspace/tree", tmp_path / "retrieved")
        assert (tmp_path / "retrieved/file").read_text() == "content"
    finally:
        provider.kill(sid)
    result = subprocess.run(["docker", "ps", "-q", "--no-trunc", "--filter", f"id={sid}"],
                            capture_output=True, check=True)
    assert not result.stdout.strip()
