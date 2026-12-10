import importlib.util
import json
import subprocess
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location("oss_sts", Path(__file__).parents[1] / "scripts/oss_sts.py")
oss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oss)


def test_encoding_and_signature_string():
    assert oss.pe("a b/*~") == "a%20b%2F%2A~"
    assert oss.string_to_sign({"Action": "AssumeRole", "SignatureNonce": "fixed", "Timestamp": "2026-01-01T00:00:00Z"}) == (
        "GET&%2F&Action%3DAssumeRole%26SignatureNonce%3Dfixed%26Timestamp%3D2026-01-01T00%253A00%253A00Z"
    )


def test_policy():
    assert oss.policy("bucket", "test/path/") == {"Version": "1", "Statement": [
        {"Effect": "Allow", "Action": ["oss:GetObject", "oss:PutObject", "oss:DeleteObject",
                                        "oss:AbortMultipartUpload", "oss:ListParts"],
         "Resource": ["acs:oss:*:*:bucket/test/path/*"]},
        {"Effect": "Allow", "Action": ["oss:ListObjects"], "Resource": ["acs:oss:*:*:bucket"],
         "Condition": {"StringLike": {"oss:Prefix": ["test/path/*"]}}}]}


def test_static_source_priority_and_validation(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LDMRL_OSS_ACCESS_KEY_ID", "env-ak")
    monkeypatch.setenv("LDMRL_OSS_ACCESS_KEY_SECRET", "env-secret")
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"access_key_id": "file-ak", "access_key_secret": "file-secret"}))
    out = tmp_path / "output.json"
    assert oss.main(["issue", "--source", str(source), "--out", str(out)]) == 0
    assert json.loads(out.read_text()) == {"access_key_id": "file-ak", "access_key_secret": "file-secret"}
    assert out.stat().st_mode & 0o777 == 0o600
    assert oss.main(["issue", "--out", str(out)]) == 0
    assert json.loads(out.read_text()) == {"access_key_id": "env-ak", "access_key_secret": "env-secret"}
    assert oss.main(["issue", "--out", str(out), "--refresh-every", "1"]) == 1
    assert oss.main(["issue", "--out", str(out), "--role-arn", "example-role", "--no-policy",
                     "--duration", "1800", "--refresh-every", "901"]) == 1
    assert "file-secret" not in capsys.readouterr().out


def test_assume_role_payload(monkeypatch):
    class Response:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def read(self):
            return json.dumps({"Credentials": {"AccessKeyId": "temporary", "AccessKeySecret": "secret",
                                               "SecurityToken": "token", "Expiration": "tomorrow"}}).encode()
    seen = []
    def urlopen(url, timeout):
        seen.append((url, timeout))
        return Response()
    monkeypatch.setattr(oss.urllib.request, "urlopen", urlopen)
    args = SimpleNamespace(role_arn="role", session_name="session", duration=3600,
                           no_policy=False, bucket="bucket", prefix="test", sts_endpoint="sts.example.invalid")
    result = oss.assume_role(args, {"access_key_id": "ak", "access_key_secret": "secret"})
    assert result == {"access_key_id": "temporary", "access_key_secret": "secret",
                      "security_token": "token", "expiration": "tomorrow"}
    assert seen[0][1] == 10 and "Signature=" in seen[0][0] and "Policy=" in seen[0][0]


def test_sandbox_transfer_cleanup(monkeypatch):
    calls = []
    local_paths = []
    def run(command, **kwargs):
        calls.append(command)
        if "--source" in command:
            path = Path(command[command.index("--source") + 1])
            local_paths.append(path)
            assert path.stat().st_mode & 0o777 == 0o600
            assert json.loads(path.read_text())["access_key_secret"] == "secret-value"
        if command[2] == "run":
            return subprocess.CompletedProcess(command, 0, '{"ok": true, "data": {"exit_code": 0}}', "")
        return subprocess.CompletedProcess(command, 0, '{"ok": true}', "")
    monkeypatch.setattr(oss.subprocess, "run", run)
    args = SimpleNamespace(out=None, cli_bin="delta-cli", sandbox="sandbox-id", sandbox_path="/tmp/credentials")
    oss.write_credentials(args, {"access_key_id": "key-value", "access_key_secret": "secret-value"})
    assert calls[0][-2:] == ["--mode", "600"]
    assert calls[0][calls[0].index("--path") + 1] == "/tmp/credentials.tmp"
    assert calls[1][2] == "run" and calls[1][-1] == "mv -f /tmp/credentials.tmp /tmp/credentials"
    assert all("secret-value" not in arg and "key-value" not in arg for command in calls for arg in command)
    assert all(not path.exists() for path in local_paths)
    monkeypatch.setattr(oss.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess([], 0, '{"ok":false}', ""))
    with pytest.raises(RuntimeError):
        oss.write_credentials(args, {"access_key_id": "key-value", "access_key_secret": "secret-value"})
    monkeypatch.setattr(
        oss.subprocess, "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(
            cmd, 0, '{"ok": true, "data": {"exit_code": 1}}' if cmd[2] == "run" else '{"ok": true}', ""),
    )
    with pytest.raises(RuntimeError):
        oss.write_credentials(args, {"access_key_id": "key-value", "access_key_secret": "secret-value"})


def test_wait(tmp_path):
    file = tmp_path / "credential"
    assert oss.wait(file, 0) == 1
    file.write_text("data")
    assert oss.wait(file, 0) == 0
    assert oss.wait(tmp_path, 0) == 1


def test_probe(monkeypatch, capsys):
    for name in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTPS_PROXY", "http://secret-proxy.invalid")
    monkeypatch.setattr(oss.socket, "getaddrinfo", lambda *a, **kw: [(None, None, None, None, ("127.0.0.1", 443))])
    class Connection:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
    monkeypatch.setattr(oss.socket, "create_connection", lambda *a, **kw: Connection())
    class Opener:
        def open(self, url, timeout):
            import io
            raise urllib.error.HTTPError(url, 403, "denied", {}, io.BytesIO(b"<Code>AccessDenied</Code>"))
    monkeypatch.setattr(oss.urllib.request, "build_opener", lambda *a: Opener())
    assert oss.probe("bucket", "region", 1) == 0
    output = capsys.readouterr().out
    lines = [json.loads(line) for line in output.splitlines()]
    assert lines[0] == {"proxy_env": ["HTTPS_PROXY"]}
    assert len(lines) == 5 and all(line["reachable"] for line in lines[1:])
    assert "secret-proxy" not in output
    monkeypatch.delenv("HTTPS_PROXY")
    monkeypatch.setenv("NO_PROXY", "example.invalid")
    assert oss.probe("bucket", "region", 1) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines[0] == {"proxy_env": ["NO_PROXY"]}
    assert len(lines) == 3 and all(line["mode"] == "direct" for line in lines[1:])


@pytest.mark.parametrize("failure_stage", ["issue", "write"])
def test_initial_refresh_retry_and_failure_reset(monkeypatch, tmp_path, failure_stage):
    monkeypatch.setenv("LDMRL_OSS_ACCESS_KEY_ID", "example-ak")
    monkeypatch.setenv("LDMRL_OSS_ACCESS_KEY_SECRET", "example-secret")
    outcomes = iter([False, False, True, False, False, False])
    calls, delays = [], []
    def assume(args, source):
        calls.append("issue")
        if failure_stage == "issue" and not next(outcomes):
            raise OSError("temporary failure")
        return {"access_key_id": "temporary", "access_key_secret": "temporary-secret"}
    original_write = oss.write_credentials
    def write(args, payload):
        if failure_stage == "write" and not next(outcomes):
            raise OSError("temporary failure")
        original_write(args, payload)
    monkeypatch.setattr(oss, "assume_role", assume)
    monkeypatch.setattr(oss, "write_credentials", write)
    monkeypatch.setattr(oss.time, "sleep", delays.append)
    assert oss.main(["issue", "--role-arn", "example-role", "--no-policy", "--out", str(tmp_path / "creds"),
                     "--refresh-every", "1200"]) == 1
    assert len(calls) == 6
    assert delays == [60, 60, 1200, 60, 60]
    assert json.loads((tmp_path / "creds").read_text())["access_key_id"] == "temporary"


def test_sigterm_during_transfer_removes_local_credentials(monkeypatch, tmp_path):
    import os
    import signal

    monkeypatch.setenv("LDMRL_OSS_ACCESS_KEY_ID", "example-ak")
    monkeypatch.setenv("LDMRL_OSS_ACCESS_KEY_SECRET", "example-secret")
    monkeypatch.setattr(oss.tempfile, "tempdir", str(tmp_path))
    files = []
    previous = signal.getsignal(signal.SIGTERM)
    def run(command, **kwargs):
        path = Path(command[command.index("--source") + 1])
        files.append(path)
        assert path.exists() and path.stat().st_mode & 0o777 == 0o600
        os.kill(os.getpid(), signal.SIGTERM)
        pytest.fail("SIGTERM handler did not exit")
    monkeypatch.setattr(oss.subprocess, "run", run)
    with pytest.raises(SystemExit) as exc:
        oss.main(["issue", "--sandbox", "sandbox-id"])
    assert exc.value.code == 143
    assert files and not files[0].exists()
    assert signal.getsignal(signal.SIGTERM) == previous
