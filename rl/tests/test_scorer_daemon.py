"""Unit and Docker integration tests for ldm_rl.sandbox.scorer_daemon."""

import ast
import base64
import hashlib
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from ldm_rl.sandbox import scorer_daemon
from ldm_rl.sandbox.base import SandboxSpec
from ldm_rl.sandbox.docker import DockerSandbox

DAEMON_PATH = Path(scorer_daemon.__file__).resolve()


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _signed_request(
    base_url: str,
    secret: str,
    method: str,
    path: str,
    payload=None,
    *,
    headers: dict[str, str] | None = None,
    raw_body: bytes | None = None,
    sign: bool = True,
    timestamp=None,
    nonce=None,
    timeout: float = 20.0,
) -> tuple[int, dict]:
    if raw_body is not None:
        body = raw_body
    elif payload is not None:
        body = json.dumps(payload).encode("utf-8")
    else:
        body = b""

    req_headers: dict[str, str] = {}
    if payload is not None or raw_body is not None:
        req_headers["Content-Type"] = "application/json"
    if sign:
        req_headers.update(
            scorer_daemon.sign_request(
                secret, method, path, body, timestamp=timestamp, nonce=nonce
            )
        )
    if headers:
        req_headers.update(headers)

    req = urllib.request.Request(
        base_url + path,
        data=body if method in ("POST", "PUT") else None,
        headers=req_headers,
        method=method,
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read()
            return resp.status, json.loads(raw.decode("utf-8")) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        return exc.code, json.loads(raw.decode("utf-8")) if raw else {}


@pytest.fixture
def daemon_server(tmp_path):
    secret = "test-secret-" + "a" * 48
    job_root = tmp_path / "jobs"
    tmp_watch = tmp_path / "tmp_watch"
    tmp_watch.mkdir()
    server = scorer_daemon.create_server(
        "127.0.0.1",
        0,
        secret.encode("utf-8"),
        job_root=str(job_root),
        tmp_watch_dir=str(tmp_watch),
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield {
            "url": f"http://127.0.0.1:{port}",
            "secret": secret,
            "job_root": job_root,
            "tmp_watch": tmp_watch,
            "server": server,
        }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_python36_syntax_stdlib_only_and_no_preexec_fn():
    source = DAEMON_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(DAEMON_PATH), feature_version=(3, 6))

    assert "from __future__ import annotations" not in source
    assert "capture_output=" not in source
    assert "text=" not in source
    assert "http.server.ThreadingHTTPServer" not in source
    assert "preexec_fn" not in source

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr != "ThreadingHTTPServer"
        elif isinstance(node, ast.ImportFrom):
            assert all(alias.name != "ThreadingHTTPServer" for alias in node.names)

    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= sys.stdlib_module_names


def test_remap_command_and_mounts_covered_by_argv():
    db87_cmd = [
        "python3",
        "/opt/bench/ldm_grade.py",
        "--task",
        "D304",
        "/input/candidate.json",
        "/output/report.json",
    ]
    db87_mounts = [
        {"target": "/input/candidate.json", "readonly": True, "is_dir": False, "files": {"": ""}},
        {"target": "/output", "readonly": False, "is_dir": True, "files": {}},
    ]
    assert scorer_daemon.mounts_covered_by_argv(db87_cmd, db87_mounts) is True
    assert scorer_daemon.remap_command(
        db87_cmd,
        {
            "/input/candidate.json": "/tmp/ldm-jobs/j1/in/m0/candidate.json",
            "/output": "/tmp/ldm-jobs/j1/out/m1",
        },
    ) == [
        "python3",
        "/opt/bench/ldm_grade.py",
        "--task",
        "D304",
        "/tmp/ldm-jobs/j1/in/m0/candidate.json",
        "/tmp/ldm-jobs/j1/out/m1/report.json",
    ]

    d609_cmd = ["python3", "/opt/bench/ldm_grade.py", "/input/candidate.json", "/output/report.json"]
    d609_tuple_mounts = [
        (Path("/host/in/candidate.json"), "/input/candidate.json", True),
        (Path("/host/out"), "/output", False),
    ]
    assert scorer_daemon.mounts_covered_by_argv(d609_cmd, d609_tuple_mounts) is True
    assert scorer_daemon.remap_command(d609_cmd, d609_tuple_mounts) == [
        "python3",
        "/opt/bench/ldm_grade.py",
        "/host/in/candidate.json",
        "/host/out/report.json",
    ]

    # Legacy dev_d085 shell wrapper embedding /results/report.json must be rejected.
    d085_shell = [
        "sh",
        "-c",
        "python3 /opt/bench/evaluate.py /input/candidate.json > /results/report.json",
    ]
    d085_mounts = [
        {"target": "/input/candidate.json", "readonly": True},
        {"target": "/results", "readonly": False},
    ]
    assert scorer_daemon.mounts_covered_by_argv(d085_shell, d085_mounts) is False

    # Hardcoded output path not appearing in argv must also be rejected.
    d085_no_out = ["python3", "/opt/bench/evaluate.py", "/input/candidate.json"]
    assert scorer_daemon.mounts_covered_by_argv(d085_no_out, d085_mounts) is False

    # Sibling prefix non-matches and traversal must not match or remap.
    sibling_cmd = ["python3", "/opt/bench/ldm_grade.py", "/input/candidate.json.bak", "/output2/report.json"]
    assert scorer_daemon.mounts_covered_by_argv(sibling_cmd, db87_mounts) is False
    assert scorer_daemon.remap_command(
        sibling_cmd, {"/input/candidate.json": "/a", "/output": "/b"}
    ) == sibling_cmd

    traversal_cmd = ["python3", "/opt/bench/ldm_grade.py", "/input/candidate.json", "/output/../etc/passwd"]
    assert scorer_daemon.mounts_covered_by_argv(traversal_cmd, db87_mounts) is False


def test_hmac_auth_replay_skew_and_body_limit(tmp_path):
    secret = "super-secret-hmac-key-256bit"
    job_root = tmp_path / "jobs"
    tmp_watch = tmp_path / "watch"
    tmp_watch.mkdir()
    server = scorer_daemon.create_server(
        "127.0.0.1",
        0,
        secret.encode("utf-8"),
        max_body_bytes=1024,
        job_root=str(job_root),
        tmp_watch_dir=str(tmp_watch),
    )
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        # Missing auth headers on /v1/health -> 401.
        status, body = _signed_request(base_url, secret, "GET", "/v1/health", sign=False)
        assert status == 401
        assert secret not in json.dumps(body)

        # Bad signature -> 401 without leaking secret or expected signature.
        bad_headers = scorer_daemon.sign_request(secret, "GET", "/v1/health", b"")
        bad_headers[scorer_daemon.HEADER_SIGNATURE] = "0" * 64
        status, body = _signed_request(
            base_url, secret, "GET", "/v1/health", sign=False, headers=bad_headers
        )
        assert status == 401
        assert secret not in json.dumps(body)

        # Wrong secret -> 401.
        status, _ = _signed_request(base_url, "wrong-secret", "GET", "/v1/health")
        assert status == 401

        # Skewed timestamps (> 60s past and future) -> 401.
        now = int(time.time())
        status, _ = _signed_request(base_url, secret, "GET", "/v1/health", timestamp=now - 120)
        assert status == 401
        status, _ = _signed_request(base_url, secret, "GET", "/v1/health", timestamp=now + 120)
        assert status == 401

        # Valid request succeeds, exact replay of same nonce fails with 401.
        replay_headers = scorer_daemon.sign_request(
            secret, "GET", "/v1/health", b"", timestamp=now, nonce="fixed-nonce-1"
        )
        status1, health = _signed_request(
            base_url, secret, "GET", "/v1/health", sign=False, headers=replay_headers
        )
        assert status1 == 200
        assert health["ok"] is True
        assert isinstance(health["capabilities"]["shm_mb"], int)
        assert isinstance(health["capabilities"]["tmp_exec"], bool)

        status2, _ = _signed_request(
            base_url, secret, "GET", "/v1/health", sign=False, headers=replay_headers
        )
        assert status2 == 401

        # Body larger than max_body_bytes -> 413.
        oversized = b"x" * 2048
        status, body = _signed_request(base_url, secret, "POST", "/v1/jobs", raw_body=oversized)
        assert status == 413
        assert body["error"] == "payload_too_large"

        # Daemon remains healthy after rejecting oversized payload.
        status, health = _signed_request(base_url, secret, "GET", "/v1/health")
        assert status == 200 and health["ok"] is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_raw_report_parity_d609_details_and_d304_5mb_payload(daemon_server, tmp_path):
    url = daemon_server["url"]
    secret = daemon_server["secret"]

    # 1. D609-like grader writing raw report.json with private numeric details + binary artifact.
    grader = tmp_path / "mock_d609_grade.py"
    grader.write_text(
        "import json, os, sys\n"
        "cand_path, report_path = sys.argv[1], sys.argv[2]\n"
        "cand = json.loads(open(cand_path, 'rb').read().decode('utf-8'))\n"
        "raw_report = json.dumps({\n"
        "    'status': 'succeeded',\n"
        "    'metrics': {'objective': -3.25},\n"
        "    'details': {\n"
        "        'feasible': True,\n"
        "        'dG_mdm2_kcal': -12.5,\n"
        "        'dG_mdmx_kcal': -3.25,\n"
        "        'dG_minimax_kcal': -3.25,\n"
        "        'elapsed_s': 4.2,\n"
        "        'peptide': cand['peptide_11'],\n"
        "        'omp': os.environ.get('OMP_NUM_THREADS'),\n"
        "    },\n"
        "}, separators=(',', ':')).encode('utf-8') + b'\\n'\n"
        "with open(report_path, 'wb') as f:\n"
        "    f.write(raw_report)\n"
        "bin_path = os.path.join(os.path.dirname(report_path), 'raw.bin')\n"
        "with open(bin_path, 'wb') as f:\n"
        "    f.write(b'\\x00\\xff\\x10\\xfe')\n",
        encoding="utf-8",
    )

    cand_bytes = json.dumps({"peptide_11": "AAADDDKKKAA"}).encode("utf-8")
    status, resp = _signed_request(
        url,
        secret,
        "POST",
        "/v1/jobs",
        payload={
            "job_id": "d609-job-1",
            "command": [sys.executable, str(grader), "/input/candidate.json", "/output/report.json"],
            "env": {"OMP_NUM_THREADS": "1"},
            "timeout_sec": 30.0,
            "drop_uid_gid": False,
            "mounts": [
                {
                    "target": "/input/candidate.json",
                    "readonly": True,
                    "is_dir": False,
                    "files": {"": _b64(cand_bytes)},
                },
                {"target": "/output", "readonly": False, "is_dir": True, "files": {}},
            ],
        },
    )
    assert status == 202 and resp["state"] == "running"

    status, polled = _signed_request(
        url, secret, "POST", "/v1/jobs/poll", payload={"job_ids": ["d609-job-1"], "wait_sec": 10.0}
    )
    assert status == 200
    job = polled["jobs"]["d609-job-1"]
    assert job["state"] == "done"
    assert job["exit_code"] == 0
    assert job["timed_out"] is False
    assert job["dirty"] is False

    report_raw = base64.b64decode(job["output_files"]["/output"]["report.json"])
    assert report_raw.endswith(b"\n")
    report = json.loads(report_raw.decode("utf-8"))
    assert report["details"] == {
        "feasible": True,
        "dG_mdm2_kcal": -12.5,
        "dG_mdmx_kcal": -3.25,
        "dG_minimax_kcal": -3.25,
        "elapsed_s": 4.2,
        "peptide": "AAADDDKKKAA",
        "omp": "1",
    }
    assert base64.b64decode(job["output_files"]["/output"]["raw.bin"]) == b"\x00\xff\x10\xfe"

    # 2. D304-sized 5 MB candidate payload (~6.67 MB base64) round-trip over HTTP/1.1 keep-alive.
    big_grader = tmp_path / "mock_d304_grade.py"
    big_grader.write_text(
        "import hashlib, json, sys\n"
        "raw = open(sys.argv[1], 'rb').read()\n"
        "out = {'status': 'succeeded', 'size': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}\n"
        "open(sys.argv[2], 'w', encoding='utf-8').write(json.dumps(out))\n",
        encoding="utf-8",
    )
    five_mb_payload = json.dumps({"blob": "Z" * (5 * 1024 * 1024)}).encode("utf-8")
    expected_sha = hashlib.sha256(five_mb_payload).hexdigest()

    host, port_str = url.replace("http://", "").split(":")
    conn = http.client.HTTPConnection(host, int(port_str), timeout=30)
    try:
        submit_body = json.dumps({
            "job_id": "d304-5mb",
            "command": [sys.executable, str(big_grader), "/input/candidate.json", "/output/report.json"],
            "env": {},
            "timeout_sec": 30.0,
            "drop_uid_gid": False,
            "mounts": [
                {
                    "target": "/input/candidate.json",
                    "readonly": True,
                    "is_dir": False,
                    "files": {"": _b64(five_mb_payload)},
                },
                {"target": "/output", "readonly": False, "is_dir": True, "files": {}},
            ],
        }).encode("utf-8")
        hdrs = {"Content-Type": "application/json", **scorer_daemon.sign_request(secret, "POST", "/v1/jobs", submit_body)}
        conn.request("POST", "/v1/jobs", body=submit_body, headers=hdrs)
        r1 = conn.getresponse()
        assert r1.status == 202
        r1.read()

        # Reuse the exact same HTTP/1.1 keep-alive connection for poll.
        poll_body = json.dumps({"job_ids": ["d304-5mb"], "wait_sec": 10.0}).encode("utf-8")
        hdrs2 = {"Content-Type": "application/json", **scorer_daemon.sign_request(secret, "POST", "/v1/jobs/poll", poll_body)}
        conn.request("POST", "/v1/jobs/poll", body=poll_body, headers=hdrs2)
        r2 = conn.getresponse()
        assert r2.status == 200
        polled2 = json.loads(r2.read().decode("utf-8"))
        job2 = polled2["jobs"]["d304-5mb"]
        assert job2["state"] == "done" and job2["exit_code"] == 0
        rep2 = json.loads(base64.b64decode(job2["output_files"]["/output"]["report.json"]).decode("utf-8"))
        assert rep2["size"] == len(five_mb_payload)
        assert rep2["sha256"] == expected_sha
    finally:
        conn.close()


def test_exclusivity_idempotency_long_poll_delete_and_drain(daemon_server, tmp_path):
    url = daemon_server["url"]
    secret = daemon_server["secret"]
    counter_file = tmp_path / "runs.txt"
    gate_file = tmp_path / "release.flag"

    script = tmp_path / "gated.py"
    script.write_text(
        "import os, sys, time\n"
        f"with open({str(counter_file)!r}, 'a', encoding='utf-8') as f: f.write('1\\n')\n"
        f"while not os.path.exists({str(gate_file)!r}): time.sleep(0.02)\n"
        "open(sys.argv[1], 'w', encoding='utf-8').write('ok')\n",
        encoding="utf-8",
    )

    job_payload = {
        "job_id": "exclusive-1",
        "command": [sys.executable, str(script), "/output/done.txt"],
        "env": {},
        "timeout_sec": 10.0,
        "drop_uid_gid": False,
        "mounts": [{"target": "/output", "readonly": False, "is_dir": True, "files": {}}],
    }

    status, resp = _signed_request(url, secret, "POST", "/v1/jobs", payload=job_payload)
    assert status == 202 and resp == {"job_id": "exclusive-1", "state": "running"}

    # Idempotent re-submit of same job_id returns 202 without starting a second process.
    status, resp = _signed_request(url, secret, "POST", "/v1/jobs", payload=job_payload)
    assert status == 202 and resp["job_id"] == "exclusive-1"

    # Competing job_id while busy gets 429 busy_or_draining.
    other = dict(job_payload, job_id="exclusive-2")
    status, resp = _signed_request(url, secret, "POST", "/v1/jobs", payload=other)
    assert status == 429 and resp["error"] == "busy_or_draining"

    # Cannot delete a running job (409).
    status, _ = _signed_request(url, secret, "DELETE", "/v1/jobs/exclusive-1")
    assert status == 409

    # Health shows busy=True.
    status, health = _signed_request(url, secret, "GET", "/v1/health")
    assert status == 200 and health["busy"] is True and health["jobs_total"] == 1

    # Start long poll (wait_sec=15), release job after 0.2s, verify prompt wakeup.
    poll_out = {}

    def _do_poll():
        t0 = time.monotonic()
        st, body = _signed_request(
            url, secret, "POST", "/v1/jobs/poll", payload={"job_ids": ["exclusive-1"], "wait_sec": 15.0}
        )
        poll_out["status"] = st
        poll_out["body"] = body
        poll_out["elapsed"] = time.monotonic() - t0

    t = threading.Thread(target=_do_poll)
    t.start()
    time.sleep(0.2)
    gate_file.write_text("go", encoding="utf-8")
    t.join(timeout=5)

    assert poll_out["status"] == 200
    assert poll_out["elapsed"] < 3.0
    assert poll_out["body"]["jobs"]["exclusive-1"]["state"] == "done"
    assert counter_file.read_text(encoding="utf-8").splitlines() == ["1"]

    # Idempotent re-submit after completion returns 202 done.
    status, resp = _signed_request(url, secret, "POST", "/v1/jobs", payload=job_payload)
    assert status == 202 and resp == {"job_id": "exclusive-1", "state": "done"}

    # Delete terminal job -> 200 deleted=True, subsequent poll -> not_found.
    status, resp = _signed_request(url, secret, "DELETE", "/v1/jobs/exclusive-1")
    assert status == 200 and resp == {"deleted": True}

    status, polled = _signed_request(
        url, secret, "POST", "/v1/jobs/poll", payload={"job_ids": ["exclusive-1"], "wait_sec": 5.0}
    )
    assert status == 200 and polled["jobs"]["exclusive-1"]["state"] == "not_found"

    # Drain rejects new submissions with 429.
    status, resp = _signed_request(url, secret, "POST", "/v1/drain")
    assert status == 200 and resp["draining"] is True
    status, health = _signed_request(url, secret, "GET", "/v1/health")
    assert status == 200 and health["draining"] is True
    status, resp = _signed_request(url, secret, "POST", "/v1/jobs", payload=other)
    assert status == 429 and resp["error"] == "busy_or_draining"


def test_timeout_killpg_no_orphan_and_dirty_flag(daemon_server, tmp_path):
    url = daemon_server["url"]
    secret = daemon_server["secret"]
    tmp_watch = daemon_server["tmp_watch"]
    job_root = daemon_server["job_root"]
    pid_file = tmp_path / "grandchild.pid"
    leftover_file = tmp_watch / "db87-leftover-file"

    # Spawns a background grandchild in the same process group and leaves a file in tmp_watch.
    script = tmp_path / "hang_with_child.py"
    script.write_text(
        "import subprocess, sys, time\n"
        f"open({str(leftover_file)!r}, 'w', encoding='utf-8').write('dirty')\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(pid_file)!r}, 'w', encoding='utf-8').write(str(child.pid))\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )

    status, _ = _signed_request(
        url,
        secret,
        "POST",
        "/v1/jobs",
        payload={
            "job_id": "timeout-dirty-1",
            "command": [sys.executable, str(script)],
            "env": {},
            "timeout_sec": 0.5,
            "drop_uid_gid": False,
            "mounts": [],
        },
    )
    assert status == 202

    status, polled = _signed_request(
        url, secret, "POST", "/v1/jobs/poll", payload={"job_ids": ["timeout-dirty-1"], "wait_sec": 10.0}
    )
    assert status == 200
    job = polled["jobs"]["timeout-dirty-1"]
    assert job["state"] == "timeout"
    assert job["timed_out"] is True
    assert job["exit_code"] is None
    assert job["dirty"] is True

    # Job directory cleaned up.
    assert not (job_root / "timeout-dirty-1").exists()

    # Grandchild process must have been killed via process group SIGKILL.
    assert pid_file.is_file()
    gpid = int(pid_file.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            os.kill(gpid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        pytest.fail(f"orphan grandchild pid {gpid} survived timeout killpg")

    # Health shows dirty=True and new jobs are rejected with 429.
    status, health = _signed_request(url, secret, "GET", "/v1/health")
    assert status == 200 and health["dirty"] is True and health["busy"] is False

    status, resp = _signed_request(
        url,
        secret,
        "POST",
        "/v1/jobs",
        payload={
            "job_id": "after-dirty",
            "command": [sys.executable, "-c", "pass"],
            "env": {},
            "timeout_sec": 5.0,
            "drop_uid_gid": False,
            "mounts": [],
        },
    )
    assert status == 429 and resp["error"] == "busy_or_draining"


def test_cancel_kills_process_group_and_keeps_clean_worker_usable(daemon_server, tmp_path):
    url = daemon_server["url"]
    secret = daemon_server["secret"]
    pid_file = tmp_path / "cancel_child.pid"

    script = tmp_path / "cancel_target.py"
    script.write_text(
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(pid_file)!r}, 'w', encoding='utf-8').write(str(child.pid))\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )

    status, _ = _signed_request(
        url,
        secret,
        "POST",
        "/v1/jobs",
        payload={
            "job_id": "cancel-1",
            "command": [sys.executable, str(script)],
            "env": {},
            "timeout_sec": 30.0,
            "drop_uid_gid": False,
            "mounts": [],
        },
    )
    assert status == 202

    deadline = time.monotonic() + 5.0
    while not pid_file.is_file() or not pid_file.read_text(encoding="utf-8").strip():
        assert time.monotonic() < deadline
        time.sleep(0.02)
    gpid = int(pid_file.read_text(encoding="utf-8").strip())

    status, resp = _signed_request(url, secret, "POST", "/v1/jobs/cancel-1/cancel")
    assert status == 200 and resp["cancelled"] is True and resp["state"] == "error"

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            os.kill(gpid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        pytest.fail(f"orphan grandchild pid {gpid} survived cancel")

    # Worker had no /tmp leftovers so dirty remains False and next job succeeds.
    status, health = _signed_request(url, secret, "GET", "/v1/health")
    assert status == 200 and health["dirty"] is False and health["busy"] is False


def test_cli_entrypoint_startup_and_sigterm(tmp_path):
    secret_file = tmp_path / "daemon.secret"
    secret = "cli-secret-" + "b" * 32
    secret_file.write_text(secret + "\n", encoding="utf-8")
    secret_file.chmod(0o600)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    job_root = tmp_path / "cli-jobs"
    tmp_watch = tmp_path / "cli-watch"
    tmp_watch.mkdir()

    proc = subprocess.Popen(
        [
            sys.executable,
            str(DAEMON_PATH),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--secret-file",
            str(secret_file),
            "--job-root",
            str(job_root),
            "--tmp-watch-dir",
            str(tmp_watch),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                status, health = _signed_request(base_url, secret, "GET", "/v1/health", timeout=1.0)
                if status == 200:
                    assert health["ok"] is True
                    break
            except Exception:
                time.sleep(0.05)
        else:
            pytest.fail("scorer_daemon CLI failed to become ready")
    finally:
        proc.terminate()
        proc.wait(timeout=5)
    assert proc.returncode == 0


def _pick_docker_python_image() -> str | None:
    if shutil.which("docker") is None:
        return None
    info = subprocess.run(["docker", "info"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if info.returncode != 0:
        return None
    preferred = [
        "ldmrl-dev-agent:d085",
        "ldmrl-db87-agent:v1",
        "ldmrl-scorer-pysci-core:v1",
        "ldmrl-d609-scorer:v1",
        "ldmrl-controller:v4",
    ]
    for image in preferred:
        chk = subprocess.run(
            ["docker", "image", "inspect", image],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if chk.returncode == 0:
            return image
    listed = subprocess.run(
        ["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    for line in listed.stdout.decode(errors="replace").splitlines():
        img = line.strip()
        if not img or "<none>" in img:
            continue
        chk = subprocess.run(
            ["docker", "run", "--rm", "--entrypoint", "python3", img, "--version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if chk.returncode == 0:
            return img
    return None


def test_exec_command_privilege_drop_setpriv_and_python_fallback(monkeypatch):
    remapped = ["python3", "/opt/bench/ldm_grade.py", "/tmp/a", "/tmp/b"]

    # Non-root: no wrapper even when drop_uid_gid=True.
    monkeypatch.setattr(scorer_daemon.os, "geteuid", lambda: 1000)
    assert scorer_daemon._build_exec_command(remapped, True) == remapped

    # Root + drop_uid_gid=False: no wrapper.
    monkeypatch.setattr(scorer_daemon.os, "geteuid", lambda: 0)
    assert scorer_daemon._build_exec_command(remapped, False) == remapped

    # Root + setpriv available: uses setpriv exec drop.
    monkeypatch.setattr(scorer_daemon.shutil, "which", lambda name: "/usr/bin/setpriv")
    assert scorer_daemon._build_exec_command(remapped, True) == [
        "/usr/bin/setpriv",
        "--reuid=65534",
        "--regid=65534",
        "--clear-groups",
        *remapped,
    ]

    # Root + setpriv missing: falls back to python3 -c execvp drop.
    monkeypatch.setattr(scorer_daemon.shutil, "which", lambda name: None)
    cmd = scorer_daemon._build_exec_command(remapped, True)
    assert cmd[:2] == [sys.executable, "-c"]
    assert "os.setgroups([])" in cmd[2]
    assert "os.setgid(65534)" in cmd[2]
    assert "os.setuid(65534)" in cmd[2]
    assert "os.execvp" in cmd[2]
    assert cmd[3:] == remapped


def test_dir_mounts_nonzero_exit_output_and_path_traversal_rejection(daemon_server, tmp_path):
    url = daemon_server["url"]
    secret = daemon_server["secret"]

    # Path traversal in mount files must be rejected with 400 before starting a job.
    status, resp = _signed_request(
        url,
        secret,
        "POST",
        "/v1/jobs",
        payload={
            "job_id": "bad-traversal",
            "command": [sys.executable, "-c", "pass"],
            "env": {},
            "timeout_sec": 5.0,
            "drop_uid_gid": False,
            "mounts": [
                {
                    "target": "/input",
                    "readonly": True,
                    "is_dir": True,
                    "files": {"../escape.txt": _b64(b"nope")},
                }
            ],
        },
    )
    assert status == 400

    # Directory readonly mount + initial writable file + non-zero exit still returns output.
    script = tmp_path / "dir_reader.py"
    script.write_text(
        "import os, sys\n"
        "in_dir, out_dir = sys.argv[1], sys.argv[2]\n"
        "a = open(os.path.join(in_dir, 'nested/a.txt'), 'rb').read()\n"
        "seed = open(os.path.join(out_dir, 'seed.txt'), 'rb').read()\n"
        "open(os.path.join(out_dir, 'report.json'), 'wb').write(a + b'+' + seed)\n"
        "sys.exit(2)\n",
        encoding="utf-8",
    )
    status, _ = _signed_request(
        url,
        secret,
        "POST",
        "/v1/jobs",
        payload={
            "job_id": "dir-nonzero",
            "command": [sys.executable, str(script), "/input", "/output"],
            "env": {},
            "timeout_sec": 10.0,
            "drop_uid_gid": False,
            "mounts": [
                {
                    "target": "/input",
                    "readonly": True,
                    "is_dir": True,
                    "files": {"nested/a.txt": _b64(b"alpha")},
                },
                {
                    "target": "/output",
                    "readonly": False,
                    "is_dir": True,
                    "files": {"seed.txt": _b64(b"beta")},
                },
            ],
        },
    )
    assert status == 202

    status, polled = _signed_request(
        url, secret, "POST", "/v1/jobs/poll", payload={"job_ids": ["dir-nonzero"], "wait_sec": 10.0}
    )
    assert status == 200
    job = polled["jobs"]["dir-nonzero"]
    assert job["state"] == "done" and job["exit_code"] == 2
    assert base64.b64decode(job["output_files"]["/output"]["report.json"]) == b"alpha+beta"


def test_docker_real_uid_65534_drop_and_capabilities(tmp_path):
    image = _pick_docker_python_image()
    if image is None:
        pytest.skip("no local Docker daemon or python3 image available")

    secret = "docker-secret-" + "c" * 48
    secret_local = tmp_path / "daemon.secret"
    secret_local.write_text(secret + "\n", encoding="utf-8")

    provider = DockerSandbox(network="bridge")
    sid = provider.create(SandboxSpec(image=image, cpu=2, memory="2Gi"))
    try:
        provider.write(sid, "/ldm/daemon.secret", secret_local)
        provider.write(sid, "/ldm/scorer_daemon.py", DAEMON_PATH)
        setup = provider.exec(
            sid,
            "chown 0:0 /ldm/daemon.secret && chmod 0600 /ldm/daemon.secret && "
            "chmod 0755 /ldm/scorer_daemon.py && "
            "nohup python3 /ldm/scorer_daemon.py --host 0.0.0.0 --port 18080 "
            "--secret-file /ldm/daemon.secret >/ldm/daemon.log 2>&1 </dev/null &",
            timeout_sec=15,
        )
        assert setup.exit_code == 0, setup.stderr.decode(errors="replace")

        base_url = provider.expose(sid, 18080)

        # Wait for daemon readiness.
        deadline = time.monotonic() + 10.0
        health = None
        while time.monotonic() < deadline:
            try:
                status, data = _signed_request(base_url, secret, "GET", "/v1/health", timeout=2.0)
                if status == 200:
                    health = data
                    break
            except Exception:
                time.sleep(0.1)
        assert health is not None, "daemon in Docker container did not become healthy"
        assert health["ok"] is True
        assert health["dirty"] is False
        assert health["capabilities"]["shm_mb"] > 0
        assert health["capabilities"]["tmp_exec"] is True

        # Unauthenticated health probe must still fail with 401.
        status, _ = _signed_request(base_url, secret, "GET", "/v1/health", sign=False)
        assert status == 401

        # Run job with drop_uid_gid=True in root container: must run as 65534:65534,
        # have cleared supplementary groups, fail to read 0600 /ldm/daemon.secret,
        # and read /input/candidate.json + write /output/report.json.
        probe_code = (
            "import json, os, sys\n"
            "cand = json.loads(open(sys.argv[1], 'r', encoding='utf-8').read())\n"
            "secret_ok = True\n"
            "try:\n"
            "    open('/ldm/daemon.secret', 'rb').read()\n"
            "except PermissionError:\n"
            "    secret_ok = False\n"
            "out = {\n"
            "    'uid': os.getuid(),\n"
            "    'gid': os.getgid(),\n"
            "    'groups': os.getgroups(),\n"
            "    'secret_readable': secret_ok,\n"
            "    'candidate': cand,\n"
            "    'tmpdir': os.environ.get('TMPDIR', ''),\n"
            "}\n"
            "open(sys.argv[2], 'w', encoding='utf-8').write(json.dumps(out))\n"
        )
        cand_bytes = json.dumps({"x": 42}).encode("utf-8")
        status, resp = _signed_request(
            base_url,
            secret,
            "POST",
            "/v1/jobs",
            payload={
                "job_id": "docker-uid-check",
                "command": ["python3", "-c", probe_code, "/input/candidate.json", "/output/report.json"],
                "env": {"OMP_NUM_THREADS": "1"},
                "timeout_sec": 20.0,
                "drop_uid_gid": True,
                "mounts": [
                    {
                        "target": "/input/candidate.json",
                        "readonly": True,
                        "is_dir": False,
                        "files": {"": _b64(cand_bytes)},
                    },
                    {"target": "/output", "readonly": False, "is_dir": True, "files": {}},
                ],
            },
        )
        assert status == 202 and resp["state"] == "running"

        status, polled = _signed_request(
            base_url, secret, "POST", "/v1/jobs/poll", payload={"job_ids": ["docker-uid-check"], "wait_sec": 15.0}
        )
        assert status == 200
        job = polled["jobs"]["docker-uid-check"]
        assert job["state"] == "done" and job["exit_code"] == 0 and job["dirty"] is False
        report = json.loads(base64.b64decode(job["output_files"]["/output"]["report.json"]).decode("utf-8"))
        assert report["uid"] == 65534
        assert report["gid"] == 65534
        assert report["groups"] == []
        assert report["secret_readable"] is False
        assert report["candidate"] == {"x": 42}
        assert report["tmpdir"].startswith("/tmp/ldm-jobs/docker-uid-check/tmp")

        # Verify timeout inside Docker leaving a /tmp/db87-leftover marks dirty=True.
        dirty_code = (
            "import time; "
            "open('/tmp/db87-leftover', 'w').write('x'); "
            "time.sleep(30)"
        )
        status, _ = _signed_request(
            base_url,
            secret,
            "POST",
            "/v1/jobs",
            payload={
                "job_id": "docker-dirty-timeout",
                "command": ["python3", "-c", dirty_code],
                "env": {},
                "timeout_sec": 0.5,
                "drop_uid_gid": True,
                "mounts": [],
            },
        )
        assert status == 202

        status, polled = _signed_request(
            base_url,
            secret,
            "POST",
            "/v1/jobs/poll",
            payload={"job_ids": ["docker-dirty-timeout"], "wait_sec": 10.0},
        )
        assert status == 200
        tjob = polled["jobs"]["docker-dirty-timeout"]
        assert tjob["state"] == "timeout" and tjob["timed_out"] is True and tjob["dirty"] is True

        status, health = _signed_request(base_url, secret, "GET", "/v1/health")
        assert status == 200 and health["dirty"] is True
    finally:
        provider.kill(sid)

    check = subprocess.run(
        ["docker", "ps", "-q", "--no-trunc", "--filter", f"id={sid}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    assert not check.stdout.strip()
