#!/usr/bin/env python3
"""Push built Docker images directly to an OCI/Harbor registry without OSS staging.

Credentials are read on the trusted host (from a mode-0600 JSON file containing
`registry`, `project`, `username`, and `password`, or via environment variables)
and streamed into `docker login --password-stdin` inside an ephemeral `/dev/shm`
(or `/tmp`) `DOCKER_CONFIG` directory that is removed on exit.
"""

import argparse
import base64
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

DB_SUITE_IMAGES = (
    "ldmrl-controller:v8",
    "ldmrl-db-agent:v1",
    "ldmrl-scorer-pysci-core:v3",
    "ldmrl-scorer-phys-heavy:v3",
    "ldmrl-scorer-pysci-core:v2",
    "ldmrl-scorer-phys-heavy:v2",
    "ldmrl-scorer-ubuntu-sim:v2",
    "ldmrl-scorer-dafoam:v2",
    "ldmrl-scorer-pysci-core:v1",
    "ldmrl-scorer-phys-heavy:v1",
    "ldmrl-scorer-ubuntu-sim:v1",
    "ldmrl-scorer-openfoam:v1",
    "ldmrl-scorer-openmkm:v1",
)

WORKER_PY = r'''
import json
import os
import re
import select
import shutil
import subprocess
import sys
import tempfile
import time

for key in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
    os.environ.pop(key, None)

req = json.loads(sys.stdin.read())
registry = req["registry"].strip().rstrip("/")
project = req["project"].strip().strip("/")
username = req["username"]
password = req["password"]
images = req["images"]
retries = max(1, int(req.get("retries", 3)))

base_tmp = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
cfg_dir = tempfile.mkdtemp(prefix="ldmrl-dkcfg-", dir=base_tmp)
os.chmod(cfg_dir, 0o700)

try:
    login = subprocess.run(
        ["docker", "--config", cfg_dir, "login", registry, "-u", username, "--password-stdin"],
        input=password,
        text=True,
        capture_output=True,
        check=False,
    )
    if login.returncode != 0:
        print(f"LOGIN_FAILED rc={login.returncode} err={login.stderr.strip()}", file=sys.stderr, flush=True)
        sys.exit(login.returncode)
    print(f"LOGIN_OK registry={registry} project={project} cfg_tmp={base_tmp or '/tmp'}", flush=True)

    pushed = []
    for local_tag in images:
        insp = subprocess.run(
            ["docker", "image", "inspect", "-f", "{{.Id}} {{.Size}}", local_tag],
            text=True,
            capture_output=True,
            check=False,
        )
        if insp.returncode != 0:
            raise RuntimeError(f"missing local image {local_tag}: {insp.stderr.strip()}")
        img_id, size_s = insp.stdout.strip().split()
        remote_tag = f"{registry}/{project}/{local_tag}" if project else f"{registry}/{local_tag}"
        subprocess.run(["docker", "tag", local_tag, remote_tag], check=True)

        last_err = ""
        t0 = time.monotonic()
        for attempt in range(1, retries + 1):
            t_try = time.monotonic()
            proc = subprocess.Popen(
                ["docker", "--config", cfg_dir, "push", remote_tag],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            tail_lines = []
            digest = ""
            pushed_layers = 0
            cached_layers = 0
            last_hb = time.monotonic()
            fd = proc.stdout.fileno()
            while True:
                ready, _, _ = select.select([fd], [], [], 30.0)
                if ready:
                    line = proc.stdout.readline()
                    if not line:
                        break
                    text = line.strip()
                    if not text:
                        continue
                    tail_lines.append(text)
                    if len(tail_lines) > 20:
                        tail_lines.pop(0)
                    match = re.search(r"digest:\s*(sha256:[0-9a-f]{64})", text)
                    if match:
                        digest = match.group(1)
                    if text.endswith(": Pushed"):
                        pushed_layers += 1
                    elif text.endswith(": Layer already exists") or "Mounted from" in text:
                        cached_layers += 1
                now = time.monotonic()
                if now - last_hb >= 60.0:
                    print(
                        f"HEARTBEAT {local_tag} attempt={attempt} elapsed={now - t_try:.0f}s "
                        f"pushed_layers={pushed_layers} cached_layers={cached_layers}",
                        flush=True,
                    )
                    last_hb = now
            rc = proc.wait()
            dt = time.monotonic() - t_try
            if rc == 0:
                print(
                    f"PUSH_OK {remote_tag} id={img_id[:19]} uncomp={int(size_s)} "
                    f"digest={digest} pushed={pushed_layers} cached={cached_layers} "
                    f"attempt={attempt} dt={dt:.1f}s",
                    flush=True,
                )
                pushed.append({
                    "local_tag": local_tag,
                    "remote_tag": remote_tag,
                    "image_id": img_id,
                    "uncompressed_bytes": int(size_s),
                    "digest": digest,
                    "pushed_layers": pushed_layers,
                    "cached_layers": cached_layers,
                    "elapsed_s": round(time.monotonic() - t0, 1),
                })
                break
            last_err = " | ".join(tail_lines[-5:])[-400:]
            print(
                f"PUSH_RETRY {remote_tag} attempt={attempt}/{retries} rc={rc} dt={dt:.1f}s err={last_err}",
                file=sys.stderr,
                flush=True,
            )
            if attempt < retries:
                time.sleep(5 * attempt)
        else:
            raise RuntimeError(f"failed pushing {remote_tag} after {retries} attempts: {last_err}")

    print("PUSH_SUMMARY_JSON:" + json.dumps(pushed), flush=True)
finally:
    subprocess.run(
        ["docker", "--config", cfg_dir, "logout", registry],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    shutil.rmtree(cfg_dir, ignore_errors=True)
'''


def _load_credentials(args: argparse.Namespace) -> dict[str, str]:
    data: dict[str, str] = {}
    if args.config is not None:
        cfg_path = args.config.expanduser()
        if not cfg_path.is_file():
            raise SystemExit(f"registry config file not found: {cfg_path}")
        mode = cfg_path.stat().st_mode & 0o077
        if mode:
            raise SystemExit(f"refusing group/world-readable registry config ({oct(cfg_path.stat().st_mode & 0o777)}): {cfg_path}")
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    creds = {
        "registry": args.registry or data.get("registry") or os.environ.get("LDMRL_REGISTRY", ""),
        "project": args.project if args.project is not None else data.get("project", os.environ.get("LDMRL_REGISTRY_PROJECT", "")),
        "username": args.username or data.get("username") or os.environ.get("LDMRL_REGISTRY_USER", ""),
        "password": data.get("password") or os.environ.get("LDMRL_REGISTRY_PASSWORD", ""),
    }
    missing = [key for key in ("registry", "username", "password") if not creds[key]]
    if missing:
        raise SystemExit(f"missing registry credential fields: {', '.join(missing)}")
    return creds


def _build_remote_argv(remote_name: str | None, remote_python: str, worker_cmd: str) -> list[str]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import remote_run

    _, target = remote_run.resolve_target(remote_name) if remote_name else remote_run.resolve_target()
    relays, inner = remote_run.resolve_ssh_connection(target)
    chosen = next(
        (r for r in relays if remote_run.run_ssh(r, inner, "true", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0),
        None,
    )
    if chosen is None:
        raise SystemExit("no reachable SSH relay for remote Docker host")
    argv = remote_run.build_ssh_argv(chosen, inner, f"{shlex.quote(remote_python)} -u -c {shlex.quote(worker_cmd)}")
    if argv and argv[0] == "ssh":
        argv = [argv[0], "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=20", *argv[1:]]
    return argv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Mode-0600 JSON file with registry/project/username/password")
    parser.add_argument("--registry", help="Registry hostname (overrides config/LDMRL_REGISTRY)")
    parser.add_argument("--project", help="Harbor project/namespace (overrides config/LDMRL_REGISTRY_PROJECT)")
    parser.add_argument("--username", help="Registry username (overrides config/LDMRL_REGISTRY_USER)")
    parser.add_argument("--images", help="Comma-separated local Docker tags (default: 11 db-suite-v1 images)")
    parser.add_argument("--retries", type=int, default=3, help="Push retries per image (default: 3)")
    parser.add_argument("--local", action="store_true", help="Push from the current host's Docker daemon instead of SSH remote")
    parser.add_argument("--remote", help="Optional remote target name for remote_run.py")
    parser.add_argument("--remote-python", default="python3", help="Python interpreter on the remote Docker host (default: python3)")
    parser.add_argument("--save-summary", type=Path, help="Optional JSON path to write pushed digests and timings")
    args = parser.parse_args()

    creds = _load_credentials(args)
    images = [item.strip() for item in args.images.split(",") if item.strip()] if args.images else list(DB_SUITE_IMAGES)
    if not images:
        raise SystemExit("no images specified")

    payload = json.dumps({**creds, "images": images, "retries": args.retries}).encode("utf-8")
    b64 = base64.b64encode(WORKER_PY.encode("utf-8")).decode("ascii")
    worker_cmd = f"import base64; exec(base64.b64decode({b64!r}))"
    argv = [sys.executable, "-u", "-c", worker_cmd] if args.local else _build_remote_argv(args.remote, args.remote_python, worker_cmd)

    proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    proc.stdin.write(payload)
    proc.stdin.close()

    summary = None
    for raw in proc.stdout:
        line = raw.decode("utf-8", errors="replace")
        print(line, end="", flush=True)
        if line.startswith("PUSH_SUMMARY_JSON:"):
            summary = json.loads(line[len("PUSH_SUMMARY_JSON:"):])
    err = proc.stderr.read().decode("utf-8", errors="replace")
    if err:
        print(err, end="", file=sys.stderr, flush=True)
    rc = proc.wait()
    if rc == 0 and summary is not None and args.save_summary is not None:
        args.save_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.exit(rc)


if __name__ == "__main__":
    main()
