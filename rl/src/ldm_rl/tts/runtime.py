"""Teacher Pi sidecar runtime and isolated model relay."""

import json
import selectors
import socket
import socketserver
import subprocess
import tempfile
import threading
from contextlib import ExitStack
from pathlib import Path
from urllib.parse import urlsplit

from ldm_tts.harness import HarnessClient, HarnessLimits, HarnessProfile
from ldm_tts.harness.container import pi_sidecar_command
from ldm_tts.harness.pi import PiHarnessConfig
from ldm_tts.harness.pi_guest import load_pi_guest_runtime
from ldm_tts.harness.protocol import directory_sha256, file_sha256

from ldm_rl.profile import PROFILE_DIR
from ldm_rl.providers.config import pi_models_entry

_ENTRY = """\
const net = require('node:net');
const {pathToFileURL} = require('node:url');
const {resolve} = require('node:path');
const server = net.createServer({allowHalfOpen: true}, client => {
  const upstream = net.createConnection({path: '/run/ldm-inference.sock', allowHalfOpen: true});
  client.on('error', () => upstream.destroy());
  upstream.on('error', () => client.destroy());
  client.pipe(upstream).pipe(client);
});
server.listen(Number(process.env.LDM_RELAY_PORT), '127.0.0.1', async () => {
  server.unref();
  await import(pathToFileURL(resolve('dist/main.js')).href);
});
"""


class _Connection(socketserver.BaseRequestHandler):
    def handle(self):
        try:
            with socket.create_connection(self.server.target, timeout=30) as upstream, selectors.DefaultSelector() as streams:
                streams.register(self.request, selectors.EVENT_READ, upstream)
                streams.register(upstream, selectors.EVENT_READ, self.request)
                while streams.get_map():
                    for key, _ in streams.select(timeout=600):
                        data = key.fileobj.recv(65536)
                        if data:
                            key.data.sendall(data)
                        else:
                            streams.unregister(key.fileobj)
                            key.data.shutdown(socket.SHUT_WR)
        except OSError:
            return


class _Relay(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    request_queue_size = 32


class TeacherPi:
    """Construct sidecar clients using one read-only profile and guest image."""

    def __init__(
        self, case, profile, endpoint, run_dir, *, provider, model, sidecar_image,
        guest_dir, guest_cache, task_id="discovery_suite", seed=0, cpus=4, guest_memory_mb=8192,
        sidecar_cpu_overhead=1, sidecar_memory_overhead_mb=1024,
    ):
        self.case = case
        self.profile = profile
        self.endpoint = endpoint
        self.run_dir = Path(run_dir).resolve()
        self.provider, self.model = provider, model
        self.sidecar_image = sidecar_image
        self.guest_dir = Path(guest_dir).resolve()
        self.guest_cache = Path(guest_cache).resolve()
        self.seed = seed
        self.sidecar_resources = {
            "cpus": case.campaign["leaves"] * cpus + sidecar_cpu_overhead,
            "memory_mb": case.campaign["leaves"] * guest_memory_mb + sidecar_memory_overhead_mb,
            "cpu_overhead": sidecar_cpu_overhead, "memory_overhead_mb": sidecar_memory_overhead_mb,
        }
        self.stack = ExitStack()
        self.url = urlsplit(endpoint.base_url)
        self.port = self.url.port or (443 if self.url.scheme == "https" else 80)
        self.relay_url = self.url._replace(netloc=f"127.0.0.1:{self.port}").geturl()
        self.task_id = task_id
        self.guest = load_pi_guest_runtime(self.task_id, self.guest_dir)
        self.alignment = {
            "builtinTools": ["read", "bash", "edit", "write"],
            "appendSystemPrompt": (PROFILE_DIR / profile["runtime_md"]).read_text().rstrip("\n"),
            "agentsGuestPath": "/workspace/AGENTS.md",
            "promptCwd": "/workspace",
            "shell": ["/bin/bash", "-c"],
            "guestResources": {"cpus": cpus, "memoryMb": guest_memory_mb},
            "guestEnv": json.loads((self.guest_dir / "env.json").read_text()),
            "readOnlyMounts": {"/workspace/inputs": "/inputs"},
            "budgetMessage": False,
            "nativeHistory": True,
            "contextWindow": model.context_window,
            "gateway": True,
            "compaction": json.loads((PROFILE_DIR / "settings.json").read_text())["compaction"],
            "maxContinuations": profile["nudge"]["max"],
            "continuationText": "No submission has been accepted. Address any validation errors, "
            "use the available tools as needed, and call submit_candidates with the complete result.",
        }

    def __enter__(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        temporary = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="tts-relay-")))
        self.socket_path = temporary / "relay.sock"
        self.entry_path = temporary / "pi-entry.cjs"
        self.entry_path.write_text(_ENTRY)
        relay = self.stack.enter_context(_Relay(str(self.socket_path), _Connection))
        relay.target = (self.url.hostname, self.port)
        self.socket_path.chmod(0o600)
        thread = threading.Thread(target=relay.serve_forever, daemon=True)
        thread.start()
        self.stack.callback(thread.join)
        self.stack.callback(relay.shutdown)
        return self

    def __exit__(self, *exc):
        try:
            self.cleanup()
        finally:
            self.stack.__exit__(*exc)
        return False

    def cleanup(self):
        ids = subprocess.run(
            ["docker", "ps", "-aq", "--filter", f"label=ldm.science.run={self.run_dir}"],
            capture_output=True, text=True, check=True,
        ).stdout.split()
        if ids:
            subprocess.run(["docker", "rm", "-f", *ids], check=True, stdout=subprocess.DEVNULL)

    def profiles(self, agents_file=None, *, ids=None):
        agents = Path(agents_file) if agents_file else PROFILE_DIR / self.profile["agents_md"]
        container_agents = Path("/main-agents.md") if agents_file else Path("/resources") / agents.name
        skills = self.profile["skills"]
        return tuple(
            HarnessProfile(
                profile_id=identity, agents_path=container_agents,
                agents_sha256=file_sha256(agents),
                skill_dirs=tuple(Path("/resources/skills") / name for name in skills),
                skill_dir_sha256=tuple(directory_sha256(PROFILE_DIR / "skills" / name) for name in skills),
            )
            for identity in (ids or tuple(f"research_{i:02d}" for i in range(1, 5)))
        )

    def client(self, root, inputs, profiles, contract, *, fork_sources=None, agents_file=None):
        root, inputs = Path(root).resolve(), Path(inputs).resolve()
        root.mkdir(parents=True, exist_ok=True)
        cache = self.run_dir / "pi-runtime"
        cache.mkdir(parents=True, exist_ok=True)
        mounts = [
            (PROFILE_DIR, "/resources", True), (inputs, "/inputs", True),
            (self.socket_path, "/run/ldm-inference.sock", True),
            (self.entry_path, "/pi-entry.cjs", True),
            (self.guest_cache / "images", "/runtime-home/.cache/gondolin/images", True),
            (self.guest_cache / "task-builds", "/runtime-home/.cache/gondolin/task-builds", True),
        ]
        if agents_file:
            mounts.append((Path(agents_file), "/main-agents.md", True))
        command = pi_sidecar_command(root, self.sidecar_image, cache_root=cache, mounts=mounts,
                                     environment={"LDM_RELAY_PORT": str(self.port)})
        command[2:2] = [
            "--pull=never", "--network=none",
            "--sysctl", "net.ipv4.ip_unprivileged_port_start=0", "--entrypoint=node",
            "--label", f"ldm.science.run={self.run_dir}", f"--cpus={self.sidecar_resources['cpus']}",
            f"--memory={self.sidecar_resources['memory_mb']}m",
        ]
        command.append("/pi-entry.cjs")
        wall = self.profile["limits"]["wall_time_sec"]
        alignment = {**self.alignment, "continuationText": self.alignment["continuationText"].replace(
            "submit_candidates", contract.tool_name
        )}
        config = PiHarnessConfig(
            artifact_root=Path("/artifacts"), base_url=self.relay_url,
            model=self.endpoint.model, campaign_id=self.run_dir.name, task_id=self.task_id,
            case_id=self.case.case_id, seed=self.seed, profiles=tuple(profiles),
            submission_contract=contract, guest_runtime=self.guest, tool_extensions=(),
            mcp_servers=(), context7_enabled=False, thinking=self.model.thinking,
            api=self.provider.api, pi_model=pi_models_entry(self.model),
            fork_sources=fork_sources or {}, force_first_tool_call=False,
            limits=HarnessLimits(wall_time_seconds=wall, tool_call_budgets={}), alignment=alignment,
        )
        return HarnessClient(command, api_key="unused", config=config,
                             response_timeout_seconds=wall + 300)
