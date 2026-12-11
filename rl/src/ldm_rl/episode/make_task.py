"""Build a Harbor task from a public snapshot and a versioned agent profile."""

import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import quote

import yaml

from ldm_rl.profile import PROFILE_DIR, load_profile, render_first_message

_TEMPLATES = Path(__file__).parent / "templates"


def make_task(snapshot_dir, case, profile, out_dir, *, allowed_hosts=()):
    """Create or reuse a task; ``case`` is a CaseConfig or equivalent mapping.

    ``profile`` is a profile directory. ``allowed_hosts`` contains hostnames or
    IPs, without scheme or port, for the proxy reachable by the task container.
    The snapshot metadata supplies the case, source run, and round identity.
    """
    snapshot_dir, profile, out_dir = map(Path, (snapshot_dir, profile, out_dir))
    if not isinstance(case, Mapping):
        case = vars(case)
    meta = json.loads((snapshot_dir / "meta.json").read_text())
    state = json.loads((snapshot_dir / "visible/state.json").read_text())
    shared_profile = profile.resolve() == PROFILE_DIR.resolve()
    config = load_profile() if shared_profile else yaml.safe_load((profile / "profile.yaml").read_text())
    snapshot_id = f"{meta['case_id']}/{meta['source_run']}/r{meta['round']}"
    hosts_key = quote(json.dumps(sorted(set(allowed_hosts)), separators=(",", ":")), safe="")
    task_dir = out_dir / snapshot_id / config["version"] / str(case["version"]) / hosts_key
    if task_dir.exists():
        return task_dir

    task_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{task_dir.name}.tmp-", dir=task_dir.parent))
    try:
        stage_dir.chmod(0o755)
        env_dir = stage_dir / "environment"
        env_dir.mkdir(parents=True)
        shutil.copytree(snapshot_dir / "visible", env_dir / "inputs")
        (env_dir / "docker-compose.yaml").write_text(
            "services:\n  main:\n    volumes:\n      - ./inputs:/workspace/inputs:ro\n"
        )
        shutil.copyfile(profile / config["agents_md"], env_dir / "AGENTS.md")
        (env_dir / "ldm-resources").mkdir(parents=True, exist_ok=True)
        for index, name in enumerate(config["skills"]):
            shutil.copytree(profile / "skills" / name, env_dir / "ldm-resources" / "skills" / str(index) / name)
        agent_dir = env_dir / "ldm-agent"
        shutil.copytree(profile / "ext", agent_dir, ignore=shutil.ignore_patterns("*.test.ts"))
        shutil.copyfile(profile / config["runtime_md"], agent_dir / "runtime.md")
        settings = json.loads((profile / "settings.json").read_text())
        settings["compaction"] = config["compaction"]
        (agent_dir / "settings.json").write_text(json.dumps(settings) + "\n")
        candidate = case["candidate"]
        (agent_dir / "contract.json").write_text(json.dumps({
            "n": candidate["submit_max"], "suffixes": candidate["suffixes"], "max_bytes": candidate["max_bytes"]
        }, indent=2) + "\n")
        instruction_text = (snapshot_dir / "visible/task.md").read_text()
        fields = {
            "t": state["round"], "R": state["rounds_total"], "B": state["remaining_evaluations"],
            "direction": state["direction"], "metric": state["metric"], "n": candidate["submit_max"],
        }
        if shared_profile:
            instruction = render_first_message(instruction_text, **fields)
        else:
            instruction = (profile / config["first_message"]).read_text().format(instruction=instruction_text, **fields)
        (stage_dir / "instruction.md").write_text(instruction)
        (env_dir / "Dockerfile").write_text((_TEMPLATES / "Dockerfile").read_text().format(
            agent_image=case["images"]["agent"], nudge_max=config["nudge"]["max"]
        ))
        (stage_dir / "task.toml").write_text(
            'schema_version = "1.4"\n\n[metadata]\n'
            f'snapshot_id = {json.dumps(snapshot_id)}\n'
            f'case_version = {json.dumps(str(case["version"]))}\n'
            f'profile_version = {json.dumps(config["version"])}\n\n'
            '[environment]\nworkdir = "/workspace"\nnetwork_mode = "allowlist"\n'
            f'allowed_hosts = {json.dumps(list(allowed_hosts))}\n'
            'cpus = 4\nmemory_mb = 8192\ngpus = 0\n\n[agent]\n'
            f'timeout_sec = {config["limits"]["wall_time_sec"]}\n\n[verifier]\ntimeout_sec = 60\n'
        )
        (stage_dir / "tests").mkdir()
        shutil.copyfile(_TEMPLATES / "test.sh", stage_dir / "tests/test.sh")
        try:
            os.rename(stage_dir, task_dir)
        except OSError:
            if task_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
                return task_dir
            raise
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    return task_dir
