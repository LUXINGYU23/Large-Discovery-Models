"""Build a Harbor task from a public snapshot and a versioned agent profile."""

import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import quote

import yaml

from ldm_rl._util import read_json, write_json
from ldm_rl.profile import PROFILE_DIR, load_profile, render_first_message

_TEMPLATES = Path(__file__).parent / "templates"

def make_task(snapshot_dir, case, profile, out_dir, *, allowed_hosts=()):
    snapshot_dir, profile, out_dir = map(Path, (snapshot_dir, profile, out_dir))
    case, shared = (case if isinstance(case, Mapping) else vars(case)), profile.resolve() == PROFILE_DIR.resolve()
    meta, state = read_json(snapshot_dir / "meta.json"), read_json(snapshot_dir / "visible/state.json")
    cfg = load_profile() if shared else yaml.safe_load((profile / "profile.yaml").read_text())
    snap_id = f"{meta['case_id']}/{meta['source_run']}/r{meta['round']}"
    if (task_dir := out_dir / snap_id / cfg["version"] / str(case["version"]) / quote(json.dumps(sorted(set(allowed_hosts)), separators=(",", ":")), safe="")).exists():
        return task_dir
    (env_dir := task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir()
    shutil.copytree(snapshot_dir / "visible", env_dir / "inputs")
    shutil.copytree(profile / "ext", agent_dir := env_dir / "ldm-agent", ignore=shutil.ignore_patterns("*.test.ts"))
    for i, name in enumerate(cfg["skills"]):
        shutil.copytree(profile / "skills" / name, env_dir / "ldm-resources/skills" / str(i) / name)
    for src, dst in ((profile / cfg["agents_md"], env_dir / "AGENTS.md"), (profile / cfg["runtime_md"], agent_dir / "runtime.md"), (_TEMPLATES / "test.sh", task_dir / "tests/test.sh")):
        shutil.copyfile(src, dst)
    (env_dir / "docker-compose.yaml").write_text("services:\n  main:\n    volumes:\n      - ./inputs:/workspace/inputs:ro\n")
    write_json(agent_dir / "settings.json", {**read_json(profile / "settings.json"), "compaction": cfg["compaction"]}, indent=None)
    cand = case["candidate"]
    write_json(agent_dir / "contract.json", {"n": cand["submit_max"], "suffixes": cand["suffixes"], "max_bytes": cand["max_bytes"]})
    text, fields = (snapshot_dir / "visible/task.md").read_text(), {"t": state["round"], "R": state["rounds_total"], "B": state["remaining_evaluations"], "direction": state["direction"], "metric": state["metric"], "n": cand["submit_max"]}
    (task_dir / "instruction.md").write_text(render_first_message(text, **fields) if shared else (profile / cfg["first_message"]).read_text().format(instruction=text, **fields))
    (env_dir / "Dockerfile").write_text((_TEMPLATES / "Dockerfile").read_text().format(agent_image=case["images"]["agent"], nudge_max=cfg["nudge"]["max"]))
    (task_dir / "task.toml").write_text(
        f'schema_version = "1.4"\n\n[metadata]\nsnapshot_id = {json.dumps(snap_id)}\ncase_version = {json.dumps(str(case["version"]))}\n'
        f'profile_version = {json.dumps(cfg["version"])}\n\n[environment]\nworkdir = "/workspace"\nnetwork_mode = "allowlist"\n'
        f'allowed_hosts = {json.dumps(list(allowed_hosts))}\ncpus = 4\nmemory_mb = 8192\ngpus = 0\n\n[agent]\ntimeout_sec = {cfg["limits"]["wall_time_sec"]}\n\n[verifier]\ntimeout_sec = 60\n')
    return task_dir
