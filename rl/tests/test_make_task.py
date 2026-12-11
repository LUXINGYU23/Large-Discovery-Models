import json
import tomllib
from types import SimpleNamespace

import yaml

from ldm_rl.episode.make_task import make_task
from ldm_rl.profile import PROFILE_DIR


def test_snapshots_are_separate_and_public_only(tmp_path):
    profile = tmp_path / "profile"
    profile.mkdir()
    config = {
        "version": "v1", "agents_md": "AGENTS.md", "runtime_md": "runtime.md",
        "first_message": "first_message.md", "skills": ["experimental-design"],
        "limits": {"wall_time_sec": 1800}, "nudge": {"max": 2},
        "compaction": {"enabled": True, "reserveTokens": 1234, "keepRecentTokens": 456},
    }
    (profile / "profile.yaml").write_text(yaml.safe_dump(config))
    (profile / "AGENTS.md").write_text("agent")
    (profile / "runtime.md").write_text("runtime")
    (profile / "settings.json").write_text('{"retry": {"enabled": false}}')
    (profile / "first_message.md").write_text("{instruction} Round {t} of {R}, budget {B}: {direction} {metric} {n}")
    (profile / "skills/experimental-design").mkdir(parents=True)
    (profile / "skills/experimental-design/SKILL.md").write_text("skill")
    (profile / "ext").mkdir()
    (profile / "ext/submit_candidates.ts").write_text("extension")
    (profile / "ext/structure_check.ts").write_text("checker")
    case = {"version": "1", "images": {"agent": "example:1"}, "candidate": {
        "submit_max": 4, "suffixes": [".json"], "max_bytes": 42,
    }}
    tasks = []
    for number in (0, 1):
        snapshot = tmp_path / f"snapshots/case/run/r{number}"
        (snapshot / "visible").mkdir(parents=True)
        (snapshot / "private").mkdir()
        (snapshot / "private/secret.txt").write_text("secret")
        (snapshot / "meta.json").write_text(json.dumps({
            "case_id": "case", "source_run": "run", "round": number,
        }))
        (snapshot / "visible/task.md").write_text("Task")
        (snapshot / "visible/state.json").write_text(json.dumps({
            "round": number, "rounds_total": 20, "remaining_evaluations": 10 - number,
            "metric": "score", "direction": "maximize",
        }))
        tasks.append(make_task(snapshot, case, profile, tmp_path / "tasks", allowed_hosts=["proxy"]))
        assert make_task(snapshot, case, profile, tmp_path / "tasks", allowed_hosts=["proxy"]) == tasks[-1]
    assert tasks[0] != tasks[1]
    for number, task in enumerate(tasks):
        assert f"Round {number} of 20" in (task / "instruction.md").read_text()
        assert json.loads((task / "environment/inputs/state.json").read_text())["round"] == number
        compose = yaml.safe_load((task / "environment/docker-compose.yaml").read_text())
        assert compose["services"]["main"]["volumes"] == ["./inputs:/workspace/inputs:ro"]
        assert not list(task.rglob("private"))
        assert "secret" not in str(list(task.rglob("*")))
        assert json.loads((task / "environment/ldm-agent/contract.json").read_text()) == {
            "n": 4, "suffixes": [".json"], "max_bytes": 42,
        }
        assert json.loads((task / "environment/ldm-agent/settings.json").read_text())["compaction"] == config["compaction"]
        task_config = tomllib.loads((task / "task.toml").read_text())
        assert task_config["environment"]["allowed_hosts"] == ["proxy"]
        assert "docker_image" not in task_config["environment"]
        assert task_config["agent"]["timeout_sec"] == 1800
        assert (task / "environment/ldm-agent/structure_check.ts").exists()
    new_case = SimpleNamespace(**{**case, "version": "2"})
    changed = make_task(snapshot, new_case, profile, tmp_path / "tasks", allowed_hosts=["proxy"])
    assert changed != tasks[1]
    assert tomllib.loads((changed / "task.toml").read_text())["metadata"]["case_version"] == "2"
    other_proxy = make_task(snapshot, case, profile, tmp_path / "tasks", allowed_hosts=["other-proxy"])
    assert other_proxy != tasks[1]
    assert tomllib.loads((other_proxy / "task.toml").read_text())["environment"]["allowed_hosts"] == ["other-proxy"]


def test_shared_profile_version_and_instructions_in_task(tmp_path):
    snapshot = tmp_path / "snapshot"
    (snapshot / "visible").mkdir(parents=True)
    (snapshot / "meta.json").write_text(json.dumps({"case_id": "case", "source_run": "run", "round": 0}))
    (snapshot / "visible/task.md").write_text("Task")
    (snapshot / "visible/state.json").write_text(json.dumps({
        "round": 0, "rounds_total": 2, "remaining_evaluations": 4,
        "metric": "score", "direction": "minimize",
    }))
    case = {"version": "1", "images": {"agent": "example:1"}, "candidate": {
        "submit_max": 4, "suffixes": [".json"], "max_bytes": 42,
    }}
    task = make_task(snapshot, case, PROFILE_DIR, tmp_path / "tasks")
    assert "v1.2" in task.parts
    assert tomllib.loads((task / "task.toml").read_text())["metadata"]["profile_version"] == "v1.2"
    assert (task / "environment/AGENTS.md").read_text() == (PROFILE_DIR / "AGENTS.md").read_text()
    assert "private evaluator inputs, hidden labels, benchmark answers or credentials" in (
        task / "environment/AGENTS.md").read_text()


def test_make_task_failed_build_does_not_publish_partial_dir(tmp_path, monkeypatch):
    import shutil

    snapshot = tmp_path / "snapshot"
    (snapshot / "visible").mkdir(parents=True)
    (snapshot / "meta.json").write_text(json.dumps({"case_id": "case", "source_run": "run", "round": 0}))
    (snapshot / "visible/task.md").write_text("Task")
    (snapshot / "visible/state.json").write_text(json.dumps({
        "round": 0, "rounds_total": 2, "remaining_evaluations": 4,
        "metric": "score", "direction": "minimize",
    }))
    case = {"version": "1", "images": {"agent": "example:1"}, "candidate": {
        "submit_max": 4, "suffixes": [".json"], "max_bytes": 42,
    }}

    real_copytree = shutil.copytree
    failed_once = {"done": False}

    def flaky_copytree(src, dst, *args, **kwargs):
        if not failed_once["done"]:
            failed_once["done"] = True
            raise OSError("simulated I/O error copying visible inputs")
        return real_copytree(src, dst, *args, **kwargs)

    monkeypatch.setattr(shutil, "copytree", flaky_copytree)
    tasks_root = tmp_path / "tasks"
    try:
        make_task(snapshot, case, PROFILE_DIR, tasks_root)
    except OSError:
        pass
    else:
        raise AssertionError("expected initial make_task build to raise OSError")

    # No partial task directory or leftover staging directory should exist.
    assert not list(tasks_root.rglob("task.toml"))
    assert not list(tasks_root.rglob("*.tmp-*"))

    # Retrying with identical arguments builds and publishes the complete task directory.
    task = make_task(snapshot, case, PROFILE_DIR, tasks_root)
    assert (task / "task.toml").is_file()
    assert (task / "environment/inputs/task.md").read_text() == "Task"
    assert (task / "tests/test.sh").is_file()


def test_make_task_empty_skills_creates_empty_ldm_resources_dir(tmp_path):
    profile = tmp_path / "profile"
    profile.mkdir()
    config = {
        "version": "v1", "agents_md": "AGENTS.md", "runtime_md": "runtime.md",
        "first_message": "first_message.md", "skills": [],
        "limits": {"wall_time_sec": 1800}, "nudge": {"max": 2},
        "compaction": {"enabled": True, "reserveTokens": 1234, "keepRecentTokens": 456},
    }
    (profile / "profile.yaml").write_text(yaml.safe_dump(config))
    (profile / "AGENTS.md").write_text("agent")
    (profile / "runtime.md").write_text("runtime")
    (profile / "settings.json").write_text('{"retry": {"enabled": false}}')
    (profile / "first_message.md").write_text("{instruction} {t}/{R} {B} {direction} {metric} {n}")
    (profile / "ext").mkdir()
    (profile / "ext/submit_candidates.ts").write_text("extension")

    snapshot = tmp_path / "snapshot"
    (snapshot / "visible").mkdir(parents=True)
    (snapshot / "meta.json").write_text(json.dumps({"case_id": "case", "source_run": "run", "round": 0}))
    (snapshot / "visible/task.md").write_text("Task")
    (snapshot / "visible/state.json").write_text(json.dumps({
        "round": 0, "rounds_total": 2, "remaining_evaluations": 4,
        "metric": "score", "direction": "minimize",
    }))
    case = {"version": "1", "images": {"agent": "example:1"}, "candidate": {
        "submit_max": 4, "suffixes": [".json"], "max_bytes": 42,
    }}

    task = make_task(snapshot, case, profile, tmp_path / "tasks")
    resources = task / "environment/ldm-resources"
    assert resources.is_dir()
    assert list(resources.iterdir()) == []
