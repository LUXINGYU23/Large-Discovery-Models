import json
from types import SimpleNamespace

from ldm_rl.cli import collect_rewards
from ldm_rl.index import SqliteQueue, Task
from ldm_rl.scheduler.loop import Scheduler


def test_collect_rewards_rebuilds_from_group_files(tmp_path):
    rows = [{"episode_id": "episode-a", "type": "qei_single", "value": 1},
            {"episode_id": "episode-b", "type": "measured_attribution", "value": 2}]
    for name, row in zip(("a", "b"), rows, strict=True):
        path = tmp_path / "groups" / "run" / "snapshot" / name / "rewards.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(row) + "\n")
    output = tmp_path / "rewards" / "run.jsonl"
    output.parent.mkdir()
    output.write_text('{"stale": true}\n')
    assert collect_rewards(tmp_path, "run")["rows"] == 2
    assert [json.loads(line) for line in output.read_text().splitlines()] == rows
    assert collect_rewards(tmp_path, "run")["rows"] == 2
    assert len(output.read_text().splitlines()) == 2


def test_retry_is_deterministic_and_only_for_infrastructure(tmp_path):
    queue = SqliteQueue(tmp_path / "queue.sqlite")
    failures = ["provider_error", "throttled", "prompt_too_long"]
    for index, failure in enumerate(failures):
        task = Task(f"episode:run/s/g/p{index}-a0", "episode", "run", "p",
                    {"spec": {"attempt": 0}}, state="done",
                    result={"status": "infra_failure", "failure": failure})
        queue.put([task])
    backend = SimpleNamespace(slots=lambda: {"episode": 2, "campaign": 0, "close": 0})
    context = SimpleNamespace(deploy={"scheduler": {"retry_backoff_sec": 30}}, providers={})
    scheduler = Scheduler(queue, backend, context, lambda: {"providers": {"p": {"cooldown_until": 10**12}}})
    scheduler.retry_completed("run")
    scheduler.retry_completed("run")
    retries = [task for task in queue.list("run") if task.attempt == 1]
    assert {task.task_id for task in retries} == {"episode:run/s/g/p0-a1", "episode:run/s/g/p1-a1"}
    assert all(task.payload["spec"]["attempt"] == 1 for task in retries)
    assert next(task for task in retries if "/p1-" in task.task_id).not_before >= 10**12
