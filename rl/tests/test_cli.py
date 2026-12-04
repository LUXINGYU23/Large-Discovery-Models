import importlib
import json
import threading
from dataclasses import asdict
from pathlib import Path

import pytest

from ldm_rl import cli
from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.episode.spec import EpisodeRecord, episode_dir

CASE = Path("src/ldm_rl/cases/dev_d085/case.yaml")


def test_index_excludes_insufficient_budget(tmp_path):
    snapshot = tmp_path / "snapshots/dev_d085/run/r19"
    snapshot.mkdir(parents=True)
    meta = {"case_id": "dev_d085", "round": 19, "gp_available": True, "remaining_evaluations": 1}
    (snapshot / "meta.json").write_text(json.dumps(meta))
    cli._index_snapshot(tmp_path, "dev_d085/run/r19", k=2)
    assert not (tmp_path / "snapshots/index.jsonl").exists()
    meta["remaining_evaluations"] = 2
    (snapshot / "meta.json").write_text(json.dumps(meta))
    cli._index_snapshot(tmp_path, "dev_d085/run/r19", k=2)
    assert len((tmp_path / "snapshots/index.jsonl").read_text().splitlines()) == 1


def test_episode_cli_resumes_each_stage(tmp_path, monkeypatch, capsys):
    created, evaluated = [], []
    scorer_barrier = threading.Barrier(2, timeout=10)

    def run_group(specs, case, profile, data_root, *, max_parallel):
        adapter = CaseAdapter(case)
        records = []
        for spec in specs:
            folder = episode_dir(data_root, spec)
            record_path = folder / "record.json"
            if not record_path.exists():
                created.append((spec.snapshot, spec.path_idx))
                value = 0.4 + 0.3 * spec.path_idx + (0.8 if spec.snapshot.endswith("r1") else 0)
                candidate = {"model_weights": [1, 1, 1], "model_share": value, "memory": 1,
                             "penetration": 1, "surface_share": 0, "mix": 1, "wind_power": 1,
                             "strat": 1, "mix_depth": 1, "weather": 0}
                canonical_id = adapter._candidate(candidate).canonical_key
                submission = folder / "raw/agent/submission"
                (submission / "files").mkdir(parents=True)
                (submission / "files/0.json").write_text(json.dumps(candidate))
                (submission / "submission.json").write_text(json.dumps([
                    {"relative_path": "candidate.json", "file": "files/0.json"}
                ]))
                record = EpisodeRecord(str(folder.relative_to(data_root)), "ok", None, ["candidate.json"],
                                       [{"canonical_id": canonical_id, "reason": None}], folder / "calls.jsonl",
                                       {}, {})
                data = asdict(record)
                data["calls"] = str(data["calls"])
                record_path.write_text(json.dumps(data))
                (folder / "spec.json").write_text(json.dumps(asdict(spec)))
            data = json.loads(record_path.read_text())
            data["calls"] = Path(data["calls"])
            records.append(EpisodeRecord(**data))
        return records

    def evaluate(self, path):
        scorer_barrier.wait()
        evaluated.append(path)
        public = {"status": "succeeded", "reason": None, "metrics": {"objective": 3 - len(evaluated) * 0.5}}
        return public, {**public, "error": "private scorer diagnostic"}

    monkeypatch.setattr(cli, "run_group", run_group)
    monkeypatch.setattr(CaseAdapter, "evaluate", evaluate)
    shared = ["--case", str(CASE), "--data-root", str(tmp_path), "--run-id", "run"]
    snapshot0 = "dev_d085/source/r0"
    snapshot1 = "dev_d085/run--g0/r1"
    sample0 = ["sample", *shared, "--snapshot", snapshot0, "--m", "2", "--endpoint", "http://proxy/v1"]
    assert cli.main(sample0) == cli.main(sample0) == 0
    assert len(created) == 2
    assert not (tmp_path / "snapshots/index.jsonl").exists()
    for kind in ("qei_single", "qei_marginal"):
        args = ["reward", *shared, "--snapshot", snapshot0, "--type", kind]
        assert cli.main(args) == cli.main(args) == 0
    with pytest.raises(ValueError, match="prior incumbent"):
        cli.main(["reward", *shared, "--snapshot", snapshot0, "--type", "measured"])
    close0 = ["close", *shared, "--snapshot", snapshot0]
    assert cli.main(close0) == cli.main(close0) == 0
    assert len(evaluated) == 2
    original_r1 = tmp_path / "snapshots/dev_d085/source/r1"
    original_r1.mkdir(parents=True)
    (original_r1 / "meta.json").write_text('{"source_run":"source"}')
    nxt = ["next-snapshot", *shared, "--from-snapshot", snapshot0]
    assert cli.main(nxt) == cli.main(nxt) == 0
    r1 = tmp_path / "snapshots" / snapshot1
    assert json.loads((r1 / "meta.json").read_text())["gp_available"] is True
    assert json.loads((r1 / "meta.json").read_text())["parent_snapshot_id"] == snapshot0
    assert json.loads((original_r1 / "meta.json").read_text()) == {"source_run": "source"}
    other_group = tmp_path / "groups/run" / snapshot0 / "g1"
    other_group.mkdir(parents=True)
    closed = json.loads((tmp_path / "groups/run" / snapshot0 / "g0/close.json").read_text())
    closed["group_id"] = "g1"
    (other_group / "close.json").write_text(json.dumps(closed))
    assert cli.main([*nxt, "--group-id", "g1"]) == 0
    assert (tmp_path / "snapshots/dev_d085/run--g1/r1/meta.json").is_file()
    assert "private scorer diagnostic" not in (r1 / "visible/history.json").read_text()
    assert "private scorer diagnostic" in (r1 / "private/receipts.jsonl").read_text()
    index = [json.loads(line) for line in (tmp_path / "snapshots/index.jsonl").read_text().splitlines()]
    assert len(index) == 2 and all(row["gp_available"] and row["round"] == 1 for row in index)
    sample1 = ["sample", *shared, "--snapshot", snapshot1, "--m", "2", "--endpoint", "http://proxy/v1"]
    assert cli.main(sample1) == cli.main(sample1) == 0
    missing = tmp_path / 'episodes/run' / snapshot1 / 'g0/p1-a0/record.json'
    saved = missing.read_text()
    missing.unlink()
    marginal = ['reward', *shared, '--snapshot', snapshot1, '--type', 'qei_marginal']
    assert cli.main(marginal) == 1
    cli.collect_rewards(tmp_path, 'run')
    rows = [json.loads(line) for line in (tmp_path / 'rewards/run.jsonl').read_text().splitlines()]
    assert [row['status'] for row in rows if row['snapshot_id'] == snapshot1] == ['pending']
    assert cli.main(['close', *shared, '--snapshot', snapshot1]) == 1
    assert not (tmp_path / 'groups/run' / snapshot1 / 'g0/close.json').exists()
    missing.write_text(saved)
    first = tmp_path / 'episodes/run' / snapshot1 / 'g0/p0-a0/record.json'
    first_saved = first.read_text()
    failed = json.loads(first_saved)
    failed.update(status='infra_failure', failure='env_error')
    first.write_text(json.dumps(failed))
    assert cli.main(['close', *shared, '--snapshot', snapshot1]) == 1
    assert not (tmp_path / 'groups/run' / snapshot1 / 'g0/close.json').exists()
    first.write_text(first_saved)
    for kind in ("qei_single", "qei_marginal"):
        args = ["reward", *shared, "--snapshot", snapshot1, "--type", kind, "--n-mc", "64"]
        assert cli.main(args) == cli.main(args) == 0
    measured = ["reward", *shared, "--snapshot", snapshot1, "--type", "measured"]
    assert cli.main(measured) == 1
    close1 = ["close", *shared, "--snapshot", snapshot1]
    assert cli.main(close1) == cli.main(close1) == 0
    assert len(evaluated) == 4
    assert cli.main(measured) == cli.main(measured) == 0
    cli.collect_rewards(tmp_path, "run")
    rows = [json.loads(line) for line in (tmp_path / "rewards/run.jsonl").read_text().splitlines()]
    assert len(rows) == 10
    assert all(row["status"] == "gp_unavailable" for row in rows if row["snapshot_id"] == snapshot0)
    assert all(row["value"] is not None for row in rows if row["snapshot_id"] == snapshot1)
    assert len({(row["snapshot_id"], row["episode_id"], row["type"]) for row in rows}) == len(rows)
    assert all(row['status'] != 'pending' for row in rows if row['snapshot_id'] == snapshot1)
    assert any(row['type'] == 'measured_attribution' and row['status'] == 'ok' for row in rows)
    # B29 exports raw TTS/checkpoint receipts, whose schema differs from visible history.
    legacy_receipt = {"round_idx": 0, "evaluation": {"error": "legacy private scorer diagnostic"}}
    (r1 / "private/receipts.jsonl").write_text(json.dumps(legacy_receipt) + "\n")
    next1 = ["next-snapshot", *shared, "--from-snapshot", snapshot1]
    assert cli.main(next1) == cli.main(next1) == 0
    r2 = tmp_path / "snapshots/dev_d085/run--g0/r2"
    assert len(json.loads((r2 / "visible/history.json").read_text())["observations"]) == 4
    assert "legacy private scorer diagnostic" not in (r2 / "visible/history.json").read_text()
    private_rows = [json.loads(line) for line in (r2 / "private/receipts.jsonl").read_text().splitlines()]
    assert len(private_rows) == 3 and private_rows[0] == legacy_receipt
    assert "private scorer diagnostic" not in capsys.readouterr().out


def test_pipeline_tts_resume_and_training(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    events = []

    def fake_campaign(case, profile, endpoint, run_dir, *, seed, resume):
        events.append(('campaign', resume, endpoint.base_url))
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / 'checkpoint.json').write_text(json.dumps({'state': {'next_round': case.campaign['rounds']}}))
        return SimpleNamespace(engine=SimpleNamespace(state=SimpleNamespace(next_round=case.campaign['rounds'])))

    def export(run_dir, out):
        events.append(('export', str(out)))
        index = tmp_path / 'snapshots/index.jsonl'
        index.parent.mkdir(parents=True, exist_ok=True)
        index.write_text(json.dumps({'case_id': 'dev_d085', 'snapshot_id': 'dev_d085/pipeline/r1'}) + '\n')

    monkeypatch.setattr(cli, 'run_tts_campaign', fake_campaign)
    monkeypatch.setattr(cli, 'export_tts_tree', lambda *args: events.append(('tree',)))
    monkeypatch.setattr(cli, 'export_snapshots', export)
    monkeypatch.setattr(cli, 'sample', lambda args, *rest: events.append(('sample', args.endpoint)) or [{'status': 'ok'}])
    monkeypatch.setattr(cli, 'close', lambda *args: events.append(('close',)) or {'status': 'complete'})
    monkeypatch.setattr(cli, 'reward', lambda args, *rest: events.append(('reward', args.type)))
    args = ['pipeline', '--cases', str(CASE), '--sampling', 'tts', '--teacher-endpoint', 'teacher',
            '--student-endpoint', 'student', '--data-root', str(tmp_path), '--reward', 'measured',
            '--gpus', '2,3']
    assert cli.main([*args, '--through-stage', 'reward']) == 0
    assert events == [('campaign', False, 'teacher'), ('tree',), ('export', str(tmp_path)),
                      ('sample', 'student'), ('close',), ('reward', 'measured')]
    events.clear()
    assert cli.main([*args, '--through-stage', 'reward']) == 0
    assert not any(event[0] == 'campaign' for event in events)
    events.clear()
    assert cli.main([*args, '--from-stage', 'reward', '--through-stage', 'reward']) == 0
    assert events == [('close',), ('reward', 'measured')]
    rewards = tmp_path / 'groups/pipeline/dev_d085/pipeline/r1/g0/rewards.jsonl'
    rewards.parent.mkdir(parents=True)
    rewards.write_text(''.join(json.dumps({'episode_id': str(i), 'snapshot_id': 'dev_d085/pipeline/r1',
                                           'group_id': 'g0', 'type': 'measured_attribution', 'status': 'ok'})
                               + '\n' for i in range(2)))
    events.clear()
    assert cli.main([*args, '--from-stage', 'reward', '--through-stage', 'reward']) == 0
    assert events == [('close',), ('reward', 'measured')]
    assert cli.main([*args, '--from-stage', 'train']) == 1
    assert '--train-cmd' in capsys.readouterr().err
    calls = []
    monkeypatch.setattr(cli.subprocess, 'run', lambda cmd, **kwargs: calls.append((cmd, kwargs))
                        or SimpleNamespace(returncode=0))
    monkeypatch.setattr(cli, '_episodes', lambda *a: ([{'episode_id': '0', 'status': 'ok'},
                                                       {'episode_id': '1', 'status': 'ok'}], {}, True))
    assert cli.main([*args, '--from-stage', 'train', '--train-cmd', 'train --configured']) == 0
    assert calls[0][0] == 'train --configured'
    assert calls[0][1]['env']['CUDA_VISIBLE_DEVICES'] == '2,3'


def test_campaign_resume_and_exports(tmp_path, monkeypatch):
    from types import SimpleNamespace

    run = tmp_path / 'run'
    run.mkdir()
    (run / 'checkpoint.json').write_text('{"state": {"next_round": 1}}')
    calls = []
    def campaign(case, profile, endpoint, run_dir, *, seed, resume):
        calls.append(resume)
        return SimpleNamespace(engine=SimpleNamespace(state=SimpleNamespace(next_round=case.campaign['rounds'])))
    monkeypatch.setattr(cli, 'run_tts_campaign', campaign)
    assert cli.main(['campaign', '--case', str(CASE), '--run-dir', str(run), '--endpoint', 'teacher', '--resume']) == 0
    assert calls == [True]
    monkeypatch.setattr(cli, 'export_tts_tree', lambda run_dir, out: calls.append(('tree', run_dir, out)))
    monkeypatch.setattr(cli, 'export_snapshots', lambda run_dir, out: calls.append(('snapshots', run_dir, out)))
    for name in ('export-tree', 'export-snapshots'):
        assert cli.main([name, '--run-dir', str(run), '--output', str(tmp_path / 'out')]) == 0
    assert [entry[0] for entry in calls[1:]] == ['tree', 'snapshots']


def test_pipeline_sequential_reuses_warmup_snapshot(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cli, 'sample', lambda args, *rest: calls.append(('sample', args.snapshot, args.endpoint))
                        or [{'status': 'policy_failure'}, {'status': 'ok'}])
    monkeypatch.setattr(cli, 'close', lambda *args: calls.append(('close',)) or {'status': 'complete'})
    monkeypatch.setattr(cli, 'reward', lambda *args: calls.append(('reward',)))

    def advance(args, *rest):
        calls.append(('advance',))
        index = tmp_path / 'snapshots/index.jsonl'
        index.parent.mkdir(parents=True, exist_ok=True)
        snapshot = 'dev_d085/pipeline--warmup/r1'
        index.write_text(json.dumps({'case_id': 'dev_d085', 'snapshot_id': snapshot}) + '\n')
        return {'snapshot_id': snapshot, 'meta': {'gp_available': True}}

    monkeypatch.setattr(cli, 'next_snapshot', advance)
    args = ['pipeline', '--cases', str(CASE), '--sampling', 'sequential', '--teacher-endpoint', 'teacher-proxy',
            '--student-endpoint', 'student-proxy', '--data-root', str(tmp_path), '--reward', 'qei_single',
            '--through-stage', 'reward']
    assert cli.main(args) == 0
    assert calls == [('sample', 'dev_d085/pipeline/r0', 'teacher-proxy'), ('close',), ('advance',),
                     ('sample', 'dev_d085/pipeline--warmup/r1', 'student-proxy'), ('reward',)]
    calls.clear()
    assert cli.main(args) == 0
    assert calls == [('sample', 'dev_d085/pipeline--warmup/r1', 'student-proxy'), ('reward',)]


def test_sequential_three_student_rounds_and_all_rewards(tmp_path, monkeypatch):
    index = tmp_path / 'snapshots/index.jsonl'
    index.parent.mkdir(parents=True)
    index.write_text(json.dumps({'case_id': 'dev_d085', 'snapshot_id': 'dev_d085/pipeline--warmup/r1'}) + '\n')
    calls = []
    monkeypatch.setattr(cli, 'sample', lambda args, *rest: calls.append(('sample', args.snapshot))
                        or [{'status': 'ok'}])
    monkeypatch.setattr(cli, 'close', lambda args, *rest: calls.append(('close', args.snapshot))
                        or {'status': 'complete'})
    monkeypatch.setattr(cli, 'reward', lambda args, *rest: calls.append(('reward', args.snapshot, args.type)) or [])
    monkeypatch.setattr(cli, 'next_snapshot', lambda args, *rest: {
        'snapshot_id': f'dev_d085/pipeline--g0/r{int(args.from_snapshot[-1]) + 1}'})
    args = ['pipeline', '--cases', str(CASE), '--sampling', 'sequential', '--teacher-endpoint', 'teacher',
            '--student-endpoint', 'student', '--data-root', str(tmp_path), '--reward', 'all', '--student-rounds', '3',
            '--through-stage', 'reward']
    assert cli.main(args) == 0
    assert [entry[1].split('/')[-1] for entry in calls if entry[0] == 'sample'] == ['r1', 'r2', 'r3']
    assert len([entry for entry in calls if entry[0] == 'close']) == 3
    assert [entry[2] for entry in calls if entry[0] == 'reward'] == [
        'qei_single', 'qei_marginal', 'measured'] * 3
    calls.clear()
    assert cli.main([*args, '--from-stage', 'reward']) == 0
    assert not any(entry[0] == 'sample' for entry in calls)


@pytest.mark.parametrize('retry_status', ['ok', 'infra_failure'])
def test_pipeline_failure_paths_and_retry(tmp_path, monkeypatch, retry_status):
    group_module = importlib.import_module('ldm_rl.episode.run_group')
    calls = []

    def run_episode(spec, case, profile, data_root):
        folder = episode_dir(data_root, spec)
        record_path = folder / 'record.json'
        if record_path.exists():
            data = json.loads(record_path.read_text())
            data['calls'] = Path(data['calls'])
            return EpisodeRecord(**data)
        calls.append((spec.path_idx, spec.attempt, spec.endpoint.api))
        status = 'policy_failure' if spec.path_idx == 0 else 'ok'
        if spec.path_idx == 1:
            status = 'infra_failure' if spec.attempt == 0 else retry_status
        record = EpisodeRecord(str(folder.relative_to(data_root)), status,
                               'env_error' if status == 'infra_failure' else None,
                               None, [], folder / 'calls.jsonl', {}, {})
        folder.mkdir(parents=True, exist_ok=True)
        data = asdict(record)
        data['calls'] = str(data['calls'])
        record_path.write_text(json.dumps(data))
        (folder / 'spec.json').write_text(json.dumps(asdict(spec)))
        return record

    monkeypatch.setattr(group_module, 'run_episode', run_episode)
    snapshot = 'dev_d085/pipeline/r1'
    folder = tmp_path / 'snapshots' / snapshot
    (folder / 'private').mkdir(parents=True)
    (folder / 'visible').mkdir()
    (folder / 'meta.json').write_text('{}')
    (folder / 'private/gp.json').write_text('{"available": false}')
    (folder / 'private/incumbent.json').write_text('{"I_t": 1.0}')
    (folder / 'visible/history.json').write_text('{"observations": []}')
    (folder / 'visible/state.json').write_text('{"round": 1, "remaining_evaluations": 10}')
    (tmp_path / 'snapshots/index.jsonl').write_text(json.dumps({
        'case_id': 'dev_d085', 'snapshot_id': snapshot}) + '\n')
    args = ['pipeline', '--cases', str(CASE), '--sampling', 'tts', '--teacher-endpoint', 'teacher',
            '--student-endpoint', 'student', '--student-api', 'openai-completions', '--data-root', str(tmp_path),
            '--from-stage', 'sample', '--through-stage', 'reward', '--m', '4', '--failure-reward', '-2']
    for kind in ('qei_single', 'qei_marginal', 'measured'):
        assert cli.main([*args, '--reward', kind]) == 0
    assert sorted((index, attempt) for index, attempt, _ in calls) == [(0, 0), (1, 0), (1, 1), (2, 0), (3, 0)]
    assert all(api == 'openai-completions' for _, _, api in calls)
    cli.collect_rewards(tmp_path, 'pipeline')
    rows = [json.loads(line) for line in (tmp_path / 'rewards/pipeline.jsonl').read_text().splitlines()]
    expected = 4 if retry_status == 'ok' else 3
    assert len(rows) == 3 * expected
    failed = [row for row in rows if row['status'] == 'episode_not_ok']
    assert len(failed) == 3 and all(row['value'] == row['failure_reward'] == -2 for row in failed)
    assert json.loads((tmp_path / 'groups/pipeline' / snapshot / 'g0/group.json').read_text())['m'] == 4


def test_pipeline_stops_when_all_paths_have_infrastructure_failures(tmp_path, monkeypatch):
    index = tmp_path / 'snapshots/index.jsonl'
    index.parent.mkdir(parents=True)
    index.write_text(json.dumps({'case_id': 'dev_d085', 'snapshot_id': 'dev_d085/pipeline/r1'}) + '\n')
    monkeypatch.setattr(cli, 'sample', lambda *args: [{'status': 'infra_failure'}] * 4)
    args = ['pipeline', '--cases', str(CASE), '--sampling', 'tts', '--teacher-endpoint', 'teacher',
            '--student-endpoint', 'student', '--data-root', str(tmp_path), '--from-stage', 'sample',
            '--through-stage', 'reward', '--m', '4', '--reward', 'qei_marginal']
    with pytest.raises(RuntimeError, match='sampling failed'):
        cli.main(args)


def test_training_rejects_incomplete_group(tmp_path, monkeypatch):
    index = tmp_path / "snapshots/index.jsonl"
    index.parent.mkdir(parents=True)
    index.write_text(json.dumps({"case_id": "dev_d085", "snapshot_id": "dev_d085/pipeline/r1"}) + "\n")
    monkeypatch.setattr(cli, "_episodes", lambda *a: ([{"episode_id": "only", "status": "ok"}], {}, False))
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **kw: pytest.fail("training started"))
    args = ["pipeline", "--cases", str(CASE), "--sampling", "tts", "--teacher-endpoint", "teacher",
            "--student-endpoint", "student", "--data-root", str(tmp_path), "--reward", "qei_single",
            "--from-stage", "train", "--train-cmd", "train"]
    assert cli.main(args) == 1


def test_sequential_stops_at_exhausted_snapshot(tmp_path, monkeypatch):
    index = tmp_path / "snapshots/index.jsonl"
    index.parent.mkdir(parents=True)
    index.write_text(json.dumps({"case_id": "dev_d085", "snapshot_id": "dev_d085/pipeline--warmup/r19"}) + "\n")
    sampled = []
    monkeypatch.setattr(cli, "sample", lambda args, *a: sampled.append(args.snapshot) or [{"status": "ok"}])
    monkeypatch.setattr(cli, "close", lambda *a: {"status": "complete"})
    monkeypatch.setattr(cli, "reward", lambda *a: [])
    monkeypatch.setattr(cli, "next_snapshot", lambda *a: {"snapshot_id": "dev_d085/pipeline--g0/r20",
                                                            "meta": {"gp_available": True, "remaining_evaluations": 0}})
    args = ["pipeline", "--cases", str(CASE), "--sampling", "sequential", "--teacher-endpoint", "teacher",
            "--student-endpoint", "student", "--data-root", str(tmp_path), "--reward", "all",
            "--student-rounds", "2", "--through-stage", "reward"]
    assert cli.main(args) == 0
    assert sampled == ["dev_d085/pipeline--warmup/r19"]


def test_rebuild_calls_uses_raw_without_changing_it(tmp_path, capsys):
    import shutil

    folder = tmp_path / "episodes/run/case/source/r1/g/p0-a0"
    proxy = folder / "raw/proxy"
    proxy.mkdir(parents=True)
    fixture = Path("tests/fixtures/calls")
    shutil.copyfile(fixture / "tool.request.bin", proxy / "1.request.json")
    shutil.copyfile(fixture / "tool.response.bin", proxy / "1.response.bin")
    (proxy / "index.jsonl").write_text('{"seq": 1, "status": 200}\n')
    (folder / "record.json").write_text('{"episode_id": "episode"}')
    (folder / "spec.json").write_text('{"rollout_id": "rollout"}')
    (folder / "calls.jsonl").write_text('old\nold\n')
    raw_before = (proxy / "1.request.json").read_bytes()
    assert cli.main(["rebuild-calls", str(tmp_path / "episodes")]) == 0
    assert json.loads(capsys.readouterr().out) == {"episodes": 1, "before": 2, "after": 1}
    assert json.loads((folder / "calls.jsonl").read_text())["rollout_id"] == "rollout"
    assert (proxy / "1.request.json").read_bytes() == raw_before


def test_concurrent_reward_writers_preserve_groups(tmp_path, monkeypatch):
    import multiprocessing
    from types import SimpleNamespace

    from ldm_rl.reward.types import Reward

    monkeypatch.setattr(cli, "_snapshot_info", lambda *a: {"utility": "u", "incumbent": {"I_t": 1}, "gp": {}})
    monkeypatch.setattr(cli, "_group_config", lambda *a: {"m": 1, "failure_reward": 0})
    monkeypatch.setattr(cli, "_episodes", lambda root, run, snap, group, *a:
                        ([{"episode_id": group, "status": "policy_failure"}], {}, True))
    monkeypatch.setattr(cli, "reward_single", lambda snapshot, ep, **kwargs:
                        Reward(ep["episode_id"], None, "snapshot", ep["episode_id"], "qei_single",
                               0, "episode_not_ok", 0, 0, "u"))
    context = multiprocessing.get_context("fork")
    start = context.Event()

    def write(group):
        start.wait()
        args = SimpleNamespace(data_root=tmp_path, run_id="run", snapshot="snapshot", group_id=group,
                               type="qei_single", n_mc=1, seed=0)
        cli.reward(args, None, None)

    workers = [context.Process(target=write, args=(str(i),)) for i in range(8)]
    for worker in workers:
        worker.start()
    start.set()
    for worker in workers:
        worker.join(20)
        assert worker.exitcode == 0
    cli.collect_rewards(tmp_path, "run")
    rows = cli._lines(tmp_path / "rewards/run.jsonl")
    assert {row["group_id"] for row in rows} == {str(i) for i in range(8)}
