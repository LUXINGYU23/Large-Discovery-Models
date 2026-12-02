"""Targeted tests for scored feedback, anchor masking and replay."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from . import run as workflow
from . import scheduler
from .generators import Generator, conditioned_pdb
from .run import ANTIGEN, compatible, draw, receipt_scores, round_input


def test_feedback_comes_from_completed_history():
    first = {"sequence": "SSLSDSTNLYN", "energy": -95.56}
    improvement = {"sequence": "SSAAAAAAAAA", "energy": -121.0}
    tied = {"sequence": "SSCCCCCCCCC", "energy": -121.0}
    assert round_input([first], 1)["anchor_amino_acids"] == ["S", "S"]
    second = round_input([first, improvement, tied], 2)
    assert second["parent"] == improvement["sequence"]
    assert second["anchors"] == [10, 11]
    assert second["anchor_amino_acids"] == ["A", "A"]


def test_mutate_adheres_and_replays(tmp_path):
    parent = "SSAAAAAAAAA"
    anchors = [10, 11]
    generator = Generator("mutate_h3", tmp_path, 0, {})
    first = draw(generator, tmp_path / "batch", {"parent": parent, "anchors": anchors}, 32, 1024)
    again = draw(None, tmp_path / "batch", {"parent": parent, "anchors": anchors}, 32, 1024)
    assert first == again
    values = {row["sequence"] for row in first["rows"]}
    assert len(values) == 32
    assert all(compatible(seq, parent, anchors) and seq != parent for seq in values)


def test_feedback_pdb_keeps_only_compatible_atoms(tmp_path):
    def atom(atom_name, number):
        return f"ATOM      1 {atom_name:>4} TRP B{number:4}    0.000   0.000   0.000\n"

    source = tmp_path / "original.pdb"
    target = tmp_path / "feedback.pdb"
    source.write_text(atom("CA", 99) + atom("CB", 99) + atom("CA", 100) + atom("CB", 101))
    conditioned_pdb(source, target, "SSLSDSTNLYN", [1, 2])
    rows = target.read_text().splitlines()
    assert [r[17:20] for r in rows] == ["SER", "SER", "TRP"]
    assert rows[0][26:] == source.read_text().splitlines()[0][26:]


def test_receipt_requires_raw_minimum_for_every_sequence(tmp_path):
    seqs = ["SSLSDSTNLYN", "SSAAAAAAAAA"]
    result = {"antigen": ANTIGEN, "oracle": "Absolut", "binary_sha256": "hash",
              "run_dir": str(tmp_path), "results": [
                  {"sequence": seq, "absolut_energy": val} for seq, val in zip(seqs, [-121, -100])]}
    path = tmp_path / f"{ANTIGEN}FinalBindings_Process_1_Of_1.txt"
    path.write_text(f"metadata\nCDR3\tEnergy\n{seqs[0]}\t-100\n{seqs[0]}\t-121\n{seqs[1]}\t-100\n")
    assert receipt_scores(result, "hash") == dict(zip(seqs, [-121, -100]))
    result["results"][1]["absolut_energy"] = -101
    with pytest.raises(ValueError, match="raw rows"):
        receipt_scores(result, "hash")


@pytest.fixture
def parallel_run(monkeypatch, tmp_path):
    bank = tmp_path / "bank.json"
    bank.write_text("{}")
    drawn, scored = [], []
    hooks = SimpleNamespace(draw=lambda *_: None, score=lambda *_: None, fail=False,
                            duplicate=False)

    class Generator:
        def __init__(self, method, root, gpu, config):
            self.gpu = gpu

        def size(self, remaining, available):
            return min(remaining, 4)

        def propose(self, directory, parent, anchors, count, seed):
            drawn.append((seed, count))
            hooks.draw(seed, self.gpu)
            values = []
            for offset in range(count):
                seq = list(parent)
                index = 2 if anchors[0] == 1 else 0
                draw_offset = 0 if hooks.duplicate else (seed % 1000 - 1) * 4
                seq[index] = "CDEFGHIKLMNPQRSTVWY"[draw_offset + offset]
                values.append(dict(sequence="".join(seq), artifact=None))
            return values

    def collect(directory, oracle_path, timeout, digest, chunk):
        hooks.score(directory, chunk)
        rows = []
        for item in chunk:
            proposal = item["proposal"]
            file = directory / "scores" / f"{proposal:03}.json"
            if file.exists():
                rows.append(workflow.load_json(file))
                continue
            key = (directory.name, proposal)
            scored.append((str(directory.parent), key))
            row = dict(item, status="succeeded", energy=-200)
            if hooks.fail and proposal == 1:
                row.update(status="failed", error="test failure")
            workflow.atomic(file, row)
            rows.append(row)
        return rows

    monkeypatch.setattr(workflow, "bootstrap", lambda _: [{"sequence": "A" * 11, "energy": 0}])
    monkeypatch.setattr(workflow, "AbsolutOracle", lambda *_: SimpleNamespace(
        binary=bank, timeout=600, preflight=lambda *_, **__: (None, bank, ())))
    monkeypatch.setattr(workflow, "Generator", Generator)
    monkeypatch.setattr(workflow, "collect_scores", collect)
    config = {"oracle_bundle": ".", "seed_bank": "bank.json",
              "stages": {"formal": {"rounds": 2, "scores": 8, "cap": 16}}}

    def execute(name, gpu=6, **opts):
        budget = dict(config["stages"]["formal"], **opts.pop("budget", {}))
        return workflow.run(tmp_path, tmp_path / name, "rfd3", 42, "formal",
                            gpu, dict(config, stages={"formal": budget}), **opts)

    return execute, hooks, drawn, scored


def test_parallel_preserves_round_order_and_parent(parallel_run, tmp_path):
    execute, hooks, drawn, _ = parallel_run
    hooks.fail = True
    assert execute("serial") == 0
    serial_draws = drawn.copy()
    drawn.clear()
    second_scored = Event()

    def reverse_first_two_groups(directory, chunk):
        if directory.name != "batch-01":
            return
        if chunk[0]["proposal"] == 1:
            assert second_scored.wait(5), "Generation waited for the first score group"
        elif chunk[0]["proposal"] == 5:
            second_scored.set()

    hooks.score = reverse_first_two_groups
    with ThreadPoolExecutor(2) as pool:
        assert execute("parallel", score_pool=pool) == 0
    assert drawn == serial_draws
    a, b = (workflow.load_json(tmp_path / name / "summary.json")
            for name in ("serial", "parallel"))
    assert a["evaluations"] == b["evaluations"]
    assert a["attempt_count"] == b["attempt_count"] == 18
    assert a["batches"][1]["parent"] == b["batches"][1]["parent"]


def test_pause_replays_draw_and_scores_after_gpu_change(parallel_run, tmp_path):
    execute, hooks, drawn, scored = parallel_run
    pause = Event()
    hooks.draw = lambda seed, gpu: pause.set() if seed == 4_201_002 else None
    with ThreadPoolExecutor(2) as pool:
        assert execute("resumed", score_pool=pool, paused=pause.is_set) == workflow.PAUSED
        assert len(scored) == 4
        pause.clear()
        hooks.draw = lambda *_: None
        assert execute("resumed", gpu=7, score_pool=pool, paused=pause.is_set) == 0
    assert len(set(scored)) == len(scored) == 16
    assert len(set(drawn)) == len(drawn) == 4
    paths = sorted((tmp_path / "resumed").glob("batch-*/proposals/*/proposals.json"))
    assert [workflow.load_json(p)["gpu"] for p in paths] == [6, 6, 7, 7]


def test_short_rounds_use_real_observations_and_continue(parallel_run, tmp_path):
    execute, hooks, _, _ = parallel_run
    hooks.duplicate = True
    assert execute("limited", budget={"cap": 8}) == 2
    assert execute("lenient", budget={"cap": 12, "allow_short": True}) == 0
    result = workflow.load_json(tmp_path / "lenient" / "summary.json")
    assert result["status"] == "complete"
    assert [b["status"] for b in result["batches"]] == ["short", "short"]
    assert [b["proposed"] for b in result["batches"]] == [12, 12]
    assert [b["evaluated"] for b in result["batches"]] == [4, 4]
    assert result["batches"][1]["parent"] == result["evaluations"][0]["sequence"]


def test_revised_budget_counts_distinct_attempts_even_if_scoring_fails(parallel_run, tmp_path):
    execute, hooks, drawn, _ = parallel_run
    hooks.fail = True
    assert execute("allowed", budget={"allow_short": True}) == 0
    result = workflow.load_json(tmp_path / "allowed" / "summary.json")
    assert [b["evaluated"] for b in result["batches"]] == [7, 7]
    assert result["attempt_count"] == 16
    assert len(drawn) == 4


def test_idle_gpu_checks_compute_contexts_and_load(monkeypatch):
    def query(command, **_):
        if "compute-apps" in command[1]:
            return SimpleNamespace(stdout="used\n")
        return SimpleNamespace(stdout="6, used, 100, 99, 0\n7, free, 100, 99, 0\n")

    monkeypatch.setattr(scheduler.subprocess, "run", query)
    assert scheduler.idle_gpus([6, 7]) == [7]
    assert scheduler.idle_gpus([6]) == []


def test_dispatch_keeps_queue_paused_and_retains_incomplete_runs(monkeypatch, tmp_path):
    for stage, method, status in [("smoke", "rfd3_mpnn", "complete"),
                                  ("smoke", "mpnn", "complete"),
                                  ("formal", "mpnn", "incomplete")]:
        workflow.atomic(tmp_path / stage / method / "seed-42" / "summary.json",
                        {"status": status, "evaluations": []})
    pause = Event()
    launched = []

    def stop(job, gpu, *args):
        launched.append((job["method"], job["seed"], gpu))
        pause.set()
        return "paused"

    monkeypatch.setattr(scheduler, "idle_gpus", lambda _: [6])
    monkeypatch.setattr(scheduler, "idle_cores", lambda n: list(range(n)))
    monkeypatch.setattr(scheduler, "session", stop)
    monkeypatch.setattr(scheduler.time, "sleep", lambda _: None)
    assert scheduler.dispatch(tmp_path, tmp_path, {}, [6, 7], 4, pause.is_set) == 0
    assert launched == [("rfd3_mpnn", 42, 6)]
    state = workflow.load_json(tmp_path / "scheduler.json")
    assert state["status"] == "paused"
    status = {(j["method"], j["seed"]): j["status"] for j in state["jobs"]}
    assert status["mpnn", 42] == "incomplete"
    assert status["mpnn", 43] == "queued"
