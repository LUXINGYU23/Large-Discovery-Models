"""Detection probabilities, matched labels, and hidden affinity routing."""

import json
from io import StringIO

import pytest

from ldm_tts.hub.client import HubClient
from ldm_tts.hub import local_compute
from ldm_tts.hub.server import running
from tasks.minibinder import prodigy_oracle
from tasks.minibinder.core.schedule import Schedule
from tasks.minibinder.feedback.contracts import AFFINITY, FAST
from tasks.minibinder.repro import prodigy_benchmark
from tasks.minibinder.structure_provider import prediction_device
from test_hub_rosetta import SEQUENCE, TARGET, configure


@pytest.mark.parametrize("search_mode,policy", [("panel", "adaptive"), ("sequence", "fixed"), ("sequence", "zero")])
def test_adaptive_sequence_bo_uses_installed_hub_routes(tmp_path, monkeypatch, search_mode, policy):
    pytest.importorskip("gpytorch")
    pytest.importorskip("botorch")
    from ldm_tts.cli.runner import main
    from test_hub import register, settled

    monkeypatch.setenv("LDM_HUB_TOKEN", "test")
    with running(tmp_path / "hub", token="test") as (hub, server):
        client = HubClient(server.url, "test")
        formal, _, fast, quant = configure(tmp_path, client)
        routes = [formal, *[{**r, "provider": "mock.prodigy"} for r in (fast, quant)]]
        client.request("POST", "/api/v1/routes/apply", {"routes": routes, "mock_enabled": True})

        def execute(service, job, spec, route):
            if route["evaluation"] == "compute.score":
                output = {"status": "completed", "compute_score": .63, "structure_id": "a" * 64}
            else:
                measurement = ({"binding_detected": False} if spec["assay"] == FAST else
                               {"kd": {"relation": "eq", "value": 54, "unit": "nM"}})
                output = {"outcome": "valid", "measurement": measurement}
            with service.store.tx() as db:
                db.execute("UPDATE hub_jobs SET result=?,executions=1 WHERE id=?", (json.dumps(output), job))
            return {"result": output}

        monkeypatch.setattr(hub.local_compute, "poll", execute)
        monkeypatch.setattr(hub.local_oracle, "poll", execute)
        spec = {"candidate_id": "s", "sequence": SEQUENCE, "target_construct_id": TARGET, "round": 1}
        panel = tmp_path / "panel.json"
        if search_mode == "panel":
            register(client, tmp_path, "archive")
            client.request("PUT", "/v1/experiments/archive-score", {"campaign_id": "archive.compute",
                           "kind": "minibinder.compute", "kind_version": "1", "spec": spec})
            assert settled(client, "archive-score")["state"] == "SUCCEEDED"
            panel.write_text(json.dumps([{**spec, "round": n, "experiment_id": "archive-score",
                                          "structure_id": "a" * 64} for n in (1, 2)]))
        else:
            panel.write_text(json.dumps([spec]))
        schedule = tmp_path / "schedule.json"
        schedule.write_text(json.dumps([{"assay": a, "quota": 1} for a in (FAST, AFFINITY)]))
        out = tmp_path / "bo"
        args = ["config/minibinder/sequence_bo.yaml"]
        for k, v in {"backend": "prodigy", "hub-url": server.url, "target-construct": TARGET,
                     "bo-search": search_mode, "compute-policy": policy, "fixed-per-round": 1,
                     "bo-restarts": 2, "bo-maxiter": 1, "bo-fit-steps": 2,
                     "out-dir": out, "schedule": schedule, "candidates": panel,
                     "information-threshold": 1e-10}.items():
            args.extend(["--set", f"args.{k}={v}"])
        assert main(args) == 0
        result = json.loads((out / "sequence-bo-result.json").read_text())
        assert result["compute_policy"] == policy
        assert (result["compute_attempts"] == 0) == (policy == "zero")
        assert result["rounds"][0]["wet"][0]["measurement"] == {"binding_detected": False}
        assert result["rounds"][1]["wet"][0]["measurement"]["kd"]["value"] == 54
        receipts = json.loads((out / "hub-readouts.json").read_text())
        assert {r["provider"] for r in receipts} == ({"mock.prodigy"} if policy == "zero" else {"local.ipsae", "mock.prodigy"})
        assert result["best_hidden_pkd"] is None
        if search_mode == "sequence":
            from ldm_tts.hub.monitor import collect
            collect(hub)
            heart = json.loads((out / "hub-status.json").read_text())
            assert heart["state"] == "completed"
            assert set(heart["ingested_ids"]) == {r["id"] for r in receipts}


def test_detection_curve_and_wider_gray_zone():
    for kd, expected in ((1e-7, .88079708), (1e-6, .5), (1e-5, .11920292)):
        assert prodigy_oracle.detection(kd, 6, .5)["probability"] == pytest.approx(expected)
    assert prodigy_oracle.detection(1e-7, 6, 1)["probability"] < .88079708
    assert prodigy_oracle.detection(1e-5, 6, 1)["probability"] > .11920292
    with pytest.raises(ValueError, match="positive"):
        prodigy_oracle.detection(0, 6, .5)


@pytest.mark.parametrize(("kd_nm", "expected"), [(120, 0), (100, 0), (50, .3010299956639812),
                                                (100 / 10 ** .5, .5), (20, .6989700043360189), (10, 1), (2, 1)])
def test_log_kd_window(kd_nm, expected):
    rule = {"detection_rule": "log_kd_window", "binding_start_nm": 100, "binding_certain_nm": 10}
    assert prodigy_oracle.detection_probability(kd_nm / 1e9, rule)["probability"] == pytest.approx(expected, abs=1e-12)


def test_private_cache_matched_draws_and_qc(tmp_path, monkeypatch):
    shared, private = tmp_path / "shared", tmp_path / "private"
    shared.mkdir()
    (shared / "model.cif").write_text("same complex", encoding="utf-8")
    profile = {"prodigy_version": "fixture", "temperature_c": 25.0}
    monkeypatch.setattr(prodigy_oracle, "frozen_profile", lambda *_: (profile, {"prodigy": "checksum"}))
    monkeypatch.setattr(prodigy_oracle, "load_fold", lambda *_: ("structure", shared, {}, True))
    calls = []

    def compute(*_):
        calls.append(True)
        return {"prediction": {"kd_molar": 1e-6, "delta_g_kcal_mol": -8.2}}

    monkeypatch.setattr(prodigy_oracle, "run_affinity", compute)
    spec = {"candidate_id": "first", "target_construct_id": TARGET, "sequence": SEQUENCE, "assay": FAST}
    cfg = {"seed": 42, "tau": 6, "s": .5, "expression_fail_rate": 0, "qc_fail_rate": 0}
    first = prodigy_oracle.evaluate_receipt(shared, private, spec, {"config": cfg})
    second = prodigy_oracle.evaluate_receipt(shared, private, {**spec, "candidate_id": "other", "round": 2,
                                                            "sequence": SEQUENCE.lower()}, {"config": cfg})
    assert first == second
    assert set(first) == {"outcome", "measurement"}
    assert type(first["measurement"]["binding_detected"]) is bool
    quantitative_spec = {**spec, "assay": AFFINITY}
    quantitative_route = {"config": {key: value for key, value in cfg.items() if key not in {"tau", "s"}}}
    quantitative = prodigy_oracle.evaluate_receipt(shared, private, quantitative_spec, quantitative_route)
    assert quantitative == prodigy_oracle.evaluate_receipt(
        shared, private, {**quantitative_spec, "candidate_id": "other", "round": 4}, quantitative_route
    )
    assert set(quantitative["measurement"]) == {"kd"}
    kd = quantitative["measurement"]["kd"]
    assert kd["unit"] == "M" and kd["relation"] == "eq" and kd["value"] != 1e-6
    assert calls == [True]
    affinity, = private.glob("prodigy/*/completed.json")
    probability, = private.glob("detection/*/completed.json")
    assert json.loads(affinity.read_text())["value"]["prediction"]["kd_molar"] == 1e-6
    assert json.loads(probability.read_text())["value"]["probability"] == .5
    window = {key: value for key, value in cfg.items() if key not in {"tau", "s"}}
    window.update(detection_rule="log_kd_window", binding_start_nm=100, binding_certain_nm=10)
    window_label = prodigy_oracle.evaluate_receipt(shared, private, spec, {"config": window})
    assert window_label["measurement"] == {"binding_detected": False}
    assert window_label == prodigy_oracle.evaluate_receipt(
        shared, private, {**spec, "candidate_id": "other", "round": 3}, {"config": window}
    )
    assert len(list(private.glob("detection/*/completed.json"))) == 2
    for key, outcome in (("expression_fail_rate", "expression_failed"), ("qc_fail_rate", "qc_failed")):
        result = prodigy_oracle.evaluate_receipt(shared, private, spec, {"config": {**cfg, key: 1.0}})
        assert result["outcome"] == outcome and "measurement" not in result
    assert calls == [True]


@pytest.mark.parametrize(("kd", "relation", "value"), [
    (1e-9, "lt", 10 ** -8.5), (1e-7, "eq", 1e-7), (1e-5, "gt", 10 ** -5.5),
])
def test_quantitative_reporting_bounds(kd, relation, value):
    assert prodigy_oracle.quantitative(kd, 0)["kd"] == {
        "unit": "M", "relation": relation, "value": pytest.approx(value)
    }


def test_prediction_workers_take_distinct_devices(tmp_path):
    with prediction_device(tmp_path, [4, 5]) as first:
        with prediction_device(tmp_path, [4, 5]) as second:
            assert (first, second) == (4, 5)
    with prediction_device(tmp_path, [4, 5]) as next_device:
        assert next_device == 4


def test_resident_worker_retries_only_interrupted_job(tmp_path, monkeypatch):
    class Worker:
        def __init__(self):
            self.stdin = StringIO()
            self.exit_code = None
            self.pid = len(workers) + 1

        def poll(self):
            return self.exit_code

    workers = []

    def spawn(*args, **kwargs):
        workers.append(Worker())
        return workers[-1]

    monkeypatch.setattr(local_compute.subprocess, "Popen", spawn)
    pool = local_compute.ResidentFoldPool(tmp_path / "workers", "python", 6, [()])
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    pool.poll("first", first)
    pool.poll("second", second)
    assert len(workers) == 1 and json.loads(workers[0].stdin.getvalue()) == str(first)
    workers[0].exit_code = 1
    pool.poll("first", first)
    assert len(workers) == 2 and json.loads(workers[1].stdin.getvalue()) == str(first)
    (first / "terminal.json").write_text("{}", encoding="utf-8")
    pool.poll("first", first)
    pool.poll("second", second)
    assert len(workers) == 2
    assert [json.loads(line) for line in workers[1].stdin.getvalue().splitlines()] == [str(first), str(second)]


def test_router_blocks_public_affinity_for_hidden_target(tmp_path):
    with running(tmp_path / "hub", token="test") as (_, server):
        client = HubClient(server.url, "test")
        formal, affinity, fast, _ = configure(tmp_path, client)
        fast = {**fast, "provider": "mock.prodigy"}
        quantitative = {**fast, "evaluation": AFFINITY, "result_unit": "M"}
        for exposed in (affinity, {**affinity, "target": "*", "provider": "mock.affinity", "config": {}}):
            with pytest.raises(ValueError, match="cannot expose a public affinity"):
                client.request("POST", "/api/v1/routes/validate", {"routes": [formal, exposed, fast]})
        with pytest.raises(ValueError, match="s must be positive"):
            client.request("POST", "/api/v1/routes/validate", {"routes": [{**fast, "config": {**fast["config"], "s": 0}}]})
        with pytest.raises(ValueError, match="cannot expose a public affinity"):
            client.request("POST", "/api/v1/routes/validate", {"routes": [affinity, quantitative]})
        config = {"routes": [formal, fast, quantitative], "mock_enabled": True}
        client.request("POST", "/api/v1/routes/apply", config)
        required = {"task": "minibinder", "target": TARGET, "required": ["compute.score", FAST, AFFINITY],
                    "optional": ["compute.affinity_prediction"]}
        result = client.request("POST", "/api/v1/tasks/check", required)
        assert result["ready"]
        assert {r["evaluation"]: r["available"] for r in result["evaluations"]} == {
            "compute.score": True, FAST: True, AFFINITY: True, "compute.affinity_prediction": False}
        window = {**fast, "config": {**fast["config"], "detection_rule": "log_kd_window",
                                      "binding_start_nm": 100, "binding_certain_nm": 10}}
        client.request("POST", "/api/v1/routes/apply", {"routes": [formal, window, quantitative], "mock_enabled": True})
        with pytest.raises(ValueError, match="binding boundaries"):
            invalid = {**window, "config": {**window["config"], "binding_certain_nm": 100}}
            client.request("POST", "/api/v1/routes/validate", {"routes": [formal, invalid]})


def test_structure_report_uses_private_reference_and_simulated_receipts(monkeypatch):
    class Hub:
        def requests(self, *, session_id):
            return rows

    schedule = Schedule(((FAST, 1), (AFFINITY, 1)))
    plan = [{"batches": 1, "size": 1}] * 2
    rows = []
    for number, (assay, _) in enumerate(schedule.rounds, 1):
        spec = {"round": number, "sequence": str(number), "assay": assay}
        measurement = {"binding_detected": False} if assay == FAST else {
            "kd": {"unit": "nM", "value": 120, "relation": "eq"}}
        rows.append({"kind": "minibinder.compute", "spec": spec,
                     "result": {"structure_id": str(number), "compute_score": .5},
                     "provenance": {"cache_hit": False, "execution_id": str(number)}})
        rows.append({"kind": "minibinder.assay", "spec": spec, "state": "SUCCEEDED", "experiment_id": str(number),
                     "result": {"receipt": {"measurement": measurement, "outcome": "valid"}}})

    def private_reference(hub, assay, compute):
        if compute is not None:
            assert assay["spec"]["sequence"] == compute["spec"]["sequence"]
        return 1e-6 if assay["spec"]["assay"] == FAST else 8e-8

    monkeypatch.setattr(prodigy_benchmark, "private_reference", private_reference)
    rounds = prodigy_benchmark.grade(Hub(), "test", schedule, plan, {"tau": 6, "calibration_sequences": []})
    assert rounds[0]["expected_positive_rate"] == .5 and rounds[0]["positive"] == 0
    assert rounds[1]["hidden_hits_pkd_at_least_7"] == 1 and rounds[1]["observed_hits_at_most_100_nm"] == 0
    sanitized, = prodigy_benchmark.plot_data([{"exit_code": 0, "rounds": rounds}])
    assert set(sanitized["rounds"][1]["wet"][0]) == {"measurement"}
    rows[:] = [row for row in rows if row["kind"] == "minibinder.assay"]
    optional = prodigy_benchmark.grade(Hub(), "test", schedule, None, {"tau": 6, "calibration_sequences": []})
    assert [(row["compute_requests"], row["valid_without_public_score"]) for row in optional] == [(0, 1), (0, 1)]
    with pytest.raises(ValueError, match="compute request budget mismatch"):
        prodigy_benchmark.grade(Hub(), "test", schedule, plan, {"tau": 6, "calibration_sequences": []})

    rows[1]["spec"]["sequence"] = rows[0]["spec"]["sequence"]
    schedule = Schedule(((FAST, 1), (AFFINITY, 2)))
    repeat = {**rows[1], "experiment_id": "repeat", "spec": {**rows[1]["spec"], "repeat_id": "round-2-slot-2"}}
    rows.insert(1, repeat)
    allowed = prodigy_benchmark.grade(Hub(), "test", schedule, None, {"tau": 6, "calibration_sequences": []},
                                      allow_assay_repeats=True)
    assert [row["repeat_assays"] for row in allowed] == [0, 1]
    with pytest.raises(ValueError, match="invalid assay allocation"):
        prodigy_benchmark.grade(Hub(), "test", schedule, None, {"tau": 6, "calibration_sequences": []})
