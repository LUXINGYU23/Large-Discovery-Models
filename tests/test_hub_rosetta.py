"""Routing, shared scoring cache, and private oracle artifact boundaries."""

import json
import sys

import pytest

from ldm_tts.hub.client import HubClient
from ldm_tts.hub.server import running
from tasks.minibinder import rosetta_oracle
from tasks.minibinder.feedback.contracts import AFFINITY, FAST
from test_hub import settled


SEQUENCE = "ACDEFGHIKLMNPQRSTVWY" * 3
TARGET = "fixture"


def configure(tmp_path, client):
    for file in ("model.safetensors.index.json", "ccd.pkl", "config.json", "ipsae.py", "prodigy"):
        (tmp_path / file).write_text("fixture", encoding="utf-8")
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"target": TARGET, "target_sequence": SEQUENCE, "model_version": "fixture",
        "python": sys.executable, "model_dir": str(tmp_path), "gpu": 0, "ipsae_script": str(tmp_path / "ipsae.py"),
        "prodigy": str(tmp_path / "prodigy"), "prodigy_version": "fixture"}), encoding="utf-8")
    routes = [{"target": TARGET, "evaluation": evaluation, "provider": provider,
               "result_unit": unit, "config": {"profile": str(profile)}} for evaluation, provider, unit in (
        ("compute.score", "local.ipsae", "ipSAE"), ("compute.affinity_prediction", "local.prodigy", "M"),
        (FAST, "mock.rosetta", "boolean"), (AFFINITY, "mock.rosetta", "M"))]
    client.request("POST", "/api/v1/routes/apply", {"routes": routes, "mock_enabled": True})
    return routes


def test_rosetta_assays_share_a_private_energy(tmp_path, monkeypatch):
    shared, private = tmp_path / "shared", tmp_path / "private"
    shared.mkdir()
    (shared / "model.cif").write_text("fixture", encoding="utf-8")
    monkeypatch.setattr(rosetta_oracle, "frozen_profile", lambda *_: ({"target_sequence": SEQUENCE}, {}))
    monkeypatch.setattr(rosetta_oracle, "load_fold", lambda *_: ("fold", shared, {}, True))
    scored = []

    def predictor(*_):
        scored.append(True)
        return {"dG_separated": -27.123, "dSASA_int": 700}

    monkeypatch.setattr(rosetta_oracle, "score_complex", predictor)
    spec = {"target_construct_id": TARGET, "sequence": SEQUENCE}
    config = {"seed": 42, "rosetta_seed": 43, "energy_center_reu": -20, "energy_scale_reu": 10}
    fast = rosetta_oracle.evaluate_receipt(shared, private, {**spec, "assay": FAST}, {"config": config})
    quantitative = rosetta_oracle.evaluate_receipt(shared, private, {**spec, "assay": AFFINITY}, {"config": config})
    assert scored == [True]
    assert fast["details"] == {"reused_structure": True, "reused_oracle_score": False}
    assert quantitative["details"] == {"reused_structure": True, "reused_oracle_score": True}
    assert type(fast["measurement"]["binding_detected"]) is bool
    assert quantitative["measurement"]["kd"]["unit"] == "M"
    assert "dG_separated" not in json.dumps([fast, quantitative])
    assert len(list(private.glob("rosetta/*/completed.json"))) == 1


def test_router_mock_guard_and_private_paths(tmp_path, monkeypatch):
    with running(tmp_path / "hub", token="test") as (service, server):
        client = HubClient(server.url, "test")
        routes = configure(tmp_path, client)
        capabilities = client.request("POST", "/api/v1/tasks/check", {"task": "minibinder", "target": TARGET,
                                      "required": [row["evaluation"] for row in routes]})
        assert capabilities["ready"]
        conflicting = {**routes[-1], "config": {**routes[-1]["config"], "rosetta_seed": 199}}
        with pytest.raises(ValueError, match="share the Rosetta scoring protocol"):
            client.request("POST", "/api/v1/routes/validate", {"routes": [*routes[:-1], conflicting]})
        client.request("POST", "/api/v1/sessions/register",
                       {"id": "fixture", "run_dir": str(tmp_path), "config": {"target": TARGET}})
        private = service.local_oracle.directory
        private.mkdir()
        raw = private / "score.json"
        raw.write_text('{"dG_separated": -123}', encoding="utf-8")
        paths = client.request("GET", "/api/v1/sessions/fixture/artifacts")["items"]
        assert paths and all("oracle-private" not in row["path"] for row in paths)
        with pytest.raises(ValueError, match="HTTP 422"):
            client.request("GET", "/api/v1/sessions/fixture/artifacts?path=hub/oracle-private/score.json")
        with pytest.raises(ValueError, match="HTTP 422"):
            client.request("POST", "/api/v1/sessions/register", {"id": "private", "run_dir": str(private)})

        def oracle_poll(hub, job, spec, route):
            output = rosetta_oracle.simulated_observation(-27.123, spec, route["config"])
            with hub.store.tx() as db:
                db.execute("UPDATE hub_jobs SET result=?,executions=1 WHERE id=?", (json.dumps(output), job))
            return {"result": output}

        monkeypatch.setattr(service.local_oracle, "poll", oracle_poll)
        for index, assay in enumerate((FAST, AFFINITY), 1):
            eid = f"assay-{index}"
            body = {"campaign_id": "fixture", "kind": "minibinder.assay", "kind_version": "1",
                    "spec": {"target_construct_id": TARGET, "candidate_id": eid, "assay": assay,
                             "sequence": SEQUENCE, "round": index}}
            client.request("PUT", f"/v1/experiments/{eid}", body)
            result = settled(client, eid)["result"]
            assert result["source"] == "mock"
            assert result["receipt"]["details"]["hub"]["provider"] == "mock.rosetta"
            assert "dG_separated" not in json.dumps(result)
            assert client.request("PUT", f"/v1/experiments/{eid}", body)["result"] == result
        client.request("POST", "/api/v1/routes/apply", {"routes": routes, "mock_enabled": False})
        with pytest.raises(ValueError, match="Mock is disabled"):
            client.request("PUT", "/v1/experiments/disabled", body)


def test_rosetta_scores_require_one_finite_interface(tmp_path):
    score = tmp_path / "score.sc"
    score.write_text("SEQUENCE: AA\nSCORE: dSASA_int dG_separated description\nSCORE: 810.2 -20.1 pose\n")
    assert rosetta_oracle.read_scores(score) == {"dG_separated": -20.1, "dSASA_int": 810.2}
    score.write_text("SCORE: dSASA_int dG_separated description\nSCORE: 810.2 nan pose\n")
    with pytest.raises(ValueError, match="finite"):
        rosetta_oracle.read_scores(score)
