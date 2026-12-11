"""Exercise Hub tool forwarding through the authenticated HTTP contract."""

import time

import pytest

from ldm_tts.hub.client import HubClient, SimulationTools
from ldm_tts.hub.demo import wait_for
from ldm_tts.hub.server import running
from ldm_tts.hub.service import preset
from tasks.minibinder.core.schedule import Schedule
from tasks.minibinder.hub_adapter import draw


TARGET = "tool-fixture"
BASE = "/api/v1/tool-requests"
SEQUENCE = "ACDEFGHIKLMNPQRSTVWY" * 3


def configure_routes(client, directory, **structure_config):
    routes = preset("mock")["routes"] + [
        {"evaluation": "compute.structure", "provider": "mock.structure", "config": structure_config},
        {"evaluation": "compute.affinity_prediction", "provider": "mock.affinity"},
    ]
    client.request("POST", "/api/v1/routes/apply", {"routes": routes, "mock_enabled": True})
    register(client, directory, "test")


def register(client, directory, sid):
    directory.mkdir()
    client.request("POST", "/api/v1/sessions/register",
                   {"id": sid, "run_dir": str(directory), "config": {"target": TARGET}})


def body(tool, arguments, sid="test"):
    return {"tool": tool, "arguments": arguments, "session_id": sid}


def candidate(cid="c1", sequence=SEQUENCE):
    return {"candidate_id": cid, "sequence": sequence, "round": 1}


def finished(client, request_id):
    def terminal():
        row = client.request("GET", f"{BASE}/{request_id}")
        return row if all(j["status"] != "pending" for j in row["jobs"]) else None
    return wait_for(client, terminal, timeout=10)


def test_tool_round_trip_and_score_snapshot(tmp_path):
    with running(tmp_path / "hub", token="test", require_local_auth=True) as (_, server):
        client = HubClient(server.url, "test")
        with pytest.raises(ValueError, match="HTTP 401"):
            HubClient(server.url, "").request("GET", "/api/v1/tools")
        configure_routes(client, tmp_path / "run")
        register(client, tmp_path / "other", "other")
        assert {x["name"] for x in client.request("GET", "/api/v1/tools")["items"]} == {
            "predict_complex", "predict_affinity", "simulate_binding"}
        tools = SimulationTools(tmp_path / "run" / "simulation.json", client=client, session_id="test",
                                target=TARGET, schedule=Schedule((("supernatant_binding", 1),)))
        tools.register([candidate()])
        request = tools.dispatch("predict_complex", {"candidate_ids": ["c1"]})
        structure, = finished(client, request["request_id"])["jobs"]
        with pytest.raises(ValueError, match="not available to this session"):
            client.request("PUT", BASE + "/cross-session",
                           body("predict_affinity", {"structure_ids": [structure["structure_id"]]}, sid="other"))
        request = tools.dispatch("predict_affinity", {"structure_ids": [structure["structure_id"]]})
        affinity, = finished(client, request["request_id"])["jobs"]
        assert affinity["affinity_prediction"]["kd_molar"] > 0
        assert "compute_score" not in affinity and "compute_score" not in structure
        request = tools.dispatch("simulate_binding", {"candidate_ids": ["c1"]})
        score, = finished(client, request["request_id"])["jobs"]
        assert score["evaluation"] == "compute.score"
        assert tools.submit(["c1"])["jobs"][0]["job_id"] == score["job_id"]
        assert tools.freeze(1)["scores"] == {SEQUENCE: score["compute_score"]}
        assert len(tools.state["jobs"]) == 1 and len(tools.state["tool_jobs"]) == 2
        assert client.request("GET", "/api/v1/sessions/test")["tool_accounting"] == {
            "requests": 3, "executions": 3, "cache_hits": 0, "failures": 0}


def test_mixed_outcomes_replay_restart_and_paging(tmp_path):
    config = {"failure_rate": .5, "delay_min_s": .5, "delay_max_s": .5}
    seen = {}
    for residue in "ACDEFGHIKLMNPQRSTVWY":
        seq = SEQUENCE[:-1] + residue
        spec = {"sequence": seq, "target_construct_id": TARGET}
        fails = draw(spec, config, "failure").random() < .5
        seen[fails] = seq
    success, failed = candidate("pass", seen[False]), candidate("fail", seen[True])
    payload = body("predict_complex", {"candidates": [success, failed]})
    with running(tmp_path / "hub", token="test") as (_, server):
        client = HubClient(server.url, "test")
        configure_routes(client, tmp_path / "run", **config)
        first = client.request("PUT", BASE + "/mixed", payload)
        assert len(first["jobs"]) == 2
        # A distinct logical call can reuse the successful physical job.
        client.request("PUT", BASE + "/cache", body("predict_complex", {"candidates": [success]}))
    with running(tmp_path / "hub", token="test") as (_, server):
        client = HubClient(server.url, "test")
        mixed = finished(client, "mixed")
        assert [row["status"] for row in mixed["jobs"]] == ["completed", "failed"]
        assert client.request("PUT", BASE + "/mixed", payload) == mixed
        with pytest.raises(ValueError, match="HTTP 409"):
            client.request("PUT", BASE + "/mixed", body("predict_complex", {"candidates": [failed]}))
        finished(client, "cache")
        first = client.request("GET", BASE + "?session_id=test&tool=predict_complex&source=mock&limit=1")
        second = client.request("GET", BASE + "?limit=1&cursor=" + first["next_cursor"])
        assert first["total"] == second["total"] == 2
        assert first["items"][0]["status"] == "partial"
        assert second["items"][0]["status"] == "completed"
        assert second["items"][0]["cache_hits"] == 1
        assert second["next_cursor"] is None
        assert "jobs" not in first["items"][0]
        assert first["items"][0]["failures"] == 1
        assert client.request("GET", BASE + "?status=partial")["total"] == 1
        assert client.request("GET", BASE + "?source=real")["total"] == 0
        assert client.request("GET", "/api/v1/sessions/test")["tool_accounting"] == {
            "requests": 2, "executions": 2, "cache_hits": 1, "failures": 1}
        for name in ("mixed", "cache"):
            assert client.request("GET", f"{BASE}/{name}")["created_at"] <= time.time()


def test_restart_dispatches_durable_unsubmitted_children(tmp_path, monkeypatch):
    from ldm_tts.hub import tools

    def interrupted(*_):
        raise RuntimeError("interrupted after batch reservation")

    with running(tmp_path / "hub", token="test") as (service, server):
        client = HubClient(server.url, "test")
        configure_routes(client, tmp_path / "run")
        payload = body("predict_complex", {"candidates": [candidate()]})
        with monkeypatch.context() as patch:
            patch.setattr(tools, "recover", interrupted)
            with pytest.raises(ValueError, match="HTTP 500"):
                client.request("PUT", BASE + "/recover", payload)
        assert service.store.row("SELECT count(*) AS n FROM hub_tool_items")["n"] == 1
        assert service.store.row("SELECT count(*) AS n FROM experiments")["n"] == 0
    with running(tmp_path / "hub", token="test") as (service, server):
        client = HubClient(server.url, "test")
        row = finished(client, "recover")
        assert row["jobs"][0]["status"] == "completed"
        assert client.request("PUT", BASE + "/recover", payload) == row
        assert service.store.row("SELECT count(*) AS n FROM experiments")["n"] == 1
