"""Integration tests use the public HTTP contract, including real worker scheduling."""
import csv
import io
import json
from pathlib import Path
import time

import pytest

from ldm_tts.hub.client import HubClient, SimulationTools
from ldm_tts.hub.server import running
from ldm_tts.hub.service import preset
from ldm_tts.hub.demo import wait_for


@pytest.fixture
def hub(tmp_path):
    with running(tmp_path/"hub", token="test-token") as (service, server):
        client = HubClient(server.url, "test-token")
        yield service, client, tmp_path


def register(client, root, sid="s1"):
    path = root/sid
    path.mkdir(exist_ok=True)
    client.request("POST", "/api/v1/sessions/register", {"id": sid, "run_dir": str(path)})
    return path


def spec(number=1, sequence=None):
    return {"candidate_id": f"c{number}", "sequence": sequence or "ACDEFGHIKLMNPQRSTVWY"*3,
            "target_construct_id": "target-v1", "round": number,
            "conditions": {"construct": "mature-v1", "protocol": "binding-v1"}}


def submit(client, eid, sid="s1", compute=False, candidate=None):
    candidate = candidate or spec()
    if not compute:
        candidate = {**candidate, "assay": "supernatant_binding"}
    body = {"campaign_id": sid+(".compute" if compute else ""), "kind": "minibinder.compute" if compute else "minibinder.assay",
            "kind_version": "1", "spec": candidate}
    return client.request("PUT", f"/v1/experiments/{eid}", body)


def settled(client, eid):
    return wait_for(client, lambda: (r if (r := client.request("GET", f"/v1/experiments/{eid}"))["state"] in
                                    {"SUCCEEDED", "FAILED", "CANCELED"} else None), timeout=30)


def test_mock_switch_freezes_route_and_replays(hub):
    service, c, root = hub
    register(c, root)
    config = preset("mock")
    config["routes"][0]["config"].update(delay_min_s=.3, delay_max_s=.3)
    c.request("POST", "/api/v1/routes/apply", config)
    with pytest.raises(ValueError, match="Mock is disabled"):
        submit(c, "x", compute=True)
    c.request("POST", "/api/v1/mock", {"enabled": True})
    submit(c, "x", compute=True)
    c.request("POST", "/api/v1/mock", {"enabled": False})
    c.request("POST", "/api/v1/routes/apply", preset("live"))
    result = settled(c, "x")
    assert result["result"]["provenance"]["provider"] == "mock.compute"
    assert result["result"]["provenance"]["is_mock"] is True
    assert submit(c, "x", compute=True)["state"] == "SUCCEEDED"
    with pytest.raises(ValueError, match="not configured"):
        submit(c, "y", compute=True)


def test_compute_cache_and_config_isolation(hub):
    service, c, root = hub
    for sid in ("s1", "s2"):
        register(c, root, sid)
    c.request("POST", "/api/v1/routes/apply", preset("mock"))
    c.request("POST", "/api/v1/mock", {"enabled": True})
    for sid in ("s1", "s2"):
        submit(c, sid+".x", sid, compute=True)
    a, b = settled(c, "s1.x"), settled(c, "s2.x")
    assert a["result"]["execution_id"] == b["result"]["execution_id"]
    assert service.store.row("SELECT SUM(executions) AS n FROM hub_jobs")["n"] == 1
    config = preset("mock")
    config["routes"][0]["config"]["seed"] = 43
    c.request("POST", "/api/v1/routes/apply", config)
    submit(c, "different-config", compute=True)
    assert settled(c, "different-config")["result"]["execution_id"] != a["result"]["execution_id"]


def test_arbitrary_external_count_and_shared_fanout(hub):
    service, c, root = hub
    for sid in ("s1", "s2"):
        register(c, root, sid)
    ids = []
    for n in range(45):
        sid = "s1" if n%2 else "s2"
        eid = f"e{n}"
        submit(c, eid, sid, candidate=spec(n+1))
        ids.append(eid)
    assert len(c.request("GET", "/api/v1/requests")["items"]) == 45
    exported = c.request("POST", "/api/v1/export", {"batch_id": "b1", "experiment_ids": ids, "dedup": True})
    assert exported["sample_count"] == 1
    c.request("POST", "/api/v1/mock", {"enabled": True})
    text = c.request("POST", "/api/v1/batches/b1/mock-csv", {})
    text = text.replace(",true\n", ",\n")  # Omitting the client marker cannot turn a server fixture real.
    payload = {"batch_id": "b1", "text": text}
    assert c.request("POST", "/api/v1/imports/preview", payload)["valid"]
    assert c.request("POST", "/api/v1/imports/commit", payload)["committed"]
    assert all(row["status"] == "duplicate" for row in c.request("POST", "/api/v1/imports/commit", payload)["rows"])
    for eid in ids:
        result = settled(c, eid)["result"]
        assert result["source"] == "mock"
        assert result["receipt"]["details"]["hub"]["shared"]
    assert service.store.row("SELECT COUNT(*) AS n FROM hub_receipts")["n"] == 45


def test_partial_import_and_atomic_rejection(hub):
    service, c, root = hub
    register(c, root)
    for eid in ("a", "b"):
        submit(c, eid)
    b = c.request("POST", "/api/v1/export", {"batch_id": "b", "experiment_ids": ["a", "b"], "dedup": False})
    assert b["sample_count"] == 2
    samples = b["manifest"]["samples"]
    text = "cro_sample_id,outcome,binding_detected\n"+samples[0]["cro_sample_id"]+",valid,false\n"
    bad = text+"unknown,valid,true\n"
    assert not c.request("POST", "/api/v1/imports/commit", {"batch_id": "b", "text": bad})["committed"]
    assert service.store.row("SELECT COUNT(*) AS n FROM hub_receipts")["n"] == 0
    c.request("POST", "/api/v1/imports/commit", {"batch_id": "b", "text": text})
    assert settled(c, "a")["result"]["receipt"]["measurement"]["binding_detected"] is False
    assert c.request("GET", "/v1/experiments/b")["state"] == "RUNNING"
    conflict = text.replace("false", "true")
    assert not c.request("POST", "/api/v1/imports/commit", {"batch_id": "b", "text": conflict})["valid"]


def test_conditions_and_export_identity(hub):
    _, c, root = hub
    register(c, root)
    submit(c, "a")
    submit(c, "b", candidate={**spec(), "conditions": {"protocol": "other"}})
    body = {"batch_id": "same", "experiment_ids": ["a", "b"]}
    first = c.request("POST", "/api/v1/export", body)
    assert first["sample_count"] == 2
    assert c.request("POST", "/api/v1/export", body)["manifest"] == first["manifest"]
    with pytest.raises(ValueError, match="different frozen"):
        c.request("POST", "/api/v1/export", {**body, "dedup": False})


def test_on_demand_artifacts_and_auth(hub):
    _, c, root = hub
    directory = register(c, root)
    (directory/"session.jsonl").write_text('{"role":"assistant"}\n')
    (directory/"token.json").write_text('"private"')
    files = c.request("GET", "/api/v1/sessions/s1/artifacts")["items"]
    assert [f["path"] for f in files] == ["session.jsonl"]
    assert "assistant" in c.request("GET", "/api/v1/sessions/s1/artifacts?path=session.jsonl")["text"]
    with pytest.raises(ValueError):
        c.request("GET", "/api/v1/sessions/s1/artifacts?path=../other.json")
    with pytest.raises(ValueError, match="401"):
        HubClient(c.url, "wrong").request("GET", "/api/v1/requests")


def test_persistent_request_survives_restart(tmp_path):
    with running(tmp_path/"hub") as (_, server):
        c = HubClient(server.url)
        register(c, tmp_path)
        c.request("POST", "/api/v1/mock", {"enabled": True})
        config = preset("mock")
        config["routes"][0]["config"].update(delay_min_s=1, delay_max_s=1)
        c.request("POST", "/api/v1/routes/apply", config)
        submit(c, "pending", compute=True)
        time.sleep(.1)
    with running(tmp_path/"hub") as (service, server):
        c = HubClient(server.url)
        assert settled(c, "pending")["state"] == "SUCCEEDED"
        assert submit(c, "pending", compute=True)["state"] == "SUCCEEDED"
        assert service.store.row("SELECT SUM(executions) AS n FROM hub_jobs")["n"] == 1


def test_mock_timeout_and_failure(hub):
    _, c, root = hub
    register(c, root)
    c.request("POST", "/api/v1/mock", {"enabled": True})
    config = preset("mock")
    config["routes"][0]["config"].update(delay_min_s=1, delay_max_s=1, timeout_s=.05)
    c.request("POST", "/api/v1/routes/apply", config)
    submit(c, "timeout", compute=True)
    assert settled(c, "timeout")["failure"]["class"] == "timeout"


def test_task_registration_preflight_and_specific_routes(hub):
    service, c, root = hub
    task = c.request("GET", "/api/v1/tasks")["items"][0]
    assert task["task"] == "minibinder"
    requirement = {"task": "minibinder", "version": "1", "target": "target-v1",
                   "required": ["supernatant_binding"], "optional": ["compute.score"]}
    report = c.request("POST", "/api/v1/tasks/check", requirement)
    assert report["ready"] and not report["evaluations"][1]["available"]
    required = {**requirement, "required": ["compute.score"]}
    path = root/"unavailable"
    path.mkdir()
    with pytest.raises(ValueError, match="Required evaluations unavailable"):
        c.request("POST", "/api/v1/sessions/register", {"id": "unavailable", "run_dir": str(path),
                                                        "requirements": required})
    with pytest.raises(ValueError, match="Required evaluations unavailable"):
        c.request("POST", "/api/v1/sessions/create", {"id": "not-created", "preset": "mock-ldm"})
    assert not (service.data_dir/"sessions"/"not-created").exists()
    config = preset("hybrid")
    config["routes"].append({"evaluation": "compute.score", "target": "blocked-target", "provider": "unconfigured"})
    c.request("POST", "/api/v1/routes/apply", config)
    c.request("POST", "/api/v1/mock", {"enabled": True})
    assert c.request("POST", "/api/v1/tasks/check", required)["ready"]
    assert not c.request("POST", "/api/v1/tasks/check", {**required, "target": "blocked-target"})["ready"]
    assert not c.request("POST", "/api/v1/tasks/check", {**required, "required": ["unknown"]})["ready"]


def test_multiplate_conditions_and_legacy_cli_wrappers(hub, capsys, monkeypatch):
    from tasks.minibinder.feedback.__main__ import main
    _, c, root = hub
    monkeypatch.setenv("LDM_HUB_TOKEN", "test-token")
    register(c, root)
    ids = [f"plate-{n}" for n in range(97)]
    for eid in ids:
        submit(c, eid)
    body = {"batch_id": "multi", "experiment_ids": ids, "dedup": False, "plate96": True}
    rows = c.request("POST", "/api/v1/export", body)["manifest"]["samples"]
    assert len({r["plate_id"] for r in rows}) == 2
    assert rows[95]["well"] == "H12" and rows[96]["well"] == "A01"
    submit(c, "alias")
    assert main(["export-cro", "--hub-url", c.url, "--batch-id", "alias", "--experiment-id", "alias"]) == 0
    alias = c.request("GET", "/api/v1/batches/alias")["manifest"]["samples"][0]
    file = root/"results.csv"
    file.write_text("cro_sample_id,outcome,binding_detected\n"+alias["cro_sample_id"]+",valid,false\n")
    assert main(["import-cro", "--hub-url", c.url, "--batch-id", "alias", "--commit", str(file)]) == 0
    assert settled(c, "alias")["result"]["source"] == "wet"


def test_missing_retry_and_incompatible_score_snapshots(hub):
    from tasks.minibinder.core.schedule import Schedule
    service, c, root = hub
    register(c, root)
    c.request("POST", "/api/v1/mock", {"enabled": True})
    config = preset("mock")
    config["routes"][0]["config"].update(missing_rate=1, transient_failures=1)
    c.request("POST", "/api/v1/routes/apply", config)
    submit(c, "missing", compute=True)
    assert settled(c, "missing")["result"]["status"] == "unavailable"
    assert service.store.row("SELECT SUM(executions) AS n FROM hub_jobs")["n"] == 1
    tools = SimulationTools(root/"tools.json", client=c, session_id="s1", target="target-v1",
                            schedule=Schedule((("supernatant_binding", 1),)))
    tools.register([{"candidate_id": cid, "sequence": seq, "round": 1}
                    for cid, seq in (("one", "A"*40), ("two", "G"*40))])
    first = tools.submit(["one"])["jobs"][0]["job_id"]
    settled(c, first)
    c.request("POST", "/api/v1/routes/apply", preset("mock"))
    second = tools.submit(["two"])["jobs"][0]["job_id"]
    settled(c, second)
    with pytest.raises(ValueError, match="incompatible"):
        tools.freeze(1)


def test_managed_session_stop_preserves_pending_requests(hub):
    service, c, root = hub
    c.request("POST", "/api/v1/mock", {"enabled": True})
    c.request("POST", "/api/v1/routes/apply", preset("hybrid"))
    c.request("POST", "/api/v1/sessions/create", {"id": "managed", "preset": "mock-pure", "rounds": 1,
                                                "quota": 1, "pool_size": 2})
    try:
        wait_for(c, lambda: any(r["kind"] == "minibinder.assay" for r in
                                c.request("GET", "/api/v1/requests?session_id=managed")["items"]), timeout=30)
        with pytest.raises(ValueError, match="already exists"):
            c.request("POST", "/api/v1/sessions/create", {"id": "managed", "preset": "mock-pure"})
        c.request("POST", "/api/v1/sessions/managed/stop", {})
        status = service.data_dir/"sessions"/"managed"/"hub-status.json"
        wait_for(c, lambda: status.exists() and json.loads(status.read_text())["state"] == "stopped", timeout=15)
        pending = [r for r in c.request("GET", "/api/v1/requests?session_id=managed")["items"] if r["kind"] == "minibinder.assay"]
        assert len(pending) == 1 and pending[0]["state"] == "RUNNING"
        register(c, root, "external")
        with pytest.raises(ValueError, match="does not own"):
            c.request("POST", "/api/v1/sessions/external/stop", {})
    finally:
        c.request("POST", "/api/v1/sessions/managed/stop", {})
        child = service.children.get("managed")
        if child:
            child.wait(timeout=20)


def test_cro_map_and_conditions_are_validated_before_commit(hub):
    _, c, root = hub
    register(c, root)
    submit(c, "a")
    sample = c.request("POST", "/api/v1/export", {"batch_id": "b", "experiment_ids": ["a"]})["manifest"]["samples"][0]
    mapping = {"assay": "supernatant_binding", "assay_protocol": "binding-v1",
               "columns": {"cro_sample_id": "sample", "outcome": "outcome", "binding_detected": "binding"}}
    text = "sample,outcome,binding\n"+sample["cro_sample_id"]+",valid,false\n"
    payload = {"batch_id": "b", "text": text, "column_map": mapping}
    with pytest.raises(ValueError, match="JSON booleans"):
        c.request("POST", "/api/v1/imports/commit", {**payload, "column_map": {**mapping, "binding_map": {"false": "false"}}})
    assert not c.request("POST", "/api/v1/imports/commit", {**payload,
                        "column_map": {**mapping, "assay_protocol": "incomparable-v2"}})["committed"]
    assert c.request("POST", "/api/v1/imports/commit", payload)["committed"]
    assert settled(c, "a")["result"]["receipt"]["measurement"]["binding_detected"] is False


def test_mock_missing_assay_times_out_and_bounds_are_not_exact(hub):
    _, c, root = hub
    register(c, root)
    c.request("POST", "/api/v1/mock", {"enabled": True})
    config = preset("mock")
    config["routes"][1]["config"].update(missing_rate=1, timeout_s=.1)
    c.request("POST", "/api/v1/routes/apply", config)
    submit(c, "missing-assay")
    assert settled(c, "missing-assay")["failure"]["class"] == "timeout"
    c.request("POST", "/api/v1/routes/apply", preset("hybrid"))
    body = {"campaign_id": "s1", "kind": "minibinder.assay", "kind_version": "1",
            "spec": {**spec(), "assay": "purified_affinity"}}
    c.request("PUT", "/v1/experiments/affinity", body)
    sample = c.request("POST", "/api/v1/export", {"batch_id": "affinity", "experiment_ids": ["affinity"]})["manifest"]["samples"][0]
    text = "cro_sample_id,outcome,kd_value,kd_unit,kd_relation\n"+sample["cro_sample_id"]+",valid,100,nM,gt\n"
    assert c.request("POST", "/api/v1/imports/commit", {"batch_id": "affinity", "text": text})["committed"]
    settled(c, "affinity")
    group = next(g for g in c.request("GET", "/api/v1/comparisons")["groups"] if g["evaluation"] == "purified_affinity")
    assert group["exact_kd_molar"] == [] and group["rounds"] == {} and len(group["bounded_kd"]) == 1


def test_stop_while_computing_and_external_cannot_claim_ownership(hub):
    service, c, root = hub
    c.request("POST", "/api/v1/mock", {"enabled": True})
    config = preset("mock")
    config["routes"][0]["config"].update(delay_min_s=5, delay_max_s=5)
    c.request("POST", "/api/v1/routes/apply", config)
    c.request("POST", "/api/v1/sessions/create", {"id": "computing", "preset": "mock-pure",
                                                "rounds": 1, "quota": 1, "pool_size": 2})
    try:
        wait_for(c, lambda: c.request("GET", "/api/v1/requests?session_id=computing")["items"], timeout=30)
        c.request("POST", "/api/v1/sessions/computing/stop", {})
        status = service.data_dir/"sessions"/"computing"/"hub-status.json"
        wait_for(c, lambda: status.exists() and json.loads(status.read_text())["state"] == "stopped", timeout=10)
        path = root/"external"
        path.mkdir()
        c.request("POST", "/api/v1/sessions/register", {"id": "external", "run_dir": str(path), "config": {"managed": True}})
        with pytest.raises(ValueError, match="does not own"):
            c.request("POST", "/api/v1/sessions/external/stop", {})
    finally:
        c.request("POST", "/api/v1/sessions/computing/stop", {})
        child = service.children.get("computing")
        if child:
            child.wait(timeout=20)


def test_client_reconnects_to_same_hub_after_restart(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    with running(tmp_path/"hub") as (_, server):
        url, port = server.url, server.server_address[1]
        register(HubClient(url), tmp_path)
    client = HubClient(url, reconnect_seconds=10)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(client.request, "GET", "/api/v1/sessions/s1")
        time.sleep(.15)
        with running(tmp_path/"hub", port=port):
            assert future.result(timeout=12)["id"] == "s1"
