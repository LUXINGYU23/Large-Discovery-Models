"""Workflow semantics do not depend on whether evaluation is compute or assay."""
import json
import pytest
from test_hub import hub, register, spec, submit, settled, set_mock
from ldm_tts.hub.service import preset


def test_manual_compute_and_automatic_assay(hub):
    service, c, root = hub
    register(c, root)
    config = preset("mock")
    config.update(mock_enabled=True)
    config["routes"][0] = {"evaluation":"compute.score","provider":"manual.external",
                           "destination":"Software","feedback_source":"simulated"}
    c.request("POST", "/api/v1/routes/apply", config)
    submit(c,"manual",compute=True)
    submit(c,"automatic")
    settled(c,"automatic")
    assert c.request("GET","/api/v1/requests/manual")["workflow"]["waiting_for"]=="administrator_selection"
    assert c.request("GET","/api/v1/admin/todos")["request_count"]==1
    b=c.request("POST","/api/v1/export",{"batch_id":"software","experiment_ids":["manual"]})
    assert c.request("GET","/api/v1/requests/manual")["workflow"]["waiting_for"]=="administrator_send"
    c.request("POST","/api/v1/batches/software/mark-sent",{})
    assert c.request("GET","/api/v1/requests/manual")["workflow"]["state"]=="awaiting_feedback"
    sid=b["manifest"]["samples"][0]["cro_sample_id"]
    text=f"cro_sample_id,outcome,compute_score,unit,direction\n{sid},completed,0.2,score,maximize\n"
    c.request("POST","/api/v1/imports/commit",{"batch_id":"software","text":text})
    result=settled(c,"manual")["result"]
    assert result["compute_score"]==.2 and result["provenance"]["is_mock"]
    assert c.request("GET","/api/v1/requests/manual")["workflow"]["state"]=="feedback_received"
    assert c.request("GET","/api/v1/admin/todos")["request_count"]==0


def test_destination_split_preview_and_replay(hub):
    _,c,root=hub
    register(c,root)
    config=preset("live")
    config["routes"].append({"evaluation":"supernatant_binding","target":"second","provider":"manual.external","destination":"Other partner"})
    c.request("POST","/api/v1/routes/apply",config)
    submit(c,"a")
    submit(c,"b",candidate={**spec(),"target_construct_id":"second"})
    body={"batch_id":"group","experiment_ids":["a","b"]}
    assert len(c.request("POST","/api/v1/handoffs/preview",body)["items"])==2
    assert c.request("GET","/api/v1/admin/todos")["request_count"]==2
    first=c.request("POST","/api/v1/handoffs/export",body)
    assert first==c.request("POST","/api/v1/handoffs/export",body)
    assert c.request("GET","/api/v1/admin/todos")["pending_send_count"]==2
    with pytest.raises(ValueError,match="410"):
        c.request("POST","/api/v1/mock",{"enabled":True})
    with pytest.raises(ValueError,match="404"):
        c.request("POST","/api/v1/batches/group-1/mock-csv",{})


def test_config_freezes_delivery_and_manual_wait_does_not_use_compute_pool(hub):
    service,c,root=hub
    register(c,root)
    config=preset("mock")
    config.update(mock_enabled=True)
    config["routes"][0]={"evaluation":"compute.score","provider":"manual.external","destination":"Software"}
    c.request("POST","/api/v1/routes/apply",config)
    for i in range(8): submit(c,f"manual-{i}",compute=True)
    c.request("POST","/api/v1/routes/apply",{**preset("mock"),"mock_enabled":True})
    submit(c,"auto",compute=True)
    assert settled(c,"auto")["state"]=="SUCCEEDED"
    assert c.request("GET","/api/v1/admin/todos")["request_count"]==8
    assert c.request("GET","/api/v1/requests/manual-0")["workflow"]["delivery"]=="manual"
