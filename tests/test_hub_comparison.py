"""Measurement statistics must reflect public receipts, not hidden oracle scores."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from ldm_tts.hub.comparison import rounds


def row(eid, *, session="gp", assay="purified_affinity", number=4, kd=None,
        binding=None, state="SUCCEEDED", outcome="valid", mid=None, config=None):
    provenance = dict(provider="simulator", provider_version="1", config=config or {},
                      is_mock=True, measurement_id=mid or eid)
    measurement = {"binding_detected": binding} if binding is not None else {
        "kd": kd or {"relation": "eq", "value": 0.1, "unit": "uM"}}
    return dict(session_id=session, experiment_id=eid, state=state, provenance=provenance,
                spec=dict(assay=assay, round=number, target_construct_id="target", conditions={},
                          candidate_id=eid, sequence="ACDE"*15),
                result=dict(hidden_prodigy_kd=123, receipt=dict(
                    outcome=outcome, sample_id="sample-"+eid, measurement=measurement,
                    details=dict(hub=provenance, hidden_probability=.8))))


def query(rows, selected=None):
    return rounds(SimpleNamespace(requests=lambda: rows), selected or ["gp", "agent"])


def test_rounds_dedup_units_bounds_and_hidden_isolation():
    a=row("a")
    duplicate=deepcopy(a)
    duplicate["experiment_id"]="retry"
    records=[a, duplicate, row("replicate"), row("bound", kd=dict(relation="lt", value=3, unit="nM")),
             row("interval", kd=dict(relation="interval", lower=1, upper=3, unit="uM")),
             row("wait", state="RUNNING"), row("qc", outcome="qc_failed"),
             row("cancel", state="CANCELED"), row("excluded", session="other")]
    result=query(records)
    g=result["groups"][0]
    assert len(result["groups"])==1
    assert g["rounds"]["4"]==dict(requests=8, valid=4, positive=0, pending=1, failed=2,
                                  duplicates=1, exact=2, bounded=2)
    assert g["measurements"][0]["kd_nm"]["value"]==pytest.approx(100)
    assert g["measurements"][-1]["kd_nm"]["lower"]==pytest.approx(1000)
    assert "hidden" not in str(result)
    assert query(records, ["none"])["groups"]==[]


def test_binary_zero_pending_and_comparable_sessions():
    records=[row("no", assay="supernatant_binding", number=1, binding=False),
             row("yes", assay="supernatant_binding", number=1, binding=True),
             row("wait", assay="supernatant_binding", number=2, state="QUEUED"),
             row("other", session="agent", assay="supernatant_binding", number=1, binding=False),
             row("protocol2", session="agent", assay="supernatant_binding", number=1,
                 binding=False, config={"threshold":3})]
    groups=query(records)["groups"]
    assert groups[0]["facet_id"]==groups[1]["facet_id"]!=groups[2]["facet_id"]
    assert groups[0]["rounds"]["1"]["positive"]==1
    assert groups[0]["rounds"]["2"]["valid"]==0
    assert groups[1]["rounds"]["1"]["valid"]==1
    assert groups[1]["rounds"]["1"]["positive"]==0


def test_session_query_requires_array():
    with pytest.raises(ValueError, match="array"):
        rounds(SimpleNamespace(requests=lambda: []), "gp")


def test_management_route_keeps_legacy_summary_and_filters_rounds():
    import json
    from ldm_tts.hub.server import Handler
    records=[row("a"),row("b",session="agent")]
    for r in records:
        r["kind"]="minibinder.assay"
    hub=SimpleNamespace(requests=lambda:records,adapter=SimpleNamespace(COMPUTE="minibinder.compute"))
    handler=SimpleNamespace(server=SimpleNamespace(service=hub))
    result=Handler.manage(handler,"GET",["comparisons"],
                          {"view":"rounds","sessions":json.dumps(["agent"])},{})
    assert [g["session_id"] for g in result["groups"]]==["agent"]
    summary=Handler.manage(handler,"GET",["comparisons"],{"view":"summary"},{})
    assert len(summary["groups"])==2
    assert summary["groups"][0]["exact_kd_count"]==1
    assert "measurements" not in summary["groups"][0]


def test_distinct_measurement_ids_survive_across_rounds_and_assays():
    records=[row("q1"),row("q2",number=5),
             row("s1",number=1,assay="supernatant_binding",binding=True)]
    for r in records:
        r["spec"]["candidate_id"]="same-sequence"
    groups=query(records)["groups"]
    assert sum(len(g["measurements"]) for g in groups)==3
    assert groups[0]["rounds"]["5"]["exact"]==1
