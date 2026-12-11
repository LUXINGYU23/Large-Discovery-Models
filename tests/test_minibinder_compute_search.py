import pytest

from ldm_tts.hub.client import SimulationTools
from ldm_tts.hub.service import preset
from tasks.minibinder.core.compute_search import ComputeSearch
from tasks.minibinder.core.schedule import Schedule
from test_hub import hub


def test_harness_batches_share_router_and_replay_without_new_job(hub):
    service, client, root = hub
    client.request("POST", "/api/v1/routes/apply", {**preset("mock"), "mock_enabled": True})
    plan = [{"batches": 1, "size": 2}, {"batches": 1, "size": 1}]
    schedule = Schedule.load(None, 2)
    for sid in ("search-a", "search-b"):
        run_dir = root / sid
        run_dir.mkdir()
        client.request("POST", "/api/v1/sessions/register", {"id": sid, "run_dir": str(run_dir),
                       "config": {"target": "fixture", "compute_screen_budget": 2, "compute_search_plan": plan}})
        tools = SimulationTools(root / f"{sid}.json", client=client, session_id=sid,
                                target="fixture", schedule=schedule)
        tools.register([{"candidate_id": k, "sequence": a * 40, "round": 1}
                        for k, a in (("a", "A"), ("c", "C"))])
        ledger = root / f"{sid}-batches.json"
        search = ComputeSearch(ledger, plan, tools)
        with pytest.raises(ValueError, match="exactly 2"):
            search.authorize(1, ["a"])
        search.authorize(1, ["a", "c"])
        tools.submit(["a", "c"])
        service.run_until_idle()
        assert search.ready(1)
        restored = ComputeSearch(ledger, plan, tools)
        restored.authorize(1, ["a", "c"])
        tools.submit(["a", "c"])
        assert restored.public_catalog(2, ["A" * 40])["c"]["round"] == 2
        assert "a" not in restored.public_catalog(2, ["A" * 40])
        tools.freeze(1)
        tools.register([{"candidate_id": "extra", "sequence": "G" * 40, "round": 2}])
        tools.register([{"candidate_id": "extra2", "sequence": "T" * 40, "round": 2}])
        tools.submit(["extra"])
        with pytest.raises(ValueError, match="HTTP 429"):
            tools.submit(["extra2"])
    rows = [r for r in service.requests() if r["spec"]["round"] == 1]
    assert len(rows) == 4
    assert len({r["provenance"]["execution_id"] for r in rows}) == 2
    assert sum(r["provenance"]["cache_hit"] for r in rows) == 2
