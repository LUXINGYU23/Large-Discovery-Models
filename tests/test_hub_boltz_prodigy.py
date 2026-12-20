import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pytest

from tasks.minibinder import boltz_prodigy_oracle as oracle
from tasks.minibinder.feedback.contracts import FAST, AFFINITY
from ldm_tts.hub.local_compute import LocalCompute


@pytest.fixture
def route(tmp_path):
    for name in ("boltz", "prodigy", "boltz2_conf.ckpt"):
        (tmp_path / name).write_text(name)
    p = dict(target="target", target_sequence="A" * 196, boltz=str(tmp_path / "boltz"),
             prodigy=str(tmp_path / "prodigy"), cache=str(tmp_path), boltz_version="2.2.1",
             prodigy_version="2.5.1", temperature_c=25, gpu_pool=[0, 1], seeds=[19, 43, 101],
             recycling_steps=3, sampling_steps=200, timeout_s=300)
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps(p))
    row = dict(evaluation=FAST, target="target", provider=oracle.PROVIDER, delivery="automatic",
               feedback_source="simulated", result_unit="boolean", config={"profile": str(profile)})
    oracle.validate_route(row)
    return row


def test_all_seeds_cached_and_failed_seed_retried_only(tmp_path, monkeypatch, route):
    folds, scores = [], []
    fail = [True]
    def fold(a, seq, p, seed, gpu):
        folds.append(seed)
        if seed == 43 and fail[0]:
            fail[0] = False
            raise RuntimeError("prediction failed")
        (a / "model.cif").write_text(str(seed))
        return dict(directory=str(a), structure_sha256=str(seed))
    def score(a, directory, p):
        seed = int((directory / "model.cif").read_text())
        scores.append(seed)
        return {"prediction": {"kd_molar": {19: 1e-9, 43: 1e-7, 101: 1e-8}[seed]}}
    monkeypatch.setattr(oracle, "run_conformer", fold)
    monkeypatch.setattr(oracle, "run_affinity", score)
    spec = dict(target_construct_id="target", sequence="A" * 40, assay=FAST)
    shared, private = tmp_path / "shared", tmp_path / "private"
    with pytest.raises(RuntimeError, match="prediction failed"):
        oracle.score_reference(shared, private, spec, route)
    assert not list(private.glob("boltz-worst/*/completed.json"))
    _, kd = oracle.score_reference(shared, private, spec, route)
    assert kd == 1e-7
    assert folds == [19, 43, 43, 101] and scores == [19, 43, 101]
    for assay in (FAST, AFFINITY):
        result = oracle.evaluate_receipt(shared, private, {**spec, "assay": assay}, route)
        assert set(result) == {"outcome", "measurement"}
        assert "kd_molar" not in json.dumps(result)
    assert folds == [19, 43, 43, 101]


def test_private_worker_limit_is_atomic(tmp_path, monkeypatch):
    workers = []
    class Worker:
        def poll(self):
            return None
    def spawn(*a, **kw):
        w = Worker()
        workers.append(w)
        return w
    monkeypatch.setattr("ldm_tts.hub.local_compute.subprocess.Popen", spawn)
    local = LocalCompute(tmp_path, shared_artifacts=tmp_path / "shared", max_workers=2)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: local.poll(None, str(i), {}, {"provider": oracle.PROVIDER}), range(8)))
    assert len(workers) == len(local.processes) == 2


def test_weakest_requires_every_valid_score():
    assert oracle.weakest([1e-10, 1e-6, 1e-8]) == 1e-6
    for scores in ([], [1e-8, float("nan")], [0, 1e-8]):
        with pytest.raises(ValueError):
            oracle.weakest(scores)


def test_router_allows_public_affinity_but_not_mismatched_ensemble(tmp_path, route):
    from ldm_tts.hub.server import running
    with running(tmp_path / "hub") as (hub, _):
        public = dict(target="target", evaluation="compute.affinity_prediction", provider="mock.affinity",
                      result_unit="M", config={})
        assert len(hub.validate_routes({"routes": [route, public], "mock_enabled": True})['routes']) == 2
        from experiment_service.service import Problem
        with pytest.raises(Problem, match='not available to this session'):
            hub.structure_owner('test', 'f'*64)  # Private oracle IDs are never registered public structures.
        profile = Path(route["config"]["profile"])
        other = profile.with_name("other.json")
        other.write_text(json.dumps({**json.loads(profile.read_text()), "seeds": [19, 43, 102]}))
        quant = dict(route, evaluation=AFFINITY, result_unit="M", config={"profile": str(other)})
        with pytest.raises(ValueError, match="share the Boltz ensemble"):
            hub.validate_routes({"routes": [route, quant], "mock_enabled": True})
