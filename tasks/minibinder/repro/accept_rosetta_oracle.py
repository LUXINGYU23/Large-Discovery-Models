"""Verify the three scorer routes and both simulated assays on one existing complex."""

import argparse
import json
import shutil
import time
from pathlib import Path

from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.hub.client import HubClient, SimulationTools
from ldm_tts.hub.server import running
from tasks.minibinder.core.schedule import Schedule
from tasks.minibinder.feedback.contracts import AFFINITY, FAST
from tasks.minibinder.structure_provider import load_fold, load_profile

from tasks.minibinder.repro.accept_hub_structure_tools import wait


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate(args):
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    profile = read(args.profile)
    target = profile["target"]
    native, = read(args.fixture)
    chains = {tuple(x["proteinChain"]["id"]): x["proteinChain"]["sequence"] for x in native["sequences"]}
    if chains[("A",)] != profile["target_sequence"]:
        raise ValueError("fixture target does not match the profile")
    candidate = {"candidate_id": "reference", "round": 1, "sequence": chains[("B",)]}
    routes = read(args.routes)
    for route in routes["routes"]:
        route.update(target=target, config={**route["config"], "profile": str(args.profile.resolve())})
    sid = "rosetta-smoke"
    hub_dir = root / "hub"
    cached = read(args.fold_manifest)
    isolated = hub_dir / "compute" / "artifacts" / "esmfold2" / args.fold_manifest.parent.name
    shutil.copytree(Path(cached["value"]), isolated / "prediction")
    atomic_json_write(isolated / "completed.json", {**cached, "value": str(isolated / "prediction")})
    p, assets = load_profile(args.profile, target)
    spec = {**candidate, "target_construct_id": target}
    structure_id, _, _, _ = load_fold(isolated.parents[1], spec, p, assets, isolated.name)

    with running(hub_dir, compute_workers=1) as (_, server):
        client = HubClient(server.url, "")
        client.request("POST", "/api/v1/routes/apply", routes)
        client.request("POST", "/api/v1/sessions/register",
                       {"id": sid, "run_dir": str(root), "requirements": {"task": "minibinder", "target": target,
                        "required": [r["evaluation"] for r in routes["routes"]]}})
        tools = SimulationTools(root / "tool-state.json", client=client, session_id=sid, target=target,
                                schedule=Schedule(((FAST, 1), (AFFINITY, 1))))
        tools.register([candidate])
        score = tools.dispatch("simulate_binding", {"candidate_ids": ["reference"]})
        score = wait(client, score["request_id"], 90)
        predicted = tools.dispatch("predict_affinity", {"structure_ids": [score["structure_id"]]})
        predicted = wait(client, predicted["request_id"], 90)
        if score["structure_id"] != structure_id or predicted["structure_id"] != structure_id:
            raise RuntimeError("the public routes used different structures")
        assert tools.freeze(1)["scores"] == {candidate["sequence"]: score["compute_score"]}
        results = {}
        for number, assay in enumerate((FAST, AFFINITY), 1):
            eid = f"{sid}-assay-{number}"
            path = f"/v1/experiments/{eid}"
            body = {"campaign_id": sid, "kind": "minibinder.assay", "kind_version": "1",
                    "spec": {**spec, "round": number, "assay": assay}}
            client.request("PUT", path, body)
            print(f"Accepted {assay}", flush=True)
            start = time.monotonic()
            while True:
                row = client.request("GET", path)
                if row["state"] == "SUCCEEDED":
                    break
                if row["state"] in {"FAILED", "CANCELED"} or time.monotonic() - start > args.timeout:
                    raise RuntimeError(f"{assay} did not complete: {row['state']} {row.get('failure')}")
                time.sleep(1)
            result = row["result"]
            assert result["source"] == "mock" and result["receipt"]["details"]["hub"]["is_mock"]
            assert result["receipt"]["details"]["reused_structure"]
            assert result["receipt"]["details"]["reused_oracle_score"] == (number == 2)
            assert client.request("PUT", path, body)["result"] == result
            results[assay] = {"experiment_id": eid, **result["receipt"]["measurement"]}
            print(f"Completed {assay}", flush=True)
        manifests = list((hub_dir / "oracle-private" / "artifacts").glob("rosetta/*/completed.json"))
        manifest, = manifests
        oracle = read(manifest)
        blocked = f"/api/v1/sessions/{sid}/artifacts?path={manifest.relative_to(root).as_posix()}"
        try:
            client.request("GET", blocked)
        except ValueError as exc:
            if "HTTP 422" not in str(exc):
                raise
        else:
            raise RuntimeError("private oracle artifact is browsable")
        visible = [client.request("GET", f"/api/v1/sessions/{sid}/artifacts"), score, predicted, tools.frozen(1),
                   client.request("GET", f"/api/v1/requests?session_id={sid}")]
        assert "dG_separated" not in json.dumps(visible)
        report = {"target": target, "structure_id": structure_id,
            "mock_receipts": results, "official_ipsae": score["compute_score"],
            "prodigy_predicted_kd_molar": predicted["affinity_prediction"]["kd_molar"],
            "score_executions": 1, "oracle_cache_hits": 1, "score_visible_to_agent": False,
            "rosetta_elapsed_s": oracle["execution"]["elapsed_s"]}
        atomic_json_write(hub_dir / "oracle-private" / "acceptance.json", {**report, "oracle": oracle})
        atomic_json_write(root / "acceptance.json", report)
        artifacts = client.request("GET", f"/api/v1/sessions/{sid}/artifacts")["items"]
        assert all("oracle-private" not in row["path"] for row in artifacts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "fixture", "fold-manifest", "routes", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--timeout", type=float, default=1000)
    validate(parser.parse_args())


if __name__ == "__main__":
    main()
