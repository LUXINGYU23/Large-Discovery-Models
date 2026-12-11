"""Check hidden PRODIGY with modeled and fixed Campaigns on a cached complex."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.hub.client import HubClient, SimulationTools
from ldm_tts.hub.demo import wait_for
from ldm_tts.hub.server import running
from tasks.minibinder.core.schedule import Schedule
from tasks.minibinder.feedback.contracts import AFFINITY, FAST
from tasks.minibinder.prodigy_oracle import PKD_NOISE, quantitative
from tasks.minibinder.hub_adapter import draw
from tasks.minibinder.structure_provider import load_fold, load_profile


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate(args):
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    target = read(args.profile)["target"]
    profile, assets = load_profile(args.profile, target)
    fixture, = read(args.fixture)
    chains = {tuple(row["proteinChain"]["id"]): row["proteinChain"]["sequence"] for row in fixture["sequences"]}
    if chains[("A",)] != profile["target_sequence"]:
        raise ValueError("fixture target does not match the profile")
    candidate = {"candidate_id": "reference", "sequence": chains[("B",)], "round": 1}
    spec = {**candidate, "target_construct_id": target}

    cache = read(args.fold_manifest)
    hub_dir = root / "hub"
    shared = hub_dir / "compute" / "artifacts"
    copied = shared / "esmfold2" / args.fold_manifest.parent.name
    shutil.copytree(Path(cache["value"]), copied / "prediction")
    atomic_json_write(copied / "completed.json", {**cache, "value": str(copied / "prediction")})
    structure_id, _, _, _ = load_fold(shared, spec, profile, assets, copied.name)
    routes = read(args.routes)
    for route in routes["routes"]:
        route.update(target=target, config={**route["config"], "profile": str(args.profile.resolve())})
    atomic_json_write(root / "schedule.json", [{"assay": FAST, "quota": 1}])
    atomic_json_write(root / "panel.json", [candidate])
    atomic_json_write(root / "model.json", {"model": "shared", "kernel": "kmer"})

    with running(hub_dir, compute_workers=1) as (hub, server):
        client = HubClient(server.url, "")
        client.request("POST", "/api/v1/routes/apply", routes)
        labels, scores = {}, {}
        for method in ("ldm", "fixed"):
            sid = f"hidden-prodigy-{method}"
            directory = root / sid
            command = [sys.executable, "-m", "tasks.minibinder.ldm_task.procedure", "--backend", "wet",
                       "--campaign-id", sid, "--out-dir", str(directory), "--hub-url", server.url,
                       "--method", method, "--target-construct", target, "--candidates", str(root / "panel.json"),
                       "--schedule", str(root / "schedule.json"), "--wait-seconds", "60"]
            if method == "ldm":
                command.extend(["--model-config", str(root / "model.json"), "--fast-acquisition", "positivity"])
            env = {key: value for key, value in os.environ.items() if key not in {"LDM_HUB_TOKEN", "LDM_HUB_TOKEN_FILE"}}
            with (root / f"{method}.log").open("wb") as log:
                subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
            summary = read(directory / "summary.json")
            assert summary["valid_measurements"] == summary["observations"] == 1
            rows = client.request("GET", f"/api/v1/requests?session_id={sid}")["items"]
            assay, = [row for row in rows if row["kind"] == "minibinder.assay"]
            result = assay["result"]
            assert result["source"] == "mock" and result["receipt"]["details"]["hub"]["provider"] == "mock.prodigy"
            measurement = result["receipt"]["measurement"]
            assert set(measurement) == {"binding_detected"} and type(measurement["binding_detected"]) is bool
            labels[method] = measurement["binding_detected"]
            if method == "ldm":
                snapshot = read(directory / "hub-tools.json")["snapshots"]["1"]["scores"]
                score, = [row["result"] for row in rows if row["kind"] == "minibinder.compute"]
                assert score["structure_id"] == structure_id and snapshot == {candidate["sequence"]: score["compute_score"]}
                scores[method] = score["compute_score"]
            print(f"{method} consumed a valid simulated receipt", flush=True)

        assert labels["ldm"] == labels["fixed"]
        sid = "hidden-prodigy-ldm"
        agent_tools = SimulationTools(root / sid / "hub-tools.json", client=client, session_id=sid, target=target,
                                      schedule=Schedule(((FAST, 1),)))
        public_job, = agent_tools.dispatch("simulate_binding", {"candidate_ids": ["reference"]})["jobs"]
        assert public_job["compute_score"] == scores["ldm"]
        url = "/v1/experiments/replay-probe"
        body = {"campaign_id": sid, "kind": "minibinder.assay", "kind_version": "1",
                "spec": {**spec, "assay": FAST}}
        client.request("PUT", url, body)
        def completed():
            current = client.request("GET", url)
            if current["state"] in {"FAILED", "CANCELED"}:
                raise RuntimeError(current["failure"])
            return current if current["state"] == "SUCCEEDED" else None
        row = wait_for(client, completed, timeout=60)
        assert client.request("PUT", url, body)["result"] == row["result"]
        assert row["result"]["receipt"]["measurement"]["binding_detected"] == labels["ldm"]
        quantitative_measurements = []
        quantitative_spec = {**spec, "round": 4, "assay": AFFINITY}
        for method in ("ldm", "fixed"):
            url = f"/v1/experiments/quantitative-probe-{method}"
            body = {"campaign_id": f"hidden-prodigy-{method}", "kind": "minibinder.assay",
                    "kind_version": "1", "spec": quantitative_spec}
            client.request("PUT", url, body)
            row = wait_for(client, completed, timeout=60)
            result = row["result"]
            assert result["source"] == "mock" and result["receipt"]["details"]["hub"]["provider"] == "mock.prodigy"
            assert client.request("PUT", url, body)["result"] == result
            quantitative_measurements.append(result["receipt"]["measurement"])
        try:
            client.request("PUT", "/api/v1/tool-requests/blocked-affinity", {
                "session_id": sid, "tool": "predict_affinity", "arguments": {"structure_ids": [structure_id]},
            })
        except ValueError as exc:
            if "HTTP 422" not in str(exc):
                raise
        else:
            raise AssertionError("public affinity route is available")
        visible = client.request("GET", "/api/v1/requests")["items"]
        assert all(key not in json.dumps(visible) for key in ("delta_g_kcal_mol", "kd_molar", '"probability"'))
        affinity, = (hub.local_oracle.artifacts / "prodigy").glob("*/completed.json")
        probability, = (hub.local_oracle.artifacts / "detection").glob("*/completed.json")
        quant_config = next(route["config"] for route in routes["routes"] if route["evaluation"] == AFFINITY)
        expected = quantitative(read(affinity)["value"]["prediction"]["kd_molar"],
                                draw(quantitative_spec, quant_config, "prodigy-quantitative").gauss(0, PKD_NOISE))
        assert quantitative_measurements == [expected, expected]
        spec_id = str(affinity.relative_to(hub.local_oracle.directory))
        atomic_json_write(hub.local_oracle.directory / "acceptance.json", {"affinity_result": spec_id,
                          "detection": read(probability)["value"], "affinity": read(affinity)})
        atomic_json_write(root / "acceptance.json", {"target": target, "structure_id": structure_id,
                          "ipSAE": scores, "binding_detected": labels, "receipts_consumed": 2,
                          "quantitative_http_receipts": quantitative_measurements,
                          "private_affinity_executions": 1, "replay_verified": True, "public_affinity_blocked": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "fixture", "fold-manifest", "routes", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    validate(parser.parse_args())


if __name__ == "__main__":
    main()
