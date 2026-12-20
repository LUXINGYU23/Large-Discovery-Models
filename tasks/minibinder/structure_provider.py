"""Hub's installed, local ESMFold2 / ipSAE / PRODIGY compute provider."""

import json
import math
import os
import subprocess
import sys
import time
import traceback
from argparse import Namespace
from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp

from experiment_service.file_lock import lock_file
from experiment_service.service import digest
from ldm_tts.engine.run_store import atomic_json_write

from tasks.minibinder.core.structure_scoring import predict_affinity, score_prediction_run
from tasks.minibinder.feedback.contracts import canonical_sequence

UNITS = {"compute.score": "ipSAE", "compute.structure": "structure", "compute.affinity_prediction": "M",
         "compute.ipsae": "ipSAE"}
PROVIDERS = {"local.structure": set(UNITS), "local.ipsae": {"compute.score"},
             "local.prodigy": {"compute.affinity_prediction"}, "local.ipsae_tool": {"compute.ipsae"},
             'local.boltz_structure': {'compute.structure.boltz2'},
             "local.esmfold2_prodigy": {"compute.score"}}


def hash_file(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_profile(path, target):
    profile = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(profile, dict) or profile.get("target") != target:
        raise ValueError("structure profile must match the routed target")
    keys = {"target", "target_sequence", "python", "model_dir", "ipsae_script", "prodigy", "prodigy_version",
            "model_version", "gpu", "gpu_pool", "target_msa", "seed", "loops", "steps", "pae_cutoff", "distance_cutoff",
            "temperature_c", "fold_timeout_s"}
    if profile.keys() - keys:
        raise ValueError("unknown structure profile option")
    config = {"seed": 19, "loops": 20, "steps": 200, "pae_cutoff": 10, "distance_cutoff": 15,
              "temperature_c": 25.0, "fold_timeout_s": 1800, **profile}
    seq = config["target_sequence"]
    if not isinstance(seq, str) or not seq or any(x not in "ACDEFGHIKLMNPQRSTVWY" for x in seq):
        raise ValueError("target construct must be a canonical protein sequence")
    if "model_version" in config and (not isinstance(config["model_version"], str) or not config["model_version"]):
        raise ValueError("model_version is required")
    for key in ("gpu", "seed", "loops", "steps", "pae_cutoff", "distance_cutoff", "fold_timeout_s"):
        if key == 'gpu' and key not in config:
            continue  # CPU-only scoring profiles need no predictor or GPU settings.
        if type(config[key]) is not int or config[key] < int(key not in {"gpu", "seed"}):
            raise ValueError(f"invalid {key}")
    if "gpu_pool" in config:
        pool = config["gpu_pool"]
        if (not isinstance(pool, list) or any(type(device) is not int or device < 0 for device in pool)
                or config["gpu"] not in pool or len(set(pool)) != len(pool)):
            raise ValueError("gpu_pool must contain distinct device indices including gpu")
    if config["seed"] >= 2**32 or not math.isfinite(config["temperature_c"]) or config["temperature_c"] <= -273.15:
        raise ValueError("invalid seed or temperature")
    for key in ("python", "model_dir", "ipsae_script", "target_msa", "prodigy"):
        if key not in config:
            continue
        value = Path(config[key])
        if not value.is_absolute() or not (value.is_dir() if key == "model_dir" else value.is_file()):
            raise ValueError(f"{key} must identify an installed path")
        config[key] = str(value)
    assets = {key: Path(config[key]) for key in ("ipsae_script", "prodigy", "target_msa") if key in config}
    if 'model_dir' in config:
        assets.update({name: Path(config["model_dir"]) / name for name in
                       ("model.safetensors.index.json", "ccd.pkl", "config.json")})
    if bool(config.get("prodigy")) != bool(config.get("prodigy_version")):
        raise ValueError("PRODIGY executable and version must be configured together")
    return config, {key: hash_file(path) for key, path in assets.items()}


def validate_route(row):
    if row['provider'] == 'local.boltz_structure':
        from .public_boltz import validate_route as validate_boltz
        return validate_boltz(row)
    unit = 'pKd' if row['provider'] == 'local.esmfold2_prodigy' else UNITS.get(row['evaluation'])
    if (row["evaluation"] not in PROVIDERS[row["provider"]] or row["target"] == "*" or row["delivery"] != "automatic" or
            row["feedback_source"] != "external" or row["result_unit"] != unit):
        raise ValueError("local structure providers require a compatible evaluation, named target and result unit")
    cfg = row["config"]
    if not isinstance(cfg, dict) or "profile" not in cfg or cfg.keys() - {"profile", "fingerprint"}:
        raise ValueError("local.structure requires an installed profile")
    path = Path(cfg["profile"])
    if not path.is_absolute():
        raise ValueError("profile path must be absolute")
    profile, assets = load_profile(path, row["target"])
    composite = row['provider'] == 'local.esmfold2_prodigy'
    if row['evaluation'] in {'compute.score', 'compute.structure'}:
        missing = {'python', 'model_dir', 'model_version', 'gpu'} - profile.keys()
        if missing:
            raise ValueError('structure prediction profile is missing: ' + ', '.join(sorted(missing)))
    if (row["evaluation"] == "compute.ipsae" or row['evaluation'] == 'compute.score' and not composite) and not profile.get("ipsae_script"):
        raise ValueError("the score route requires ipSAE")
    if (row["evaluation"] == "compute.affinity_prediction" or composite) and not profile.get("prodigy"):
        raise ValueError("the affinity route requires PRODIGY")
    row["config"] = {"profile": str(path), "fingerprint": digest([profile, assets])}


@contextmanager
def stage_lock(path):
    with path.open("a+b") as handle:
        while True:
            try:
                lock_file(handle)
                break
            except BlockingIOError:
                time.sleep(0.1)
        yield


@contextmanager
def prediction_device(base, devices):
    # Installed Hub worker environment, never an Agent-supplied parameter.
    assigned = os.environ.get("LDM_ASSIGNED_GPU")
    if assigned is not None:
        yield int(assigned)
        return
    while True:
        for device in devices:
            with (base / f"gpu-{device}.lock").open("a+b") as handle:
                try:
                    lock_file(handle)
                except BlockingIOError:
                    continue
                yield device
                return
        time.sleep(0.1)


def stage(base, identity, operation, run):
    directory = base / operation / identity
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "completed.json"
    with stage_lock(directory / "run.lock"):
        if manifest.is_file():
            return json.loads(manifest.read_text(encoding="utf-8")), True
        attempt = Path(mkdtemp(prefix="attempt-", dir=directory))
        start = time.monotonic()
        result = run(attempt)
        receipt = {"value": result, "execution": {"id": f"{operation}:{identity}",
                   "stage": operation, "elapsed_s": time.monotonic() - start}}
        atomic_json_write(manifest, receipt)
        return receipt, False


def run_prediction(attempt, spec, p, *, model_loader=None):
    data = [{"name": "hub-complex", "sequences": [{"proteinChain": {"id": [chain], "sequence": sequence}}
            for chain, sequence in (("A", p["target_sequence"]), ("B", canonical_sequence(spec["sequence"])))]}]
    inputs = attempt / "input.json"
    atomic_json_write(inputs, data)
    output = attempt / "prediction"
    if model_loader is not None:
        from tasks.antibody.tools.complex_screening.esmfold2 import predict

        msa = p.get("target_msa")
        predict(inputs, output, p["model_dir"], p["gpu"], p["seed"], p["loops"], p["steps"],
                "A" if msa else None, msa, model_loader=model_loader)
    else:
        argv = [p["python"], "-m", "tasks.antibody.tools.complex_screening.esmfold2", "--input", str(inputs),
                "--out", str(output), "--model-dir", p["model_dir"], "--gpu", str(p["gpu"]),
                "--seed", str(p["seed"]), "--loops", str(p["loops"]), "--steps", str(p["steps"])]
        if p.get("target_msa"):
            argv.extend(["--target-chain", "A", "--target-msa", p["target_msa"]])
        package_root = str(Path(__file__).resolve().parents[2])
        pythonpath = os.pathsep.join(filter(None, (package_root, os.environ.get("PYTHONPATH"))))
        with (attempt / "predictor.log").open("wb") as log:
            subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=p["fold_timeout_s"],
                           env={**os.environ, "PYTHONPATH": pythonpath})
    if not all((output / file).is_file() for file in ("model.cif", "native-confidence.npz", "run.json")):
        raise ValueError("structure prediction is missing required artifacts")
    return str(output)


def run_score(attempt, prediction, p):
    report = score_prediction_run(Namespace(prediction_run=prediction, model="esmfold2",
        model_version=p["model_version"], target_chain="A", binder_chain="B", pae_cutoff=p["pae_cutoff"],
        distance_cutoff=p["distance_cutoff"], ipsae_script=Path(p["ipsae_script"]), plddt=None,
        prodigy=None, dockq=None))
    atomic_json_write(attempt / "scores.json", report)
    return {"scores": report["poses"][0]["scores"], "report": str(attempt / "scores.json")}


def run_affinity(attempt, prediction, p):
    report = predict_affinity(prediction / "model.cif", Namespace(prodigy=Path(p["prodigy"]),
        prodigy_version=p["prodigy_version"], temperature_c=p["temperature_c"], binder_chain="B", target_chain="A"), attempt)
    atomic_json_write(attempt / "affinity.json", report)
    return {"prediction": report, "report": str(attempt / "affinity.json")}


def frozen_profile(spec, route):
    p, assets = load_profile(Path(route["config"]["profile"]), spec["target_construct_id"])
    if digest([p, assets]) != route["config"]["fingerprint"]:
        raise ValueError("deployed structure profile changed; apply a new Hub route")
    return p, assets


def fold_identity(spec, p, assets):
    fold_keys = ("target", "target_sequence", "model_version", "seed", "loops", "steps")
    fold_assets = {k: v for k, v in assets.items() if k not in {"ipsae_script", "prodigy"}}
    return digest([canonical_sequence(spec["sequence"]), {k: p[k] for k in fold_keys}, fold_assets])[7:]


def score_identity(structure_id, p, assets):
    return digest([structure_id, assets["ipsae_script"], p["pae_cutoff"], p["distance_cutoff"]])[7:]


def load_fold(base, spec, p, assets, structure_id=None, *, cached_only=False, resident=None):
    identity = fold_identity(spec, p, assets)
    if structure_id is not None or cached_only:
        if structure_id is not None and structure_id != identity:
            raise ValueError("structure is incompatible with the affinity route")
        marker = base / "esmfold2" / identity / "completed.json"
        if not marker.is_file():
            raise ValueError("registered structure artifact is unavailable")
        folded, reused = json.loads(marker.read_text(encoding="utf-8")), True
    else:
        def predict(attempt):
            if resident is not None:
                gpu, model_loader = resident
                if gpu not in p.get("gpu_pool", (p["gpu"],)):
                    raise ValueError("resident worker device does not match the structure profile")
                return run_prediction(attempt, spec, {**p, "gpu": gpu}, model_loader=model_loader)
            with prediction_device(base, p.get("gpu_pool", (p["gpu"],))) as gpu:
                return run_prediction(attempt, spec, {**p, "gpu": gpu})
        folded, reused = stage(base, identity, "esmfold2", predict)
    prediction = Path(folded["value"])
    if not (prediction / "model.cif").is_file():
        raise ValueError("registered structure file is unavailable")
    return identity, prediction, folded["execution"], reused


def evaluate(base, spec, route, *, resident=None):
    if route['provider'] == 'local.boltz_structure':
        from .public_boltz import evaluate as predict_boltz
        return predict_boltz(base, spec, route)
    p, assets = frozen_profile(spec, route)
    operation = route["evaluation"]
    from .structure_artifacts import esm_descriptor, resolve_file, chains, score_registered
    if operation in {'compute.affinity_prediction', 'compute.ipsae'}:
        structure_id = spec['structure_id']
        descriptor = route.get('structure_artifact')
        if descriptor is None:
            # Legacy registered ESMFold2 IDs remain readable, but never trigger folding.
            _, prediction, execution, _ = load_fold(base, spec, p, assets, structure_id, cached_only=True)
            descriptor = esm_descriptor(base, prediction, p)
            executions = [execution]
        else:
            executions = route.get('structure_executions', [])
        structure_path = resolve_file(base, descriptor, 'structure')
        chains(descriptor)
        reused = True
    else:
        structure_id, prediction, execution, reused = load_fold(base, spec, p, assets, resident=resident)
        descriptor = esm_descriptor(base, prediction, p)
        structure_path = prediction / 'model.cif'
        executions = [execution]
    result = {"status": "completed", "structure_id": structure_id,
              "artifact_ref": str(structure_path.relative_to(base)), 'structure_artifact': descriptor,
              "physical_executions": list(executions), "reused_stages": [descriptor['model']] if reused else []}
    composite = route['provider'] == 'local.esmfold2_prodigy'
    if operation == "compute.score" and not composite:
        score_id = score_identity(structure_id, p, assets)
        scored, reused = stage(base, score_id, "ipsae", lambda attempt: run_score(attempt, prediction, p))
        scores = scored["value"]["scores"]
        result.update(compute_score=scores["max"]["ipSAE"], direction="maximize", unit="ipSAE", interface_scores=scores,
                      report_ref=str(Path(scored["value"]["report"]).relative_to(base)))
        result["physical_executions"].append(scored["execution"])
        if reused:
            result["reused_stages"].append("ipsae")
    elif operation == 'compute.ipsae':
        score_id = digest([descriptor, assets['ipsae_script'], p['pae_cutoff'], p['distance_cutoff']])[7:]
        if descriptor.get('confidence_format') == 'esmfold2_native' and chains(descriptor) == ['A', 'B']:
            score_id = score_identity(structure_id, p, assets)
        scored, reused = stage(base, score_id, 'ipsae', lambda attempt: score_registered(attempt, base, descriptor, p))
        result.update(interface_scores=scored['value']['scores'], unit='ipSAE',
                      report_ref=str(Path(scored['value']['report']).relative_to(base)))
        result['physical_executions'].append(scored['execution'])
        if reused:
            result['reused_stages'].append('ipsae')
    elif operation == "compute.affinity_prediction" or composite:
        affinity_id = digest([structure_id, assets["prodigy"], p["prodigy_version"], p["temperature_c"]])[7:]
        if chains(descriptor) != ['A', 'B']:
            affinity_id = digest([affinity_id, chains(descriptor)])[7:]
        def affinity_job(attempt):
            target, binder = chains(descriptor)
            report = predict_affinity(structure_path, Namespace(prodigy=Path(p['prodigy']),
                prodigy_version=p['prodigy_version'], temperature_c=p['temperature_c'],
                binder_chain=binder, target_chain=target), attempt)
            atomic_json_write(attempt / 'affinity.json', report)
            return {'prediction': report, 'report': str(attempt / 'affinity.json')}
        affinity, reused = stage(base, affinity_id, "prodigy", affinity_job)
        result.update(affinity_prediction=affinity["value"]["prediction"],
                      report_ref=str(Path(affinity["value"]["report"]).relative_to(base)))
        from .compute_protocol import pkd, PROTOCOLS, AFFINITY
        value = pkd(result['affinity_prediction']['kd_molar'])
        result['unit'] = 'M'
        if composite:
            result.update(compute_score=value, unit='pKd', direction='maximize',
                          score_protocol=PROTOCOLS[AFFINITY]['version'])
        result["physical_executions"].append(affinity["execution"])
        if reused:
            result["reused_stages"].append("prodigy")
    return result


def execute_job(directory, *, resident=None):
    terminal = directory / "terminal.json"
    with stage_lock(directory / "worker.lock"):
        if terminal.exists():
            return
        request = {}
        try:
            request = json.loads((directory / "request.json").read_text(encoding="utf-8"))
            start = time.monotonic()
            if "private_artifacts" in request:
                from tasks.minibinder import boltz_prodigy_oracle, boltz_weighted_oracle, prodigy_oracle, rosetta_oracle
                providers = {p.PROVIDER: p for p in (prodigy_oracle, rosetta_oracle, boltz_prodigy_oracle, boltz_weighted_oracle)}
                provider = providers[request["route"]["provider"]]
                kwargs = {"resident": resident} if provider is prodigy_oracle and resident else {}
                evaluate_receipt = provider.evaluate_receipt
                result = evaluate_receipt(Path(request["artifacts"]), Path(request["private_artifacts"]),
                                          request["spec"], request["route"], **kwargs)
            elif request['route']['provider'] == 'local.protein_design':
                from tasks.minibinder.protein_tools.provider import evaluate as design
                result = design(Path(request['artifacts']), request['spec'], request['route'])
                result['elapsed_s'] = time.monotonic() - start
            else:
                result = evaluate(Path(request["artifacts"]), request["spec"], request["route"], resident=resident)
                result["elapsed_s"] = time.monotonic() - start
            atomic_json_write(terminal, {"result": result})
        except Exception as exc:
            traceback.print_exc()
            if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
                print(exc.stderr, file=sys.stderr)
            message = "Local evaluation failed; see the worker log"
            if (isinstance(exc, ValueError) and isinstance(request, dict)
                    and request.get('route', {}).get('provider') in PROVIDERS):
                message = str(exc)
            if (isinstance(request, dict) and isinstance(request.get('route'), dict)
                    and request['route'].get('provider') == 'local.protein_design'):
                from tasks.minibinder.protein_tools.provider import DesignExecutionError
                if isinstance(exc, DesignExecutionError):
                    message = str(exc)
                elif isinstance(exc, subprocess.TimeoutExpired):
                    message = 'Design backend exceeded its execution timeout; no accepted artifact was produced.'
            atomic_json_write(terminal, {"failure": "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "execution_error",
                                         "message": message})


def main():
    if sys.argv[1] != "--resident":
        return execute_job(Path(sys.argv[1]).resolve())
    from tasks.antibody.tools.complex_screening.esmfold2 import load_model

    gpu = int(sys.argv[2])
    cached_model = lru_cache(maxsize=1)(load_model)
    for line in sys.stdin:
        execute_job(Path(json.loads(line)), resident=(gpu, cached_model))


if __name__ == "__main__":
    main()
