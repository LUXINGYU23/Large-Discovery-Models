"""Private Boltz-2 ensemble: every seed must succeed; largest PRODIGY Kd wins."""
import json
import math
import os
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
import time

from experiment_service.service import digest
from tasks.minibinder import prodigy_oracle
from tasks.minibinder import no_contact_penalty
from tasks.minibinder.core.structure_scoring import NoInterfaceContactsError
from tasks.minibinder.feedback.contracts import AFFINITY, FAST, AMINO_ACIDS, canonical_sequence
from tasks.minibinder.structure_provider import hash_file, prediction_device, run_affinity, stage

PROVIDER = "mock.boltz_prodigy_worst"
VERSION = "boltz2-prodigy-worst-v1"


def scoring_fingerprint(profile, assets, config):
    physical = digest([VERSION, profile, assets])
    policy = no_contact_penalty.parameters(config, profile["temperature_c"])
    return digest([physical, policy]) if policy is not None else physical


@lru_cache(maxsize=32)
def _asset_hash(path, size, modified):
    return hash_file(Path(path))


def load_profile(path, target):
    if not Path(path).is_absolute():
        raise ValueError("profile path must be absolute")
    p = json.loads(Path(path).read_text())
    required = {"target", "target_sequence", "boltz", "boltz_version", "cache", "gpu_pool",
                "seeds", "recycling_steps", "sampling_steps", "timeout_s", "prodigy",
                "prodigy_version", "temperature_c"}
    if set(p) != required or p["target"] != target:
        raise ValueError("Boltz oracle profile fields or target mismatch")
    target_seq = p["target_sequence"]
    if not isinstance(target_seq, str) or not target_seq or not set(target_seq) <= AMINO_ACIDS:
        raise ValueError("target_sequence must contain standard amino acids")
    if (not p["seeds"] or len(set(p["seeds"])) != len(p["seeds"])
            or any(type(s) is not int or not 0 <= s < 2**32 for s in p["seeds"])):
        raise ValueError("seeds must be distinct unsigned integers")
    if (not p["gpu_pool"] or len(set(p["gpu_pool"])) != len(p["gpu_pool"])
            or any(type(g) is not int or g < 0 for g in p["gpu_pool"])):
        raise ValueError("gpu_pool must contain nonnegative device indices")
    for k in ("recycling_steps", "sampling_steps", "timeout_s"):
        if not isinstance(p[k], (int, float)) or not math.isfinite(p[k]) or p[k] <= 0:
            raise ValueError(f"{k} must be positive")
    for k in ("recycling_steps", "sampling_steps"):
        if type(p[k]) is not int:
            raise ValueError(f"{k} must be an integer")
    if (not isinstance(p["temperature_c"], (int, float)) or not math.isfinite(p["temperature_c"])
            or p["temperature_c"] <= -273.15):
        raise ValueError("temperature_c must be finite and above absolute zero")
    assets = {}
    for key in ("boltz", "prodigy", "cache"):
        loc = Path(p[key])
        if not loc.is_absolute() or not loc.exists():
            raise ValueError(f"{key} must be an installed absolute path")
    for key, loc in {"boltz": Path(p["boltz"]), "prodigy": Path(p["prodigy"]),
                     "weights": Path(p["cache"]) / "boltz2_conf.ckpt"}.items():
        stat = loc.stat()
        assets[key] = _asset_hash(str(loc), stat.st_size, stat.st_mtime_ns)
    return p, assets


def validate_route(row):
    if (row["evaluation"] not in (FAST, AFFINITY) or row["target"] == "*"
            or row["delivery"] != "automatic" or row["feedback_source"] != "simulated"
            or row["result_unit"] != ({FAST: "boolean", AFFINITY: "M"}[row["evaluation"]])):
        raise ValueError("Boltz oracle requires a named target and an automatic simulated assay")
    defaults = dict(seed=42, expression_fail_rate=0., qc_fail_rate=0.)
    if row["evaluation"] == FAST:
        defaults.update(detection_rule="log_kd_window", binding_start_nm=100., binding_certain_nm=10.)
    raw = row["config"]
    if not isinstance(raw, dict) or "profile" not in raw or raw.keys() - {*defaults, "profile", "fingerprint", no_contact_penalty.FIELD}:
        raise ValueError("Unsupported Boltz oracle route configuration")
    p, assets = load_profile(raw["profile"], row["target"])
    cfg = {**defaults, **raw}
    if type(cfg["seed"]) is not int:
        raise ValueError("seed must be an integer")
    for k in ("expression_fail_rate", "qc_fail_rate"):
        if not isinstance(cfg[k], (int, float)) or not 0 <= cfg[k] <= 1:
            raise ValueError(f"{k} must be between zero and one")
    if row["evaluation"] == FAST:
        prodigy_oracle.detection_parameters(cfg)
    row["config"] = {**cfg, "fingerprint": scoring_fingerprint(p, assets, cfg)}


def validate_chains(path, target, binder):
    from Bio.PDB import MMCIFParser
    from Bio.SeqUtils import seq1
    model = next(MMCIFParser(QUIET=True).get_structure("prediction", path).get_models())
    chains = {c.id: "".join(seq1(r.resname) for r in c if r.id[0] == " ") for c in model}
    if chains != {"A": target, "B": binder}:
        raise ValueError("Predicted chains differ from the requested target/binder sequences")
    if any(not math.isfinite(float(v)) for atom in model.get_atoms() for v in atom.coord):
        raise ValueError("Predicted structure contains non-finite coordinates")


def run_conformer(attempt, sequence, profile, seed, gpu):
    p = profile
    source = attempt / "input.yaml"
    # JSON is valid YAML; explicit empty MSAs prevent external MSA requests.
    source.write_text(json.dumps({"version": 1, "sequences": [
        {"protein": {"id": chain, "sequence": seq, "msa": "empty"}}
        for chain, seq in (("A", p["target_sequence"]), ("B", sequence))]}))
    out = attempt / "prediction"
    command = [p["boltz"], "predict", str(source), "--out_dir", str(out), "--cache", p["cache"],
               "--model", "boltz2", "--seed", str(seed), "--diffusion_samples", "1",
               "--recycling_steps", str(p["recycling_steps"]), "--sampling_steps", str(p["sampling_steps"]),
               "--no_kernels", "--num_workers", "0", "--devices", "1"]
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    start = time.monotonic()
    with (attempt / "boltz.log").open("wb") as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                       timeout=p["timeout_s"], check=True)
    structures = list(out.glob("**/predictions/**/*.cif"))
    if len(structures) != 1:
        raise RuntimeError(f"Expected exactly one conformer for seed {seed}, got {len(structures)}")
    validate_chains(structures[0], p["target_sequence"], sequence)
    shutil.copyfile(structures[0], attempt / "model.cif")
    return {"directory": str(attempt), "seed": seed, "gpu": gpu,
            "seconds": time.monotonic() - start, "command": command,
            "structure_sha256": hash_file(attempt / "model.cif")}


def weakest(scores):
    if not scores or any(not math.isfinite(k) or k <= 0 for k in scores):
        raise ValueError("Every conformer must have a finite positive Kd")
    return max(scores)


def score_ensemble(shared, private, spec, route):
    p, assets = load_profile(route["config"]["profile"], spec["target_construct_id"])
    if scoring_fingerprint(p, assets, route["config"]) != route["config"]["fingerprint"]:
        raise ValueError("Boltz oracle profile changed; apply a new route")
    sequence = canonical_sequence(spec["sequence"])
    # Scheduling settings do not change the physical scoring protocol/cache identity.
    protocol = {k: v for k, v in p.items() if k not in {"gpu_pool", "timeout_s"}}
    physical_id = digest([VERSION, protocol, assets, sequence])[7:]
    policy = no_contact_penalty.parameters(route["config"], p["temperature_c"])
    identity = digest([physical_id, policy])[7:] if policy is not None else physical_id

    def ensemble(_):
        shared.mkdir(parents=True, exist_ok=True)
        records = []
        with prediction_device(shared, p["gpu_pool"]) as gpu:
            for seed in p["seeds"]:
                key = digest([physical_id, seed])[7:]
                fold, reused = stage(private, key, "boltz2-private", lambda a:
                                     run_conformer(a, sequence, p, seed, gpu))
                score_key = digest([key, fold["value"]["structure_sha256"], assets["prodigy"],
                                    p["prodigy_version"], p["temperature_c"]])[7:]
                def raw_score():
                    return stage(private, score_key, "boltz-prodigy-private", lambda a:
                                 run_affinity(a, Path(fold["value"]["directory"]), p))

                if policy is None:
                    scored, score_reused = raw_score()
                else:
                    def apply_policy(attempt):
                        try:
                            raw, reused_raw = raw_score()
                            return {**raw["value"], "raw_execution": raw["execution"],
                                    "raw_score_reused": reused_raw}
                        except NoInterfaceContactsError:
                            validate_chains(Path(fold["value"]["directory"]) / "model.cif",
                                            p["target_sequence"], sequence)
                            result = no_contact_penalty.prediction(policy)
                            report = attempt / "affinity.json"
                            report.write_text(json.dumps(result), encoding="utf-8")
                            return {"prediction": result, "report": str(report),
                                    "raw_attempts_ref": str(private / "boltz-prodigy-private" / score_key)}
                    scored, score_reused = stage(private, digest([score_key, policy])[7:],
                                                "boltz-prodigy-policy", apply_policy)
                records.append({"seed": seed, "fold": fold, "score": scored,
                                "fold_reused": reused, "score_reused": score_reused})
        result = {"kd_molar": weakest([r["score"]["value"]["prediction"]["kd_molar"] for r in records]),
                "aggregation": "max_kd", "conformers": records, "protocol": protocol, "version": VERSION}
        if policy is not None:
            result["no_contact_policy"] = policy
        return result

    scored, _ = stage(private, identity, "boltz-worst", ensemble)
    return identity, scored["value"]


def score_reference(shared, private, spec, route, *, resident=None):
    identity, scored = score_ensemble(shared, private, spec, route)
    return identity, scored["kd_molar"]


def evaluate_receipt(shared, private, spec, route):
    return prodigy_oracle.evaluate_receipt(shared, private, spec, route, reference_scorer=score_reference)
