"""Private Rosetta interface energies and synthetic, typed assay observations."""

import math
import os
import subprocess
from pathlib import Path
from uuid import uuid4

from experiment_service.service import digest

from tasks.minibinder.feedback.contracts import AFFINITY, ASSAYS, FAST, canonical_sequence, finite_value
from tasks.minibinder.structure_provider import frozen_profile, hash_file, load_fold, load_profile, stage, stage_lock

PROVIDER = "mock.rosetta"
IMAGE = "docker.io/rosettacommons/rosetta@sha256:588a22e88da87790b44f3ef640072b1562b9605faa5f1b8435a7b4584f206064"
PROTOCOL_VERSION = "ref2015-constrained-relax-v1"
PROTOCOL = """<ROSETTASCRIPTS>
  <SCOREFXNS>
    <ScoreFunction name="relax_score" weights="ref2015">
      <Reweight scoretype="coordinate_constraint" weight="1.0"/>
    </ScoreFunction>
    <ScoreFunction name="interface_score" weights="ref2015"/>
  </SCOREFXNS>
  <MOVERS>
    <FastRelax name="relax" scorefxn="relax_score" repeats="1" disable_design="true"/>
    <InterfaceAnalyzerMover name="interface" scorefxn="interface_score" interface="A_B"
                            pack_input="false" pack_separated="true"/>
  </MOVERS>
  <PROTOCOLS>
    <Add mover="relax"/>
    <Add mover="interface"/>
  </PROTOCOLS>
  <OUTPUT scorefxn="interface_score"/>
</ROSETTASCRIPTS>
"""


def validate_route(row):
    if (row["evaluation"] not in ASSAYS or row["target"] == "*" or row["delivery"] != "automatic"
            or row["feedback_source"] != "simulated"):
        raise ValueError("mock.rosetta requires a named target and automatic simulated assay delivery")
    unit = "boolean" if row["evaluation"] == FAST else "M"
    if row["result_unit"] != unit:
        raise ValueError(f"mock.rosetta requires result_unit {unit} for this assay")
    cfg = row["config"]
    allowed = {"profile", "fingerprint", "seed", "rosetta_seed", "timeout_s", "energy_center_reu", "energy_scale_reu"}
    if not isinstance(cfg, dict) or "profile" not in cfg or cfg.keys() - allowed:
        raise ValueError("mock.rosetta requires an installed structure profile")
    path = Path(cfg["profile"])
    if not path.is_absolute():
        raise ValueError("profile path must be absolute")
    profile, assets = load_profile(path, row["target"])
    config = {"seed": 42, "rosetta_seed": 43, "timeout_s": 900,
              "energy_center_reu": -20.0, "energy_scale_reu": 10.0, **cfg}
    for key in ("seed", "rosetta_seed", "timeout_s"):
        if type(config[key]) is not int or not 0 < config[key] < 2**31:
            raise ValueError(f"{key} must be a positive signed 32-bit integer")
    finite_value(config["energy_center_reu"], "energy_center_reu")
    if finite_value(config["energy_scale_reu"], "energy_scale_reu") <= 0:
        raise ValueError("energy_scale_reu must be positive")
    row["config"] = {**config, "profile": str(path), "fingerprint": digest([profile, assets])}


def validate_complex(structure, expected):
    from Bio.SeqUtils import seq1

    models = list(structure)
    if len(models) != 1 or {chain.id for chain in models[0]} != set(expected):
        raise ValueError("Rosetta input or output must contain exactly the expected two chains")
    for chain in models[0]:
        residues = list(chain)
        if (any(residue.id[0] != " " or "CA" not in residue for residue in residues)
                or "".join(seq1(residue.resname) for residue in residues) != expected[chain.id]):
            raise ValueError("Rosetta structure does not preserve the expected protein sequence")
    if any(not math.isfinite(value) for atom in structure.get_atoms() for value in atom.coord):
        raise ValueError("Rosetta structure contains nonfinite coordinates")


def read_scores(path):
    rows = [line.split()[1:] for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith("SCORE:")]
    if len(rows) != 2 or len(rows[0]) != len(rows[1]) or len(set(rows[0])) != len(rows[0]):
        raise ValueError("expected one complete Rosetta score row")
    row = dict(zip(*rows))
    scores = {key: finite_value(float(row[key]), key) for key in ("dG_separated", "dSASA_int")}
    if scores["dSASA_int"] <= 0:
        raise ValueError("Rosetta found no interface between the chains")
    return scores


def score_complex(attempt, cif, expected, cfg):
    from Bio.PDB import MMCIFParser, PDBIO, PDBParser

    structure = MMCIFParser(QUIET=True).get_structure("complex", str(cif))
    validate_complex(structure, expected)
    pdb = PDBIO()
    pdb.set_structure(structure)
    pdb.save(str(attempt / "complex.pdb"))
    (attempt / "interface.xml").write_text(PROTOCOL, encoding="utf-8")
    name = "ldm-rosetta-" + uuid4().hex
    args = ["docker", "run", "--pull=never", "--rm", "--network=none", "--cpus=2",
            "--name", name, "--user", f"{os.getuid()}:{os.getgid()}",
            "--mount", f"type=bind,source={attempt},target=/work", "--workdir", "/work",
            "--entrypoint", "/bin/sh", IMAGE, "-ec",
            'for exe in /usr/local/bin/rosetta_scripts /usr/local/bin/rosetta_scripts.*; do '
            'if [ -x "$exe" ]; then exec "$exe" "$@"; fi; done; exit 127', "rosetta",
            "-database", "/usr/local/database", "-in:file:s", "complex.pdb",
            "-parser:protocol", "interface.xml", "-relax:constrain_relax_to_start_coords",
            "-constant_seed", "-jran", str(cfg["rosetta_seed"]), "-nstruct", "1",
            "-out:file:scorefile", "score.sc", "-out:prefix", "refined_"]
    if hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) <= 2:
            args[2:2] = ["--cpuset-cpus", ",".join(map(str, cpus))]
    with (attempt / "rosetta.log").open("wb") as log:
        try:
            subprocess.run(args, check=True, timeout=cfg["timeout_s"], stdout=log, stderr=subprocess.STDOUT)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", name], check=False, timeout=15,
                           stdout=log, stderr=subprocess.STDOUT)
            raise
    refined, = attempt.glob("refined_*.pdb")
    validate_complex(PDBParser(QUIET=True).get_structure("refined", str(refined)), expected)
    return {**read_scores(attempt / "score.sc"), "unit": "REU", "direction": "minimize",
            "image": IMAGE, "protocol": PROTOCOL_VERSION, "protocol_digest": digest(PROTOCOL), "seed": cfg["rosetta_seed"],
            "input_sha256": hash_file(cif), "chain_ids": list(expected)}


def simulated_observation(energy, spec, cfg):
    from tasks.minibinder.hub_adapter import draw

    quality = (cfg["energy_center_reu"] - energy) / cfg["energy_scale_reu"]
    if spec["assay"] == FAST:
        logit = max(-60, min(60, -0.5 + 2 * quality))
        probability = 1 / (1 + math.exp(-logit))
        measurement = {"binding_detected": draw(spec, cfg, "rosetta-supernatant").random() < probability}
    elif spec["assay"] == AFFINITY:
        pkd = 7 + quality + draw(spec, cfg, "rosetta-quantitative").gauss(0, 0.2)
        bound = max(5.5, min(8.5, pkd))
        relation = "gt" if pkd < 5.5 else "lt" if pkd > 8.5 else "eq"
        measurement = {"kd": {"value": 10 ** (-bound), "unit": "M", "relation": relation}}
    else:
        raise ValueError("unknown simulated assay")
    return {"outcome": "valid", "measurement": measurement}


def evaluate_receipt(shared, private, spec, route):
    cfg = route["config"]
    profile, assets = frozen_profile(spec, route)
    structure_id, prediction, _, reused_structure = load_fold(shared, spec, profile, assets)
    cif = prediction / "model.cif"
    expected = {"A": profile["target_sequence"], "B": canonical_sequence(spec["sequence"])}
    identity = digest([structure_id, hash_file(cif), IMAGE, PROTOCOL_VERSION, PROTOCOL, cfg["rosetta_seed"]])[7:]

    def run(attempt):
        with stage_lock(private / "cpu.lock"):
            return score_complex(attempt, cif, expected, cfg)

    scored, reused_score = stage(private, identity, "rosetta", run)
    return {**simulated_observation(scored["value"]["dG_separated"], spec, cfg),
            "details": {"reused_structure": reused_structure, "reused_oracle_score": reused_score}}
