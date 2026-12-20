"""Score a precomputed MiniBinder pose with a pinned DunbrackLab ipSAE script."""

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

FORMATS = {
    "esmfold2": {(".json", ".pdb"), (".json", ".cif")},
    "af2": {(".json", ".pdb")},
    "af3": {(".json", ".cif")},
    "protenix": {(".json", ".cif")},
    "boltz2": {(".npz", ".cif"), (".npz", ".pdb")},
}


def read_pair_scores(table, binder, target):
    lines = [line.split() for line in table.splitlines() if line.strip()]
    columns = ("Chn1", "Chn2", "Type", "ipSAE", "LIS", "pDockQ", "pDockQ2", "dist1", "dist2")
    if not lines or any(column not in lines[0] for column in columns):
        raise ValueError("Unrecognized ipSAE output header")
    header = lines[0]
    scores = {}
    for values in lines[1:]:
        row = dict(zip(header, values))
        chains = (row.get("Chn1"), row.get("Chn2"))
        if set(chains) != {binder, target}:
            continue
        direction = {
            ("max", binder, target): "max",
            ("max", target, binder): "max",
            ("asym", binder, target): "binder_to_target",
            ("asym", target, binder): "target_to_binder",
        }.get((row.get("Type"), *chains))
        if direction is None:
            continue
        if direction in scores:
            raise ValueError(f"Duplicate ipSAE output row for {direction}")
        metrics = {metric: float(row[metric]) for metric in columns[3:7]}
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in metrics.values()):
            raise ValueError(f"Invalid confidence metric for {direction}")
        metrics["chain_1_contact_residues"] = int(row["dist1"])
        metrics["chain_2_contact_residues"] = int(row["dist2"])
        metrics["chain_1"], metrics["chain_2"] = chains
        scores[direction] = metrics
    if scores.keys() != {"max", "binder_to_target", "target_to_binder"}:
        raise ValueError(f"Incomplete ipSAE output for chains {binder} and {target}")
    return scores



class NoInterfaceContactsError(ValueError):
    """A valid PRODIGY invocation explicitly reported an empty interface."""


def predict_affinity(structure, args, work):
    """Run the protein–protein PRODIGY baseline on the scored chain pair."""
    completed = subprocess.run(
        [str(args.prodigy.resolve()), str(structure), "--selection",
         args.binder_chain, args.target_chain, "--temperature", str(args.temperature_c)],
        cwd=work, capture_output=True, text=True, check=True, timeout=300,
    )
    # PRODIGY can return exit code zero after rejecting the selected interface.
    # Keep the original evidence; only this specific result is eligible for an
    # explicitly configured oracle penalty, never generic parser/process errors.
    Path(work, "prodigy.stdout.txt").write_text(completed.stdout, encoding="utf-8")
    Path(work, "prodigy.stderr.txt").write_text(completed.stderr, encoding="utf-8")
    errors = re.findall(r"^\s*Error processing model:\s*(.*?)\s*$",
                        completed.stdout + "\n" + completed.stderr, re.MULTILINE)
    if (errors == ["No contacts found for selection"]
            and "Predicted binding affinity" not in completed.stdout
            and "Predicted dissociation constant" not in completed.stdout):
        raise NoInterfaceContactsError("PRODIGY: No contacts found for selection")
    metrics = {}
    for label, field in (
        ("Predicted binding affinity", "delta_g_kcal_mol"),
        ("Predicted dissociation constant", "kd_molar"),
    ):
        values = re.findall(rf"^.*{label}[^:\n]*:\s*(\S+)\s*$", completed.stdout, re.MULTILINE)
        if len(values) != 1:
            raise ValueError(f"Expected one PRODIGY value for {field}; found {len(values)}")
        value = float(values[0])
        if not math.isfinite(value) or (field == "kd_molar" and value <= 0):
            raise ValueError(f"Invalid PRODIGY value for {field}")
        metrics[field] = value
    return {"method": "prodigy", "version": args.prodigy_version,
            "temperature_c": args.temperature_c, **metrics}


def score_reference(structure, args, work):
    model = args.target_chain + args.binder_chain
    reference = args.reference_target_chain + args.reference_binder_chain
    output = work / "dockq.json"
    subprocess.run(
        [str(args.dockq.resolve()), str(structure), str(args.reference.resolve()),
         "--mapping", f"{model}:{reference}", "--n_cpu", "1", "--json", str(output)],
        cwd=work, capture_output=True, text=True, check=True, timeout=300,
    )
    report = json.loads(output.read_text())
    if report.get("best_mapping") != dict(zip(reference, model)):
        raise ValueError("DockQ returned an unexpected chain mapping")
    interfaces = list(report["best_result"].values())
    if len(interfaces) != 1:
        raise ValueError("DockQ requires one reference interface for the selected pair")
    return {
        "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "mapping": report["best_mapping_str"],
        "metrics": {key: interfaces[0][key] for key in
                    ("DockQ", "iRMSD", "LRMSD", "fnat", "fnonnat", "F1", "clashes")},
    }


def score_prediction_run(args):
    """Consume a successful native ESMFold2 or Boltz-2 run manifest."""
    directory = args.prediction_run.resolve()
    record = json.loads((directory / "run.json").read_text())
    if record.get("status") != "succeeded" or record.get("tool") != args.model:
        raise ValueError("Prediction manifest must describe a successful run of the selected model")

    def artifact(relative):
        path = (directory / relative).resolve()
        if not path.is_relative_to(directory) or not path.is_file():
            raise ValueError(f"Missing or out-of-run prediction artifact: {relative}")
        return path

    if args.model == "esmfold2":
        from tasks.antibody.tools.complex_screening.esmfold2_pae import convert

        args.structure = artifact("model.cif")
        native_pae = artifact("native-confidence.npz")
        with TemporaryDirectory(prefix="minibinder-esmfold2-") as scratch:
            args.pae = convert(native_pae, args.structure, Path(scratch) / "confidence.json")
            scores = [score_pose(args)]
    elif args.model == "boltz2":
        predictions = record.get("predictions", [])
        if not predictions or len(predictions) != record.get("samples"):
            raise ValueError("Boltz2 manifest has an incomplete sample list")
        scores = []
        for prediction in predictions:
            args.structure = artifact(prediction["structure"])
            args.pae = artifact(prediction["pae"])
            args.plddt = artifact(prediction["plddt"])
            scores.append(score_pose(args))
    else:
        raise ValueError("--prediction-run supports ESMFold2 and Boltz2")
    return {"prediction_run": record, "poses": scores}


def score_pose(args):
    if (args.binder_chain == args.target_chain or
            any(not chain or "," in chain or chain.startswith("-") or any(c.isspace() for c in chain)
                for chain in (args.binder_chain, args.target_chain))):
        raise ValueError("Provide two distinct chain IDs")
    if (args.pae.suffix, args.structure.suffix) not in FORMATS[args.model]:
        raise ValueError(f"Unsupported PAE and structure format for {args.model}")
    if min(args.pae_cutoff, args.distance_cutoff) <= 0:
        raise ValueError("Cutoffs must be positive integers")
    if args.model == "boltz2" and args.plddt is None:
        raise ValueError("Boltz2 requires its native pLDDT NPZ for interface metrics")
    if args.model != "boltz2" and args.plddt is not None:
        raise ValueError("--plddt is only supported for Boltz2")
    if args.prodigy and (not math.isfinite(args.temperature_c) or args.temperature_c <= -273.15):
        raise ValueError("PRODIGY temperature must be finite and above absolute zero")
    with TemporaryDirectory(prefix="minibinder-ipsae-") as directory:
        work = Path(directory)
        structure = work / f"pose{args.structure.suffix}"
        pae = work / f"pae{args.pae.suffix}"
        shutil.copyfile(args.structure, structure)
        shutil.copyfile(args.pae, pae)
        inputs = {"structure": structure, "pae": pae}
        if args.plddt is not None:
            plddt = work / "plddt.npz"
            shutil.copyfile(args.plddt, plddt)
            inputs["plddt"] = plddt
        if args.model == "protenix":
            from tasks.antibody.tools.complex_screening.protenix_pae import convert

            pae = convert(pae, structure, work / "pae-converted.json")
            inputs["pae_converted"] = pae
        scorer = work / "ipsae.py"
        shutil.copyfile(args.ipsae_script, scorer)
        inputs["ipsae_script"] = scorer
        subprocess.run(
            [sys.executable, str(scorer), str(pae), str(structure),
             str(args.pae_cutoff), str(args.distance_cutoff)],
            cwd=work, capture_output=True, text=True, check=True, timeout=300,
        )
        table = work / f"pose_{args.pae_cutoff:02d}_{args.distance_cutoff:02d}.txt"
        result = read_pair_scores(table.read_text(), args.binder_chain, args.target_chain)
        affinity = predict_affinity(structure, args, work) if args.prodigy else None
        reference = score_reference(structure, args, work) if args.dockq else None
        hashes = {
            label: hashlib.sha256(path.read_bytes()).hexdigest()
            for label, path in inputs.items()
        }
    report = {
        "structure": args.structure.name,
        "model": args.model,
        "model_version": args.model_version,
        "binder_chain": args.binder_chain,
        "target_chain": args.target_chain,
        "pae_cutoff_angstrom": args.pae_cutoff,
        "distance_cutoff_angstrom": args.distance_cutoff,
        "sha256": hashes,
        "scores": result,
    }
    if affinity is not None:
        report["affinity_prediction"] = affinity
    if reference is not None:
        report["reference_validation"] = reference
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=FORMATS, required=True)
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--ipsae-script", type=Path, required=True)
    parser.add_argument("--prediction-run", type=Path, help="Native ESMFold2 or Boltz2 run directory")
    for option in ("structure", "pae"):
        parser.add_argument(f"--{option}", type=Path)
    parser.add_argument("--prodigy", type=Path, help="PRODIGY executable for protein–protein affinity")
    parser.add_argument("--prodigy-version", help="Version of the installed PRODIGY package")
    parser.add_argument("--temperature-c", type=float, default=25.0)
    parser.add_argument("--dockq", type=Path, help="DockQ v2 executable")
    parser.add_argument("--reference", type=Path, help="Experimental reference complex")
    parser.add_argument("--reference-target-chain")
    parser.add_argument("--reference-binder-chain")
    parser.add_argument("--plddt", type=Path, help="Native Boltz2 pLDDT NPZ")
    for option in ("binder-chain", "target-chain"):
        parser.add_argument(f"--{option}", required=True)
    for option in ("pae-cutoff", "distance-cutoff"):
        parser.add_argument(f"--{option}", type=int, required=True)
    args = parser.parse_args()
    if args.prediction_run and any((args.structure, args.pae, args.plddt)):
        parser.error("--prediction-run cannot be combined with explicit pose files")
    if not args.prediction_run and not all((args.structure, args.pae)):
        parser.error("provide --prediction-run or both --structure and --pae")
    if bool(args.prodigy) != bool(args.prodigy_version):
        parser.error("--prodigy and --prodigy-version must be supplied together")
    reference_args = (args.dockq, args.reference, args.reference_target_chain, args.reference_binder_chain)
    if any(reference_args):
        if not all(reference_args):
            parser.error("--dockq, --reference and both reference chain IDs must be supplied together")
        for target, binder in ((args.target_chain, args.binder_chain),
                               (args.reference_target_chain, args.reference_binder_chain)):
            if target == binder or not all(len(chain) == 1 and chain.isalnum() for chain in (target, binder)):
                parser.error("DockQ requires distinct one-character alphanumeric chain IDs")
    try:
        result = score_prediction_run(args) if args.prediction_run else score_pose(args)
    except subprocess.CalledProcessError as exc:
        parser.exit(1, f"Scoring subprocess failed: {exc.stderr.strip() or exc.stdout.strip()}\n")
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"Scoring failed: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
