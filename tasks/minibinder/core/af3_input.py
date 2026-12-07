"""Export an AlphaFold 3 job with target-only unpaired MSA and no templates."""

import argparse
import json
from pathlib import Path

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def build_job(name, target, binder, seed, a3m=None):
    if any(not seq or set(seq) - set(AMINO_ACIDS) for seq in (target, binder)):
        raise ValueError("Target and binder need canonical protein sequences")
    if not 0 <= seed < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer")
    if a3m is not None:
        entries = [entry.splitlines() for entry in a3m.strip().split(">")[1:]]
        if len(entries) < 2 or "".join(entries[0][1:]) != target:
            raise ValueError("Target A3M must start with the exact target sequence and include homologs")
    return {
        "name": name,
        "modelSeeds": [seed],
        "sequences": [
            {"protein": {"id": chain, "sequence": seq, "unpairedMsa": msa,
                         "pairedMsa": "", "templates": []}}
            for chain, seq, msa in (("A", target, a3m or ""), ("B", binder, ""))
        ],
        "dialect": "alphafold3",
        "version": 1,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--binder", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--target-msa", type=Path)
    args = parser.parse_args()
    try:
        a3m = args.target_msa.read_text() if args.target_msa else None
        print(json.dumps(build_job(args.name, args.target, args.binder, args.seed, a3m), indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
