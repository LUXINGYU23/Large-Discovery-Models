"""Compare the predicted binding pose of one complex across models and seeds."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.Polypeptide import is_aa
from Bio.SVDSuperimposer import SVDSuperimposer


def read_pose(path, target_id, binder_id):
    if path.suffix not in (".cif", ".pdb") or target_id == binder_id:
        raise ValueError("Provide a PDB or mmCIF and two distinct chain IDs")
    parser = MMCIFParser(QUIET=True) if path.suffix == ".cif" else PDBParser(QUIET=True)
    models = list(parser.get_structure(path.stem, path))
    if len(models) != 1:
        raise ValueError(f"Expected one model in {path}")
    sequences, coords = [], []
    for chain_id in (target_id, binder_id):
        residues = [r for r in models[0][chain_id] if is_aa(r, standard=True)]
        if not residues or any("CA" not in residue for residue in residues):
            raise ValueError(f"Missing protein Cα coordinates in {path} chain {chain_id}")
        sequences.append(tuple(r.resname for r in residues))
        coords.append(np.array([r["CA"].coord for r in residues], dtype=float))
    return tuple(sequences), tuple(coords)


def compare(left, right, cutoff):
    target_left, binder_left = left
    target_right, binder_right = right
    alignment = SVDSuperimposer()
    alignment.set(target_left, target_right)
    alignment.run()
    rotation, translation = alignment.get_rotran()
    delta = binder_right @ rotation + translation - binder_left
    contacts = [
        np.linalg.norm(target[:, None] - binder, axis=-1) <= cutoff
        for target, binder in (left, right)
    ]
    union = np.count_nonzero(contacts[0] | contacts[1])
    return {
        "target_CA_rmsd_A": float(alignment.get_rms()),
        "target_aligned_binder_CA_rmsd_A": float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))),
        "shared_CA_contacts": int(np.count_nonzero(contacts[0] & contacts[1])),
        "CA_contact_jaccard": float(np.count_nonzero(contacts[0] & contacts[1]) / union) if union else None,
    }


def evaluate(manifest, cutoff):
    items = json.loads(manifest.read_text())
    if not isinstance(items, list) or len(items) < 2:
        raise ValueError("Provide at least two poses for the same complex")
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Contact cutoff must be positive and finite")
    poses = {}
    reference = None
    for item in items:
        name = item["name"]
        if not isinstance(name, str) or not name or name in poses:
            raise ValueError("Pose names must be nonempty and unique")
        sequences, coords = read_pose(
            manifest.parent / item["structure"], item["target_chain"], item["binder_chain"],
        )
        if reference is not None and sequences != reference:
            raise ValueError(f"Pose {name} has a different observed chain sequence")
        reference = sequences
        poses[name] = coords
    return {
        "contact_cutoff_A": cutoff,
        "pairs": [
            {"left": left, "right": right, **compare(poses[left], poses[right], cutoff)}
            for left, right in combinations(poses, 2)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--contact-cutoff", type=float, default=8)
    args = parser.parse_args()
    try:
        results = evaluate(args.manifest, args.contact_cutoff)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"Pose comparison failed: {exc}\n")
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
