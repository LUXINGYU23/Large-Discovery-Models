"""Adapt the existing generators without modifying their campaign interfaces."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

from tasks.antibody.tools.structure_design import __main__ as structure
from tasks.antibody.tools.structure_design.common import AA3, extract_h3, load_json, save_json
from tasks.antibody_rfd3.core.sequence_design import mutate_sequences, mutation_options


METHODS = ("rfd3", "rfd3_mpnn", "mpnn", "soluble_mpnn", "mutate_h3", "boltzgen")
TEMPLATE = structure.HERE / "examples/1n8z_vh.json"
BACKBONE_ATOMS = {"N", "CA", "C", "O"}
RESIDUE_NAMES = {aa: name for name, aa in AA3.items() if len(aa) == 1 and len(name) == 3}


def conditioned_pdb(source, target, parent, anchors):
    """Use template backbone coordinates and copy only the chosen parent identities."""
    anchor_names = {98 + index: RESIDUE_NAMES[parent[index - 1]] for index in anchors}
    captured = set()
    output = []
    for line in source.read_text().splitlines(keepends=True):
        if line.startswith("ATOM  ") and line[21] == "B" and int(line[22:26]) in anchor_names:
            index = int(line[22:26])
            if line[12:16].strip() not in BACKBONE_ATOMS:
                continue
            line = line[:17] + anchor_names[index] + line[20:]
            captured.add(index)
        output.append(line)
    if captured != set(anchor_names):
        raise ValueError("Template lacks mapped anchor residues")
    target.write_text("".join(output))


def boltzgen_input(scaffold, spec, directory, parent, anchors):
    from Bio.PDB.mmcifio import MMCIFIO
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    import yaml

    modified = MMCIF2Dict(str(scaffold))
    replacements = {str(98 + i): RESIDUE_NAMES[parent[i - 1]] for i in anchors}
    polymer = {}
    captured = set()
    rows = zip(modified["_atom_site.auth_asym_id"], modified["_atom_site.auth_seq_id"],
               modified["_atom_site.label_entity_id"], modified["_atom_site.label_seq_id"],
               modified["_atom_site.label_atom_id"], strict=True)
    surviving = []
    for i, (chain, res_id, entity, label_id, atom) in enumerate(rows):
        if chain == "B" and res_id in replacements and label_id.isdigit():
            mon = replacements[res_id]
            captured.add(res_id)
            polymer[entity, label_id] = mon
            if atom not in BACKBONE_ATOMS:
                continue
            modified["_atom_site.label_comp_id"][i] = mon
            modified["_atom_site.auth_comp_id"][i] = mon
        surviving.append(i)
    if captured != replacements.keys() or len(polymer) != len(replacements):
        raise ValueError("BoltzGen scaffold lacks unambiguous mapped anchors")
    for key in modified:
        if key.startswith("_atom_site."):
            modified[key] = [modified[key][i] for i in surviving]
    for i, key in enumerate(zip(modified["_entity_poly_seq.entity_id"], modified["_entity_poly_seq.num"], strict=True)):
        if key in polymer:
            modified["_entity_poly_seq.mon_id"][i] = polymer[key]
    for i, key in enumerate(zip(modified["_pdbx_poly_seq_scheme.entity_id"],
                                modified["_pdbx_poly_seq_scheme.seq_id"], strict=True)):
        if key in polymer:
            for field in ("mon_id", "pdb_mon_id", "auth_mon_id"):
                modified[f"_pdbx_poly_seq_scheme.{field}"][i] = polymer[key]
    structure_path = directory / "feedback.cif"
    cif = MMCIFIO()
    cif.set_dict(modified)
    cif.save(str(structure_path))

    root = yaml.safe_load(spec.read_text())
    fab_path = next(spec.parent / entry["file"]["path"] for entry in root["entities"]
                    if entry["file"]["path"].endswith(".yaml"))
    fab = yaml.safe_load(fab_path.read_text())
    free = sorted(set(range(1, 12)) - set(anchors))
    start, end = 98 + free[0], 98 + free[-1]
    region = {"id": "B", "res_index": f"{start}..{end}"}
    fab.update(path=str(structure_path), design=[{"chain": region}], exclude=[{"chain": region}],
               design_insertions=[{"insertion": {"id": "B", "res_index": start, "num_residues": len(free)}}])
    fab["structure_groups"] = [entry for entry in fab["structure_groups"] if "res_index" not in entry["group"]]
    fab["structure_groups"].append({"group": dict(region, visibility=0)})
    (directory / "fab.yaml").write_text(yaml.safe_dump(fab, sort_keys=False))
    for entry in root["entities"]:
        path = entry["file"]["path"]
        entry["file"]["path"] = "fab.yaml" if path.endswith(".yaml") else str(scaffold)
    (directory / "design.yaml").write_text(yaml.safe_dump(root, sort_keys=False))


class Generator:
    def __init__(self, method, root, gpu, config):
        self.method = method
        self.root = root
        self.gpu = gpu
        if method == "mutate_h3":
            return
        self.template = structure.resolve_config(TEMPLATE, root)
        self.env = structure.runtime_env(self.template)
        self.env["PYTHONPATH"] = os.pathsep.join(p for p in
                                                (str(structure.HERE.parents[3]), self.env.get("PYTHONPATH")) if p)
        self.env.update({key: "2" for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                             "NUMEXPR_NUM_THREADS")})
        if method == "boltzgen":
            self.boltz = {name: root / value for name, value in config["boltzgen"].items()}
            for path in self.boltz.values():
                if not path.is_file():
                    raise FileNotFoundError(path)
        else:
            if method == "soluble_mpnn":
                self.template["proteinmpnn_variant"] = "soluble"
                weights = Path(self.template["proteinmpnn_checkpoint"])
                self.template["proteinmpnn_checkpoint"] = str(weights.parent / "soluble" / weights.name)
            self.origin = structure.provenance(self.template)

    def size(self, remaining, available):
        # A BoltzGen call pays for a backbone even if only one evaluation slot remains.
        if self.method == "boltzgen":
            return min(available, max(8, remaining), 16)
        return min(remaining, {"rfd3": 8, "rfd3_mpnn": 16, "boltzgen": 16}.get(self.method, 32))

    def propose(self, directory, parent, anchors, count, seed):
        if self.method == "mutate_h3":
            mutable = sorted(set(range(1, 12)) - set(anchors))
            options, groups = mutation_options(parent, mutable, 1, 2, None)
            return [{"sequence": s, "artifact": None} for s in
                    mutate_sequences(parent, count, options, groups, seed)]
        if self.method == "boltzgen":
            return self._boltzgen(directory, parent, anchors, count, seed)
        return self._structural(directory, parent, anchors, count, seed)

    def _structural(self, directory, parent, anchors, count, seed):
        scaffold = directory / "feedback.pdb"
        conditioned_pdb(Path(self.template["input_structure"]), scaffold, parent, anchors)
        config = dict(
            self.template, input_structure=str(scaffold), seed=seed, cpu_threads=2,
            design_residues=[r for i, r in enumerate(self.template["h3_residues"], 1) if i not in anchors],
            num_designs=count if self.method == "rfd3" else 1, sequences_per_design=count,
            extract_h3=True,
        )
        config.pop("expected_input_h3", None)
        structure.validate_config(config)
        save_json(directory / "config.resolved.json", config)
        origin = dict(self.origin, seed=seed, parameters=config,
                      input_structure={"path": str(scaffold), "sha256": structure.sha256(scaffold)})
        with structure.gpu_slot(config, self.gpu) as gpu:
            env = dict(self.env, CUDA_VISIBLE_DEVICES=str(gpu))
            if self.method in ("rfd3", "rfd3_mpnn"):
                candidates = structure.generate(config, directory, env, origin)
            else:
                candidate = structure.prepare(config, directory, env)
                candidate.update(structure_path=candidate["backbone_path"], provenance=origin)
                candidates = [candidate]
            if self.method != "rfd3":
                candidates = structure.sequence(config, directory, env, origin, candidates)
        artifact = "generation.json" if self.method == "rfd3" else "designs.json"
        return [{"sequence": extract_h3(c, 11), "artifact": artifact,
                 "candidate_id": c["candidate_id"]} for c in candidates]

    def _boltzgen(self, directory, parent, anchors, count, seed):
        subprocess.run([self.boltz["python"], "-m", __name__, str(self.boltz["scaffold"]),
                        str(self.boltz["spec"]), str(directory), parent, *map(str, anchors)],
                       env=self.env, check=True, timeout=120)
        python = self.boltz["python"]
        output = directory / "boltzgen"
        command = [python, "-m", "tasks.antibody.tools.complex_screening.boltzgen_design",
                   "--python", python, "--spec", directory / "design.yaml",
                   "--scaffold", directory / "feedback.cif", "--out", output,
                   "--samples", str(count), "--seed", str(seed), "--gpu", str(self.gpu)]
        for key in ("checkpoint", "inverse_fold_checkpoint", "moldir"):
            command.extend(["--" + key.replace("_", "-"), self.boltz[key]])
        with structure.gpu_slot(self.template, self.gpu):
            structure.run_command(command, directory, "boltzgen", self.env)
        record = load_json(output / "run.json")
        if record["status"] != "succeeded":
            raise RuntimeError("BoltzGen has no successful manifest")
        return [{"sequence": c["h3"], "artifact": "boltzgen/run.json", "candidate_id": i}
                for i, c in enumerate(record["candidates"])]


if __name__ == "__main__":
    scaffold, spec, directory, parent, *anchors = sys.argv[1:]
    boltzgen_input(Path(scaffold), Path(spec), Path(directory), parent, tuple(map(int, anchors)))
