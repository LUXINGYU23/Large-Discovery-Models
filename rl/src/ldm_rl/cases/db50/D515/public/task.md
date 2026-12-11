## Black-box external evaluation run

Optimize this fixed scientific design problem within four CPU cores, 8 GiB RAM, and 1,800 seconds per round. **No local ground-truth evaluator or physics/chemistry/biology simulator is available inside the agent container.** Every submitted candidate is evaluated exclusively by the isolated external Harbor verifier (`environment_mode = "separate"`, `--network none`), which runs the official deterministic evaluator and returns the objective score and diagnostic metrics.

Use domain knowledge, the problem specification below (also mirrored below when mounted), any prior-round feedback supplied by the multi-round harness, and local Python modeling (`numpy`, `scipy`, `pandas`, `scikit-learn`, and `rdkit` for SMILES validation/descriptors) to construct and write your candidate to `/workspace/candidate.json` (or `/workspace/candidates/` when running in multi-candidate mode).

# Structure-Based Drug Design: Human Beta-2 Adrenergic G-Protein-Coupled Receptor (PDB `4LDE`) (D515)

Design a drug-like small-molecule ligand (submitted as a SMILES string) that **minimizes the QuickVina2 binding affinity score** (more negative = stronger binding, in kcal/mol) inside the active binding pocket of **Human Beta-2 Adrenergic G-Protein-Coupled Receptor (PDB `4LDE`)** from the **NeurIPS 2023 Tartarus** protein-ligand docking benchmark.

## Hard medicinal-chemistry constraints (exact Tartarus `filter_.py`)
- Valid single-component neutral closed-shell organic molecule (`elements in {H, C, N, O, F, P, S, Cl, Br}`).
- Lipinski Rule-of-5 (`100 <= MW <= 500`, `LogP <= 5`, `HBA <= 10`, `HBD <= 5`), `TPSA <= 140`, `rotatable bonds <= 10`, `bridgehead atoms <= 2`, `max ring size <= 8`.
- Synthetic & drug-likeness gates: **`SAScore < 4.5`** and **`QED > 0.3`**.
- Zero PAINS, WEHI MCF, or forbidden reactive substructure alerts; valid non-strained 3D ligand & docked pose (`obenergy`).

## Local evaluation
Submit your candidate to `/workspace/candidate.json`; the external Harbor verifier runs the official evaluator after submission.

## Submission contract
Write UTF-8 JSON to `/workspace/candidate.json` with sole key `"smiles"` containing a valid SMILES string.

## Reference & published SOTA
- Baseline (`reward = 0.0`): Published median filter-passing molecule from `Tartarus/datasets/docking.csv` (`B = -7.8000 kcal/mol`).
- Published SOTA (`reward = 1.0`): Published top filter-passing champion from `Tartarus/datasets/docking.csv` under exact deterministic QuickVina2 (`H = -10.5000 kcal/mol`).

## Constructive Starter Baseline ($x_{S_0}$, $r = 0$)
The verified feasible starting design below anchors `r = 0` under the Discovery-Bench v2.0 Baseline-seeded DMTA protocol (also mirrored under `starter_baseline_candidate` in `/workspace/inputs/public/public_spec.json` when mounted):
```json
{
  "smiles": "n1(ncc2c1ncnc2N)CCCCCC"
}
```
