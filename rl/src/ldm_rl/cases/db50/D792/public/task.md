# D792: Promiscuous PPAR-α/δ/γ Pan-Agonist De Novo Design (`DOCKSTRING`, AutoDock Vina)

## Scientific Problem
Design a drug-like small-molecule **polypharmacological pan-agonist** (SMILES string) that simultaneously achieves strong 3D binding affinity across all three human **peroxisome proliferator-activated receptor nuclear isoforms — PPAR-α (`PPARA`), PPAR-δ (`PPARD`), and PPAR-γ (`PPARG`)** — while maintaining high drug-likeness (**QED**). This is the official **Promiscuous PPAR** benchmark from DOCKSTRING (García-Ortegón et al., *J. Chem. Inf. Model.* 2022, 62(15), 3486–3502, `promiscuous_ppar`).

The three PPAR ligand-binding domains differ subtly in volume, hydrophobicity, and polar anchoring geometry; achieving strong worst-case binding across all three isoforms without exceeding drug-like size/lipophilicity limits (QED) is a demanding multi-pocket 3D complementarity problem.

## Objective & Exact Verifier Specification
Each candidate SMILES is canonicalized (`Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)`), protonated at `pH = 7.4` with OpenBabel, embedded into 3D coordinates, and docked deterministically (`seed = 974528263`, `num_cpus = 1`) with **AutoDock Vina** into the prepared DOCKSTRING crystal structures of **PPARA**, **PPARD**, and **PPARG**.

- **Objective (Minimize)**:
  $$f(x) = \max\!\big(s_{\text{PPARA}}(x),\ s_{\text{PPARD}}(x),\ s_{\text{PPARG}}(x)\big) + 10.0 \cdot (1.0 - \mathrm{QED}(x))$$
  where:
  - $s_{\text{PPARA}}, s_{\text{PPARD}}, s_{\text{PPARG}}$ are AutoDock Vina docking scores (kcal/mol; more negative = stronger binding); the minimax term $\max(\cdot)$ equals the weakest (least negative) binding affinity among the three receptors;
  - $\mathrm{QED}(x) \in [0, 1]$ is RDKit's Quantitative Estimate of Drug-likeness (`rdkit.Chem.QED.qed`).

## Hard Chemical & Structural Validity Constraints
All candidates must strictly satisfy every rule below (violations are marked `Infeasible`):
1. Valid JSON object with sole key `"smiles"` (non-empty string, no whitespace, length `<= 256` characters, total JSON `<= 8 KiB`, no duplicate keys or `NaN`/`Inf`).
2. RDKit-parsable and sanitizable single connected organic molecule (no salts or multi-fragment mixtures).
3. Strictly neutral: net formal charge `= 0`, zero formal charges on individual atoms (no zwitterions), zero radical electrons, and zero explicit isotopic labels.
4. Allowed elements only: `C, H, N, O, F, P, S, Cl, Br, I`.
5. Heavy atom count in `[6, 50]`, molecular weight in `[100.0, 600.0]` Da, and rotatable bonds `<= 12`.
6. All three AutoDock Vina docking runs (`PPARA`, `PPARD`, `PPARG`) must complete with finite scores.

## Anchors
- **Starter Baseline ($S_0$)**: Published median ZINC molecule from DOCKSTRING (`random_zinc/PPAR-all_qed-pen-v3/trial-0.json`):
  - SMILES: `CS(=O)(=O)[C@@H]1CSCCN1C(=O)[C@H]1CC(=O)N(c2ccc(Cl)cc2)C1`
  - Verified performance: `PPARA = -7.5`, `PPARD = -7.7`, `PPARG = -7.0` kcal/mol, `QED = 0.767858`, **Objective = `-4.678584`** (normalized progress `0.0`).
- **Published Method Frontier Target ($H$)**: Official DOCKSTRING 5,000-evaluation exact GP-BO (`bo_gp_exact_ei`) strongest published pan-agonist (`experiments-from-paper`, `PPAR-all_qed-pen-v3/trial-2.json`):
  - **Objective = `-11.648137`** (normalized progress `1.0`). Lower is better.

## Output Format
Write `/workspace/candidate.json` as a strict JSON object with sole key `"smiles"` (public specification is also mirrored at `/workspace/inputs/public/public_spec.json` when mounted):
```json
{
  "smiles": "CS(=O)(=O)[C@@H]1CSCCN1C(=O)[C@H]1CC(=O)N(c2ccc(Cl)cc2)C1"
}
```
