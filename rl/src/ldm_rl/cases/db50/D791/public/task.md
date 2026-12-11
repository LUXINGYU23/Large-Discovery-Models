# D791: Selective JAK2 vs. LCK Kinase Inhibitor De Novo Design (`DOCKSTRING`, AutoDock Vina)

## Scientific Problem
Design a drug-like small-molecule inhibitor (SMILES string) for human **Janus kinase 2 (JAK2)** that achieves strong 3D binding affinity in the JAK2 ATP-binding pocket while maintaining **selectivity against the homologous tyrosine kinase LCK** and high drug-likeness (**QED**). This is the official **Selective JAK2** benchmark from DOCKSTRING (García-Ortegón et al., *J. Chem. Inf. Model.* 2022, 62(15), 3486–3502, `selective_jak2`).

JAK2 and LCK share highly conserved kinase hinge motifs and ATP-binding pockets, making selective inhibition challenging: naive high-affinity scaffolds often bind LCK strongly as well, incurring the selectivity penalty, while overly large hydrophobic scaffolds lose QED drug-likeness.

## Objective & Exact Verifier Specification
Each candidate SMILES is canonicalized (`Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)`), protonated at `pH = 7.4` with OpenBabel, embedded into 3D coordinates, and docked deterministically (`seed = 974528263`, `num_cpus = 1`) with **AutoDock Vina** into the prepared DOCKSTRING crystal structures of **JAK2** and **LCK**.

- **Objective (Minimize)**:
  $$f(x) = s_{\text{JAK2}}(x) - \min\!\big(s_{\text{LCK}}(x) - (-8.1),\ 0\big) + 10.0 \cdot (1.0 - \mathrm{QED}(x))$$
  where:
  - $s_{\text{JAK2}}(x)$ is the AutoDock Vina docking score (kcal/mol; more negative = stronger binding) against JAK2;
  - $s_{\text{LCK}}(x)$ is the AutoDock Vina docking score (kcal/mol) against off-target LCK (scores more negative than the ZINC median `-8.1` kcal/mol are penalized linearly; weaker LCK binding `>= -8.1` incurs zero penalty);
  - $\mathrm{QED}(x) \in [0, 1]$ is RDKit's Quantitative Estimate of Drug-likeness (`rdkit.Chem.QED.qed`).

## Hard Chemical & Structural Validity Constraints
All candidates must strictly satisfy every rule below (violations are marked `Infeasible`):
1. Valid JSON object with sole key `"smiles"` (non-empty string, no whitespace, length `<= 256` characters, total JSON `<= 8 KiB`, no duplicate keys or `NaN`/`Inf`).
2. RDKit-parsable and sanitizable single connected organic molecule (no salts or multi-fragment mixtures).
3. Strictly neutral: net formal charge `= 0`, zero formal charges on individual atoms (no zwitterions), zero radical electrons, and zero explicit isotopic labels.
4. Allowed elements only: `C, H, N, O, F, P, S, Cl, Br, I`.
5. Heavy atom count in `[6, 50]`, molecular weight in `[100.0, 600.0]` Da, and rotatable bonds `<= 12`.
6. Both AutoDock Vina docking runs (`JAK2` and `LCK`) must complete with finite scores.

## Anchors
- **Starter Baseline ($S_0$)**: Published median ZINC molecule from DOCKSTRING (`random_zinc/trial-0.json`):
  - SMILES: `CC[C@@H](C)CC(=O)N(CC)[C@H](C)CNC(=O)c1cccnc1C1CC1`
  - Verified performance: `JAK2 = -7.2 kcal/mol`, `LCK = -6.7 kcal/mol`, `QED = 0.746301`, **Objective = `-4.663010`** (normalized progress `0.0`).
- **Published Method Frontier Target ($H$)**: Official DOCKSTRING 5,000-evaluation exact GP-BO (`bo_gp_exact_ei`) best published molecule (`experiments-from-paper`, `JAK2-not-LCK-v2_qed-pen-v3`):
  - **Objective = `-11.182718`** (normalized progress `1.0`). Lower is better.

## Output Format
Write `/workspace/candidate.json` as a strict JSON object with sole key `"smiles"` (public specification is also mirrored at `/workspace/inputs/public/public_spec.json` when mounted):
```json
{
  "smiles": "CC[C@@H](C)CC(=O)N(CC)[C@H](C)CNC(=O)c1cccnc1C1CC1"
}
```
