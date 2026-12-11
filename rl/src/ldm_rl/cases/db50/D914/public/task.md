# D914: Industrial PET-Recycling Hydrolase (PETase 6EQE) 36-Site 3D Core-Cluster Thermostability Redesign (EvoEF2 C++)

## Scientific Problem
Redesign **36 tightly packed 3D core-cluster residue positions** (forming **75 pairwise Cβ–Cβ contacts `<= 6.5 Å`** across three buried structural neighborhoods) of the non-pathogenic industrial plastic-degrading enzyme *Ideonella sakaiensis* **PETase** (PDB `6EQE`) to maximize folding thermostability in the compiled **EvoEF2 C++** physical atomic force field (van der Waals, electrostatics, hydrogen bonding, desolvation, and rotamer packing).

All catalytic and structural disulfide sites (`S160`, `D206`, `H237`, `Y87`, `M161`, `C203–C239`, `C273–C289`) and every residue within `7.5 Å` of the active site are strictly frozen.

## Objective & Hard Biophysical Constraints
- **Objective (maximize)**: Thermostability energy gain `ddG_gain = E_WT - E_mut` [EvoEF2 REU], evaluated via 3D side-chain repacking (`BuildMutant`) + full structural stability scoring (`ComputeStability`).
- **Hard constraints**:
  1. `"sequence_36"` is a 36-character uppercase string over the 20 canonical amino acids (`ACDEFGHIKLMNPQRSTVWY`) corresponding to the 36 ordered positions in `/workspace/inputs/public/public_spec.json`.
  2. Substitution budget: at most **18 substitutions** from wild-type (`n_mut <= 18`).
  3. Biophysical charge neutrality: net formal charge shift `|net_charge(mut) - net_charge(WT)| <= 2` (`D/E = -1`, `K/R = +1`).
- **Baseline (`S0`)**: Wild-type `6EQE` (`ddG_gain = 0.0 REU`, `E_WT = -1401.0200 REU`, reward `0.0`).

Read the exact 36 residue indices and wild-type sequence from `/workspace/inputs/public/public_spec.json` and write strictly valid JSON `{"sequence_36": "..."}` to `/workspace/candidate.json`.
