# D790: 3D Transition-State Reactivity Optimization of *syn*-Sesquinorbornene Dyotropic Rearrangement (`Tartarus` / `Polanyi` + `GFN2-xTB`)

## Black-box external evaluation run
Optimize this fixed scientific design problem within four CPU cores, 8 GiB RAM, and 1,800 seconds per round. **No local ground-truth `xTB` or `Polanyi` 3D quantum-chemical transition-state solver is installed inside the agent container** (only `RDKit`, `NumPy`, `SciPy`, `Pandas`, and `scikit-learn` are available). Every submitted candidate SMILES is evaluated exclusively by the isolated external Harbor verifier (`environment_mode = "separate"`, `--network none`, 4 CPUs, 8 GiB RAM), which validates synthetic accessibility and structural constraints, constructs deterministic 3D reactant/product geometries (`ETKDGv3(seed=42) -> MMFF94 -> GFN2-xTB`), locates and optimizes the 3D dyotropic transition state via `Polanyi` geodesic interpolation + Berny TS optimization (`GFN2-xTB`), and verifies the saddle point via `EllipticEnvelope` geometry checks.

## Scientific & Engineering Objective
Design a *syn*-sesquinorbornene derivative (retaining the core reactive skeleton `C1=CC2CC1C13CC21C1CC3CC1` undergoing concerted intramolecular double-hydrogen transfer from the saturated bridge-adjacent `CH-CH` bond to the facing `C=C` double bond) to **minimize** the combined kinetic-thermodynamic barrier objective (Nigam et al., *Tartarus*, *NeurIPS 2023* Table 4):
$$J = E_a + E_r \quad (\text{kcal/mol})$$
where $E_a = E(\text{TS}) - E(\text{Reactant})$ is the 3D activation barrier and $E_r = E(\text{Product}) - E(\text{Reactant})$ is the reaction enthalpy, both computed at the `GFN2-xTB` quantum-chemical level.

- **Public Baseline ($x_{S_0}$)**: Median *syn*-sesquinorbornene derivative from Tartarus `reactivity.csv` (`C=C1C23C4CCC(C4)C12C1C=CC3C1(N)Cc1ccccc1`, provided in `/workspace/inputs/public/public_spec.json`), achieving **`Ea + Er = 87.8260 kcal/mol`**.
## Hard Chemical & Structural Constraints
1. **Valid Neutral Single-Component Molecule**: Valid canonicalizable SMILES (<= 512 chars), neutral formal charge `0`, zero radical electrons, no isotope labels, elements in `{H, B, C, N, O, F, Si, P, S, Cl, Br, I}`, `14 <= heavy_atoms <= 85`.
2. **Synthetic Accessibility**: RDKit `SA_Score <= 6.0` (exact Tartarus Table 4 constraint).
3. **Reactive Core Preservation**: Must preserve the *syn*-sesquinorbornene reactive scaffold (`substructure_preserver(mol)`) and contain no unstable reactive motifs (peroxides, cyclopropenes, allenes, anhydrides, cyclopropanones `[CX3;r3]=[OX1]`, acyclic imines `[CX3;R0]=[NX2]`, etc.).
4. **3D Transition-State Convergence**: Reactant, product, and 3D transition state must all converge cleanly under `GFN2-xTB` + `Polanyi` with valid reaction-coordinate verification (`Ea > 0`, finite `Ea + Er < 5000`).

## Submission Contract
Write strict UTF-8 JSON to `/workspace/candidate.json`:
```json
{
  "smiles": "C=C1C23C4CCC(C4)C12C1C=CC3C1(N)Cc1ccccc1"
}
```
