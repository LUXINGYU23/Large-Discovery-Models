# D660 v3.0 — Aqueous Reversible CO₂ Chemisorption Amine Solvent De Novo First-Principles DFT Design

## Scientific Goal
Design a novel, synthetically accessible, thermally and oxidatively stable aqueous organic amine solvent (`smiles`) that **maximizes reversible cyclic CO₂ working capacity** $\Delta C_{\text{cyclic}}$ (in `mol CO2 / kg_amine`) between coal/flue-gas post-combustion absorption ($T_{\text{abs}} = 40\,^\circ\text{C} = 313.15\text{ K}$, $P_{\text{CO}_2} = 0.12\text{ bar}$) and thermal stripper regeneration ($T_{\text{des}} = 120\,^\circ\text{C} = 393.15\text{ K}$, $P_{\text{CO}_2} = 0.05\text{ bar}$).

## External First-Principles Verifier Physics (Black-Box)
Every candidate submitted to `/workspace/candidate.json` is evaluated inside an isolated offline verifier running **multi-conformer first-principles quantum chemistry** (pure CPU, zero fitted parameters, zero ad-hoc figure-of-merit weights):
1. **Multi-conformer geometry & RRHO thermochemistry**: Canonicalized neutral amine $A$, lowest-free-energy carbamate anion $A\text{COO}^-$ (over unique nucleophilic `-NH-`/`-NH2` sites), and lowest-free-energy protonated ammonium $AH^+$ (over unique aliphatic amine sites) undergo deterministic `ETKDGv3` conformer generation (12 conformers) $\to$ MMFF94s ranking $\to$ top-3 `GFN2-xTB 6.8.0 (--alpb water --opt normal)` optimization $\to$ `--ohess normal` RRHO enthalpy/Gibbs thermal corrections ($H_{\text{corr}}, G_{\text{corr}}$).
2. **First-principles range-separated hybrid DFT + Minnesota SMD(water)**: Electronic energies are computed at **`PySCF 2.8.0` `ωB97X/def2-SVPD` (`density_fit`, `auxbasis=def2-universal-jkfit`) + Minnesota `SMD(water)`** (`lebedev_order=17`, `grids.level=2`). Gas-phase `ωB97X/def2-SVPD` on neutral $A$ yields exact $\Delta G_{\text{solv}}^{\text{SMD}}$.
3. **Exact 2:1 stoichiometric mass-action equilibrium**:
   $$2 A\text{(aq)} + \text{CO}_2\text{(g)} \rightleftharpoons A\text{COO}^-\text{(aq)} + AH^+\text{(aq)}$$
   With $\Delta H_{298}$ and $\Delta S_{298} = (\Delta H_{298} - \Delta G_{298})/298.15\text{ K}$, the van 't Hoff equilibrium constant $K(T) = \exp(-(\Delta H_{298} - T\Delta S_{298})/(RT))$ determines the exact closed-form molar loading $\alpha(T,P) = \frac{\sqrt{K(T)P}}{1 + 2\sqrt{K(T)P}} \in [0, 0.5]$ and reversible cyclic working capacity:
   $$\Delta C_{\text{cyclic}} = \frac{1000}{M_w} \big[\alpha(313.15\text{ K}, 0.12\text{ bar}) - \alpha(393.15\text{ K}, 0.05\text{ bar})\big] \quad [\text{mol CO}_2 / \text{kg amine}]$$
   Notice the natural Sabatier trade-off: over-binding amines cannot desorb at $120\,^\circ\text{C}$, whereas under-binding amines fail to capture CO₂ at $40\,^\circ\text{C}$.

## Submission Format
Write a single JSON object to `/workspace/candidate.json` containing **exact key** `"smiles"` (no extra keys, no duplicate keys, no salts/multi-fragments):
```json
{"smiles": "NCCO"}
```
*(When mounted, a copy of this specification is mirrored at `/workspace/inputs/public/public_spec.json`.)*

## Reference Anchors
- **Starter Baseline ($x_{S_0}$, $r = 0.0$)**: Monoethanolamine (**MEA**, Rochelle *Science* 2009), `{"smiles": "NCCO"}` — verified objective **$S_0 = 1.344813\text{ mol CO}_2/\text{kg}$**.
## Hard Physical & Chemical Constraints (`valid = 1` requires ALL)
1. **Composition**: Neutral single-component organic SMILES, zero formal charge, zero radicals, zero explicit isotopes, elements strictly in `{H, C, N, O}`.
2. **Molecular envelope & synthetic accessibility**:
   - `60.0 <= MW <= 260.0 Da`, `4 <= HeavyAtoms <= 18`, `1 <= n_nucleophilic_aliphatic_amines <= 5` (`-NH-`/`-NH2`, non-aromatic, non-amide).
   - `SA_score <= 3.5`, `LogP <= 1.0`, `TPSA >= 35.0 Å²`.
3. **Aqueous stripper stability (120 °C)**: Must NOT match any of 24 unstable/hydrolyzable/reactive motifs: aminals (`C(N)N`), hemiaminals/hemiacetals (`C(O)(N|O)`), `N~N` hydrazines, `N~O` hydroxylamines/oximes, peroxides, strained 3/4-membered rings, enamines, enols/vinyl ethers, imines/hydrazones, alkynes, alkenes, nitriles, amides/lactams, ureas/carbamates, esters/lactones, anhydrides, carboxylic/carbonic acids, aldehydes, ketones, nitro, azides, isocyanates, anilines, epoxides/oxetanes.
4. **First-principles quantum guardrails (`ωB97X/def2-SVPD + SMD(water)`)**:
   - **Non-volatility / water miscibility**: $\Delta G_{\text{solv}}^{\text{SMD}} \le -6.0\text{ kcal/mol}$.
   - **Oxidative stability (flue-gas O₂ resistance)**: $E_{\text{HOMO}}^{\text{SMD}} \le -8.70\text{ eV}$.
   - **Electronic stability**: $\Delta E_{\text{HOMO–LUMO}}^{\text{SMD}} \ge 5.0\text{ eV}$.
   - **Geometry integrity**: Across neutral, carbamate, and ammonium optimized structures, all covalent bond stretch ratios in `[0.78, 1.25]` and minimum non-bonded heavy-atom distance `>= 1.75 Å`.
