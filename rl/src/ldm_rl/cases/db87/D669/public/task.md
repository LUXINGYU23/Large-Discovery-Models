# D669 v3.0 — Blue TADF OLED Emitter De Novo First-Principles TD-DFT + Breit-Pauli SOC Design

## Scientific Goal
Design a novel, thermally evaporable, blue-emitting Thermally Activated Delayed Fluorescence (TADF) organic molecule (`smiles`) that **maximizes the first-principles steady-state TADF delayed fluorescence rate constant** $\log_{10}(k_{\text{TADF}}(300\text{ K}) / \text{s}^{-1})$ under true spin-orbit-coupled reverse intersystem crossing (RISC) kinetics.

## External First-Principles Verifier Physics (Black-Box)
Every candidate submitted to `/workspace/candidate.json` is evaluated inside an isolated offline verifier running **pure-CPU first-principles hybrid TD-DFT + Breit-Pauli Spin-Orbit Coupling** (zero fitted surrogate weights):
1. **Implicit-host geometry optimization**: Canonicalized neutral SMILES $\to$ deterministic `ETKDGv3` $\to$ `MMFF94s` $\to$ `GFN2-xTB 6.8.0 (--alpb toluene --opt normal)` modeling a low-polarity organic OLED host matrix, with strict bond-graph conservation checks.
2. **First-principles hybrid TD-DFT + Minnesota SMD(toluene)**: `PySCF 2.8.0` **`RI-PBE0/6-31G*`** (`auxbasis=weigend`, `grids.level=1`) with **Minnesota `SMD(toluene)`** (`lebedev_order=11`), followed by Tamm-Dancoff TD-DFT (`TDA`, singlet $S_1$ + triplets $T_1, T_2$).
3. **Exact 1-electron Breit-Pauli Spin-Orbit Coupling & Marcus RISC kinetics** (Samanta–Brédas *JACS* 2017; Gómez-Bombarelli *Nature Materials* 2016):
   - Spin-orbit matrix elements $\langle S_1 | \hat{H}_{\text{SO}} | T_1 \rangle$ and $\langle S_1 | \hat{H}_{\text{SO}} | T_2 \rangle$ via exact PySCF `int1e_prinvxp` with Koseki–Schmidt–Gordon effective nuclear charges $Z_{\text{eff}}$.
   - Einstein radiative rate in toluene ($n = 1.4969$): $k_F = 4.3392\times 10^7 \, n^2 E(S_1)^2 f_L(S_1)$.
   - Marcus RISC rate ($\lambda = 0.20\text{ eV}$, $T = 300\text{ K}$, summing $T_1$ direct and thermally populated $T_2$ spin-vibronic channels):
     $$k_{\text{RISC},j} = \frac{2\pi}{\hbar} \frac{|\langle S_1 | \hat{H}_{\text{SO}} | T_j \rangle|^2 / 3}{\sqrt{4\pi \lambda k_B T}} \exp\!\left(-\frac{(\Delta E_{S_1 T_j} + \lambda)^2}{4\lambda k_B T}\right)$$
   - Exact detailed-balance steady-state TADF rate:
     $$k_{\text{TADF}} = \frac{k_F \cdot k_{\text{RISC}}}{k_F + k_{\text{ISC}} + k_{\text{RISC}}}, \quad k_{\text{ISC}} = 3\,k_{\text{RISC}}\exp\!\left(\frac{\Delta E_{ST}}{k_B T}\right)$$
   - Notice the **triple quantum trade-off**: pure orthogonal donor–acceptor charge transfer minimizes $\Delta E_{ST}$ but simultaneously suppresses BOTH oscillator strength $f_L$ ($k_F \to 0$) AND spin-orbit coupling by **El-Sayed's rule** ($\langle ^1\text{CT} | \hat{H}_{\text{SO}} | ^3\text{CT} \rangle \to 0$, $k_{\text{RISC}} \to 0$). High $k_{\text{TADF}}$ requires simultaneously tuning blue emission energy $E(S_1)$, small $\Delta E_{ST}$, non-zero radiative overlap $f_L$, and El-Sayed-allowed $^3\text{LE}/n\pi^*$ mixing into $T_1/T_2$!

## Submission Format
Write a single JSON object to `/workspace/candidate.json` containing **exact key** `"smiles"`:
```json
{"smiles": "N#Cc1cc(-n2c3ccccc3c3ccccc32)c(-n2c3ccccc3c3ccccc32)cc1C#N"}
```
*(When mounted, a copy of this specification is mirrored at `/workspace/inputs/public/public_spec.json`.)*

## Reference Anchors
- **Starter Baseline ($x_{S_0}$, $r = 0.0$)**: **2CzPN** (Uoyama et al., *Nature* **492**, 234–238, 2012), `"N#Cc1cc(-n2c3ccccc3c3ccccc32)c(-n2c3ccccc3c3ccccc32)cc1C#N"` — verified objective **$S_0 = 1.725991000$** ($\log_{10} k_{\text{TADF}}$).
## Hard Physical & Chemical Constraints (`valid = 1` requires ALL)
1. **Composition**: Neutral single-component organic SMILES, zero formal charge, zero radicals, zero explicit isotopes, elements strictly in `{H, B, C, N, O, F, S, Cl}`.
2. **OLED evaporability & synthetic accessibility**:
   - `220.0 <= MW <= 680.0 Da`, `HeavyAtoms <= 48`, `AromaticRings >= 3`, `RotatableBonds <= 8`, `SA_score <= 4.0`.
3. **OLED operational stability**: Must NOT match any of 22 unstable/quencher SMARTS motifs (nitro, peroxide, azide, isocyanate/isothiocyanate, acyl/sulfonyl halide, free thiol/thiocarbonyl, strained 3/4-rings, acyclic `N~N`, non-aromatic `N~O`, alkyne, terminal alkene, aldehyde, anhydride, ester/lactone, carboxylic/sulfonic acid, free `-OH`, primary `-NH2`, aliphatic `C-[Cl,Br,I]`, hemiacetal/aminal, acyclic imine/oxime, acyclic amide/urea, acyclic Michael enone).
4. **Photophysical & geometric guardrails (`PBE0/6-31G* + SMD(toluene)`)**:
   - **Blue emission window**: $E(S_1) \in [2.55, 3.20]\text{ eV}$ ($387\text{–}486\text{ nm}$).
   - **Non-negative TADF gap**: $\Delta E_{ST} = E(S_1) - E(T_1) \in [0.00, 0.40]\text{ eV}$.
   - **Radiative brightness floor**: $f_L(S_1) \ge 0.005$ (blocks dark orthogonal CT traps).
   - **Geometry integrity**: All covalent bond stretch ratios in `[0.78, 1.25]` and minimum non-bonded heavy-atom distance `>= 1.75 Å`.
