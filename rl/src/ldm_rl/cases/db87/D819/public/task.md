# D819 — 3D Turbulent Internal Cooling U-Bend Channel Aerothermal Shape Optimization (162D, OpenFOAM / DAFoam)

## Problem Statement
Design the 3D free-form deformation (FFD) wall geometry (`162` continuous displacements) of an internal gas-turbine **180° cooling U-bend channel** to simultaneously **reduce total pressure loss (`PL = TP1 - TP2`)** and **enhance convective wall heat transfer (`HFX`)** in steady 3D incompressible turbulent RANS flow (**OpenFOAM / DAFoam `DASimpleFoam`**, Spalart-Allmaras turbulence + convective energy transport `T`, `U_inlet = 8.4 m/s`, Ping He et al., *International Journal of Heat and Mass Transfer* 135, 1143–1154, 2019, DOI `10.1016/j.ijheatmasstransfer.2019.05.075`; official `DAFoam/tutorials/UBend_Channel`).

- **3D FFD Parameterization (`D = 162`)**:
  - The FFD lattice (`/workspace/inputs/public/UBendDuctFFDSym.xyz`) surrounds the 180° U-bend section.
  - **6 displacement blocks** (`27` control points each = `162` floats total):
    - `shapexUpper`, `shapeyUpper`, `shapezUpper`: displacements along $(x, y, z)$ of the `9 × 3 = 27` upper-bend FFD control points `pts[7:16, 1, :]`
    - `shapexLower`, `shapeyLower`, `shapezLower`: displacements along $(x, y, z)$ of the `9 × 3 = 27` lower-bend FFD control points `pts[7:16, 0, :]`
  - Box bounds: every displacement in `[-0.04, +0.04]` m.
  - Strict physical feasibility: the IDWarp-deformed 3D volume mesh must have zero inverted/negative cells and `DASimpleFoam` must converge cleanly (`p/T/nuTilda` initial residuals `<= 1e-2`, global continuity error `<= 1e-4`).

## Objective (**MINIMIZE**)
Minimize the official 50/50 normalized aerothermal trade-off objective:
$$J = \frac{0.50}{49.61}(\text{TP}_1 - \text{TP}_2) - \frac{0.50}{305.0}\,\text{HFX}$$
- **Baseline Score ($S_0$, $r = 0$, undeformed U-bend all zeros)**: **`0.03279372`** (`PL = 52.34522`, `HFX = 301.81184`)
## Candidate Schema & Hard Constraints
Write strict JSON to `/workspace/candidate.json` (also mirrored in `/workspace/inputs/public/public_spec.json` when mounted):
```json
{
  "shapexUpper": [0.0, "... (27 floats total) ..."],
  "shapeyUpper": [0.0, "... (27 floats total) ..."],
  "shapezUpper": [0.0, "... (27 floats total) ..."],
  "shapexLower": [0.0, "... (27 floats total) ..."],
  "shapeyLower": [0.0, "... (27 floats total) ..."],
  "shapezLower": [0.0, "... (27 floats total) ..."]
}
```
- Exact 6 keys, each a list of 27 finite non-boolean floats in `[-0.04, 0.04]`.
- The starter baseline $x_{S_0}$ has all 162 entries equal to `0.0`.
