# D815 — 3D Wing RANS Aerodynamic Shape Optimization (`AIAA ADODG3_Wing`, 126D)

## Scientific Objective
Minimize the total 3D aerodynamic drag coefficient **`CD`** (induced + pressure + viscous skin-friction drag, dimensionless) of the rectangular NACA 0012 wing (`chord = 1.0 m`, `semi-span = 3.0 m`, `AR = 6.0`, `U0 = 100 m/s`, `Mach = 0.288`, `p0 = 101325 Pa`, `T0 = 300 K`) governed by compressible steady Spalart-Allmaras RANS (`OpenFOAM v1812 / DAFoam DARhoSimpleFoam`, 435,456 cells), subject to exact lift, volume, thickness, and leading/trailing-edge constraints.

## Reference Materials in `/workspace/inputs/public/`
- `/workspace/inputs/public/public_spec.json`: Complete problem physics, baseline (`CD = 0.018679` at `aoa = 4.920945°`, `twist = [0]*5`, `shape = [0]*120`), FFD layout, and exact constraint formulas.
- `/workspace/inputs/public/wingFFD.xyz`: Exact Plot3D coordinates of the `10 × 2 × 6` Free-Form Deformation (FFD) control box (`x ∈ [-0.01, 1.01]`, `y ∈ [-0.07, 0.07]`, `z ∈ [0.0, 3.1]`).

## Output Format (`/workspace/candidate.json`)
Write a strict JSON object with **exact keys** `twist`, `shape`, `aoa`:
```json
{
  "twist": [t1, t2, t3, t4, t5],
  "shape": [s0, s1, ..., s119],
  "aoa": 4.920945
}
```
- `twist`: 5 floats in `[-10.0, 10.0]` deg (spanwise twist at FFD sections `k = 1..5` about quarter-chord `x = 0.25`; root `k = 0` is fixed at `0°`; negative `twist` = nose-down washout).
- `shape`: 120 floats in `[-1.0, 1.0]` m ordered as `idx = i*12 + j*6 + k` (`i = 0..9` LE→TE, `j = 0` lower / `j = 1` upper, `k = 0..5` root→tip).
- `aoa`: float in `[0.0, 10.0]` deg (freestream angle of attack).

## Hard Physical & Geometric Constraints
1. **Lift**: `CL >= 0.3745` (target `CL = 0.375`).
2. **Volume**: `volcon >= 0.9995` (internal volume ≥ 99.95% of baseline NACA 0012).
3. **Local Thickness**: `0.50 <= thickcon <= 3.00` at all `25 × 30 = 750` span-chord stations (`x ∈ [0.02, 0.95]`, `z ∈ [0.001, 2.9]`).
4. **Exact Linear LE/TE Constraints**:
   - Leading edge (`i = 0`): `|shape[k] + shape[6 + k]| <= 1e-4` for `k = 0..5`.
   - Trailing edge (`i = 9`): `|shape[108 + k] + shape[114 + k]| <= 1e-4` for `k = 0..5`.
5. **Mesh & RANS Solver Convergence**: Smooth deformation (no inverted cells) and `DARhoSimpleFoam` convergence to minimal residual `<= 1e-6`.
