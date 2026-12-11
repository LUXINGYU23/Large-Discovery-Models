# D761 — Nearshore 7-Buoy Heaving WEC Array Layout Optimization Seaward of a Vertical Breakwater

## Problem Statement
Optimize the **14-dimensional** horizontal dimensionless coordinates $(x_j/a,\ y_j/a)_{j=1..7}$ of a 7-buoy truncated-cylinder heaving Wave Energy Converter (WEC) array positioned on the seaward side ($x < 0$) of a perfectly reflecting vertical breakwater wall at $x = 0$ to **maximize the array mean Capture Width Ratio**:
$$\mathrm{CWR} = \frac{P_{\mathrm{total}}}{N\, a\, P_{I,\mathrm{unit}}}$$
computed via full 3D linear potential-flow Boundary Element Method (multi-body radiation + diffraction + method-of-images rigid wall reflection) at $k_0 a = 0.40$, $a = h = 5\,\mathrm{m}$, $d = 40\,\mathrm{m}$, $\beta = 0$, and $B_{\mathrm{PTO}} = 2.94\,\rho\,\omega_0 a^3$.

Read `/workspace/inputs/public/public_spec.json` for domain bounds (`x/a in [-180.0, -3.0]`, `y/a in [-90.0, 90.0]`), minimum center-to-center buoy clearance (`dist_ij / a >= 3.0`), and the coarse-grid starting array layout $x_{S_0}$.

## Reference Anchors
- **Starting Coarse-Grid Array Layout ($x_{S_0}, r = 0.0$)**: `CWR = 2.626971`.
- **Published Human Frontier ($H, r = 1.0$)**: `CWR = 2.987145`.

## Submission Contract
Write `/workspace/candidate.json` as:
```json
{"buoy_coords_over_a": [[-15.0, 0.0], [-24.0, 81.0], ...]}
```
containing a list of **exactly 7** `[x_over_a, y_over_a]` pairs.
