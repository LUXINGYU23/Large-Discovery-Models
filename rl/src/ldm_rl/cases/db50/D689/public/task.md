# D689: AIAA ADODG Case 2 Viscous Transonic RAE 2822 Airfoil Drag Minimization (SU2 v8.6.0 SA-RANS)

## Scientific Objective
Minimize the total viscous + wave **drag coefficient in drag counts** ($10^4 C_D$) of a transonic supercritical airfoil derived from the **RAE 2822** baseline under the official **AIAA Aerodynamic Design Optimization Discussion Group (ADODG) Benchmark Case 2** conditions, featuring real transonic shock–boundary-layer interaction (SBLI) simulated by deterministic single-threaded **SU2 v8.6.0** Spalart-Allmaras (SA) RANS CFD:

- **Flow conditions**: $M_\infty = 0.734$, $\mathrm{Re} = 6.5 \times 10^6$, fixed lift $C_L = 0.824$ (adjusted via SU2 `FIXED_CL_MODE=YES`), fully turbulent Spalart-Allmaras RANS on the official SU2 `mesh_RAE2822_turb.su2` O-grid.
- **Shape parameterization (`38` Hicks-Henne bumps)**:
  - `dv[0..18]`: lower surface (`side = 0`) bump amplitudes at $x/c = 0.05, 0.10, \dots, 0.95$.
  - `dv[19..37]`: upper surface (`side = 1`) bump amplitudes at $x/c = 0.05, 0.10, \dots, 0.95$.
  - Each value `dv[i]` is bounded to `[-0.20, +0.20]` and scaled into `SU2_DEF` by `dv_scale_to_su2 = 0.001` (matching SU2 v8.6.0's `HICKS_HENNE` physical amplitude convention). Note: on `side = 0` (lower), positive `dv` shifts the lower surface downward (increasing thickness/area and reflexing aft loading upward to reduce nose-down pitching moment `CMz`); on `side = 1` (upper), positive `dv` shifts the upper surface upward.

## Hard Constraints (All Required for `valid = 1`)
1. **Exact JSON schema**: `/workspace/candidate.json` contains exact key `"dv"` mapping to a list of 38 finite floats in `[-0.20, 0.20]`.
2. **Valid mesh deformation**: `SU2_DEF` succeeds without inverted cells.
3. **ADODG Case 2 Area constraint**: Cross-sectional area $A \ge A_{\text{init}} = 0.0778446$ (computed by `SU2_GEO`).
4. **Structural thickness floor**: Maximum thickness $\ge 0.10$.
5. **ADODG Case 2 Lift constraint**: Converged $|C_L - 0.824| \le 0.005$ with RANS density residual `rms[Rho] <= -4.0`.
6. **ADODG Case 2 Pitching moment constraint**: $C_m \ge -0.092$, i.e. SU2 moment coefficient `CMz <= 0.092`.

## Reference Benchmarks & Normalized Progress Coordinate
- **Direction**: **Minimize** drag counts ($10^4 C_D$).
- **Starter baseline $x_{S_0}$ ($r = 0.0$)**: Minimal feasible trailing-edge-adjusted RAE 2822 satisfying `CMz <= 0.092` and `Area >= 0.0778446` (`CD = 214.5758` counts, `CMz = 0.09120`, `Area = 0.0780528`). Unmodified RAE 2822 (`dv = 0`) has `CD = 208.53` counts but slightly violates the ADODG pitching moment limit (`CMz = 0.09668 > 0.092`).
- **Converged gradient/adjoint frontier $H$ ($r = 1.0$)**: **`122.6022` drag counts** (`CMz = 0.09088`, `Area = 0.0779158`), matching the AIAA ADODG Case 2 community SA-RANS viscous RAE 2822 drag minimization band (~105–125 counts across mesh families; Carrier et al. AIAA 2014; He et al. *AIAA Journal* 2019).
- **Progress coordinate (unbounded above 1.0)**:
  $$r(C_D) = \frac{214.575842 - 10^4 C_D}{214.575842 - 122.602212}$$

## Complete Feasible Starter Candidate $x_{S_0}$ (`CD = 214.5758` counts, $r = 0.0$)
```json
{
  "dv": [
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.00375,
    0.00625,
    0.00875,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0
  ]
}
```
