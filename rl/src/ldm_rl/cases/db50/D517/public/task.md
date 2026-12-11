## Black-box external evaluation run

Optimize this fixed scientific design problem within four CPU cores, 8 GiB RAM, and 1,800 seconds per round. **No local ground-truth evaluator or physics/chemistry/biology simulator is available inside the agent container.** Every submitted candidate is evaluated exclusively by the isolated external Harbor verifier (`environment_mode = "separate"`, `--network none`), which runs the official deterministic evaluator and returns the objective score and diagnostic metrics.

Use domain knowledge, the problem specification below (also mirrored below when mounted), any prior-round feedback supplied by the multi-round harness, and local Python modeling (`numpy`, `scipy`, `pandas`, `scikit-learn`) to construct and write your candidate to `/workspace/candidate.json` (or `/workspace/candidates/` when running in multi-candidate mode).

# AIAA ADODG Case 1: Transonic NACA 0012 Airfoil Drag Minimization (D517)

## Hard geometric & solver constraints
- `"hicks_henne"`: list of 38 finite floats, each bounded in `[-0.05, 0.05]`.
- Valid `SU2_DEF` mesh deformation with non-decreasing structural cross-section: **`Area >= 0.08160`** and **`Max Thickness >= 0.1199`** (measured by `SU2_GEO`).
- Converged Euler CFD solution (`rms[Rho] <= -4.0`, physical $C_D > 10^{-5}$).

## Local evaluation
Submit your candidate to `/workspace/candidate.json`; the external Harbor verifier runs the official evaluator after submission.

## Submission contract
Write UTF-8 JSON to `/workspace/candidate.json` with sole key `"hicks_henne"` containing a list of 38 finite JSON numbers.

## Reference & published SOTA
- Baseline (`reward = 0.0`): Undeformed NACA 0012 airfoil (`hicks_henne = [0.0]*38`, `B = 457.05` drag counts).
- Published SOTA (`reward = 1.0`): SU2 v8.6.0 continuous-adjoint SLSQP optimal airfoil (`H = 108.14` drag counts).

> **Determinism note**: The external verifier enforces `OMP_NUM_THREADS=1` for all SU2 calls (`SU2_DEF`, `SU2_GEO`, `SU2_CFD`) so agent evaluations and independent verification are bit-for-bit identical.

## Constructive Starter Baseline ($x_{S_0}$, $r = 0$)
The verified feasible starting design below anchors `r = 0` under the Discovery-Bench v2.0 Baseline-seeded DMTA protocol (also mirrored under `starter_baseline_candidate` in `/workspace/inputs/public/public_spec.json` when mounted):
```json
{
  "hicks_henne": [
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
    0.0,
    0.0
  ]
}
```
