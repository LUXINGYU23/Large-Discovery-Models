## Black-box external evaluation run

Optimize this fixed scientific design problem within four CPU cores, 8 GiB RAM, and 1,800 seconds per round. **No local ground-truth evaluator or physics/chemistry/biology simulator is available inside the agent container.** Every submitted candidate is evaluated exclusively by the isolated external Harbor verifier (`environment_mode = "separate"`, `--network none`), which runs the official deterministic evaluator and returns the objective score and diagnostic metrics.

Use domain knowledge, the problem specification below (also mirrored below when mounted), any prior-round feedback supplied by the multi-round harness, and local Python modeling (`numpy`, `scipy`, `pandas`, `scikit-learn`) to construct and write your candidate to `/workspace/candidate.json` (or `/workspace/candidates/` when running in multi-candidate mode).

# Lifting Transonic NACA 0012 Constrained Airfoil Drag Minimization (D518)

## Hard geometric & aerodynamic constraints
- `"hicks_henne"`: list of 38 finite floats, each bounded in `[-0.05, 0.05]`.
- Structural constraints (`SU2_GEO`): **`Area >= 0.08160`** and **`Max Thickness >= 0.1199`**.
- Aerodynamic constraints (`SU2_CFD`): **`C_L >= 0.3280`** (cruise lift maintained at or above baseline NACA 0012), **`|C_Mz| <= 0.050`** (pitching-moment trim bound), and **`rms[Rho] <= -4.0`** (converged Euler flow).

## Local evaluation
Submit your candidate to `/workspace/candidate.json`; the external Harbor verifier runs the official evaluator after submission.

## Submission contract
Write UTF-8 JSON to `/workspace/candidate.json` with sole key `"hicks_henne"` containing a list of 38 finite JSON numbers.

## Reference & published SOTA
- Baseline (`reward = 0.0`): Undeformed NACA 0012 airfoil at $M=0.80, \alpha=1.25^\circ$ (`hicks_henne = [0.0]*38`, `B = 215.01` drag counts, $C_L \approx 0.3285$).
- Published SOTA (`reward = 1.0`): SU2 v8.6.0 continuous-adjoint SLSQP constrained optimal airfoil (`H = 30.77` drag counts, $C_L \approx 0.3348$).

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
