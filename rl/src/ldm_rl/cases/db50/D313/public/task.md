## Black-box external evaluation run

Optimize this fixed scientific design problem within four CPU cores, 8 GiB RAM, and 1,800 seconds per round. **No local ground-truth evaluator or physics/chemistry/biology simulator is available inside the agent container.** Every submitted candidate is evaluated exclusively by the isolated external Harbor verifier (`environment_mode = "separate"`, `--network none`), which runs the official deterministic evaluator and returns the objective score and diagnostic metrics.

Use domain knowledge, the problem specification below (also mirrored below when mounted), any prior-round feedback supplied by the multi-round harness, and local Python modeling (`numpy`, `scipy`, `pandas`, `scikit-learn`) to construct and write your candidate to `/workspace/candidate.json` (or `/workspace/candidates/` when running in multi-candidate mode).

# IEA Wind Task 37 Case Study 1: 36-turbine wind-farm layout (D313)

Place **36 IEA 3.35-MW reference wind turbines** ($D = 130\,\mathrm{m}$) inside a circular boundary of radius $R = 2000\,\mathrm{m}$ to **maximize Annual Energy Production (AEP, MWh/year)** under the official IEA Wind Task 37 Case Study 1 simplified Bastankhah Gaussian wake model and 16-direction wind rose (specification detailed below).

## Submission contract
Write UTF-8 JSON to `/workspace/candidate.json` with sole key `"turbines"` containing a `36 x 2` array of `[x, y]` coordinates in meters.

## Hard constraints
- Exactly 36 finite 2D turbine positions.
- Circular boundary: $\sqrt{x_i^2 + y_i^2} \le 2000.01\,\mathrm{m}$ for every turbine (matching the 1 cm 2-decimal YAML rounding tolerance of the archived Baker et al. 2019 competition files).
- Minimum separation ($2D$): $\|(x_i, y_i) - (x_j, y_j)\|_2 \ge 260.0 - 10^{-4}\,\mathrm{m}$ for all $i < j$.

## Exact geometric parameters
- `n_turbines = 36`, `boundary_radius_m = 2000.0`, `min_spacing_m = 260.0`, `turb_diam_m = 130.0`, `rated_pwr_w = 3350000.0`.

## Reference & public incumbent
- Historical baseline — official IEA37 initial seed layout `iea37-ex36.yaml` (`B = 737883.10` MWh/yr).
- Published incumbent — Baker et al. (*AIAA SciTech* 2019) competition winner `iea37-par12-opt36.yaml` (`H = 882383.30` MWh/yr).

## Constructive Starter Baseline ($x_{S_0}$, $r = 0$)
The verified feasible starting design below anchors `r = 0` under the Discovery-Bench v2.0 Baseline-seeded DMTA protocol (also mirrored under `starter_baseline_candidate` in `/workspace/inputs/public/public_spec.json` when mounted):
```json
{
  "turbines": [
    [
      0.0,
      0.0
    ],
    [
      666.6667,
      0.0
    ],
    [
      206.0113,
      634.0377
    ],
    [
      -539.3447,
      391.8568
    ],
    [
      -539.3447,
      -391.8568
    ],
    [
      206.0113,
      -634.0377
    ],
    [
      1333.3333,
      0.0
    ],
    [
      1154.7005,
      666.6667
    ],
    [
      666.6667,
      1154.7005
    ],
    [
      0.0,
      1333.3333
    ],
    [
      -666.6667,
      1154.7005
    ],
    [
      -1154.7005,
      666.6667
    ],
    [
      -1333.3333,
      0.0
    ],
    [
      -1154.7005,
      -666.6667
    ],
    [
      -666.6667,
      -1154.7005
    ],
    [
      0.0,
      -1333.3333
    ],
    [
      666.6667,
      -1154.7005
    ],
    [
      1154.7005,
      -666.6667
    ],
    [
      2000.0,
      0.0
    ],
    [
      1879.3852,
      684.0403
    ],
    [
      1532.0889,
      1285.5752
    ],
    [
      1000.0,
      1732.0508
    ],
    [
      347.2964,
      1969.6155
    ],
    [
      -347.2964,
      1969.6155
    ],
    [
      -1000.0,
      1732.0508
    ],
    [
      -1532.0889,
      1285.5752
    ],
    [
      -1879.3852,
      684.0403
    ],
    [
      -2000.0,
      0.0
    ],
    [
      -1879.3852,
      -684.0403
    ],
    [
      -1532.0889,
      -1285.5752
    ],
    [
      -1000.0,
      -1732.0508
    ],
    [
      -347.2964,
      -1969.6155
    ],
    [
      347.2964,
      -1969.6155
    ],
    [
      1000.0,
      -1732.0508
    ],
    [
      1532.0889,
      -1285.5752
    ],
    [
      1879.3852,
      -684.0403
    ]
  ]
}
```
