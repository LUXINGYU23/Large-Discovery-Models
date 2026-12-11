## Black-box external evaluation run

Optimize this fixed scientific design problem within four CPU cores, 8 GiB RAM, and 1,800 seconds per round. **No local ground-truth evaluator or physics/chemistry/biology simulator is available inside the agent container.** Every submitted candidate is evaluated exclusively by the isolated external Harbor verifier (`environment_mode = "separate"`, `--network none`), which runs the official deterministic evaluator and returns the objective score and diagnostic metrics.

Use domain knowledge, the problem specification below (also mirrored below when mounted), any prior-round feedback supplied by the multi-round harness, and local Python modeling (`numpy`, `scipy`, `pandas`, `scikit-learn`) to construct and write your candidate to `/workspace/candidate.json` (or `/workspace/candidates/` when running in multi-candidate mode).

# ESA GTOP Cassini2 Interplanetary Saturn Rendezvous Trajectory (D304)

Design a 22-variable Multiple Gravity Assist with Deep Space Maneuvers (**MGA-1DSM**) interplanetary trajectory from Earth to Saturn following the **Earth–Venus–Venus–Earth–Jupiter–Saturn (E–V–V–E–J–S)** flyby sequence of the European Space Agency Advanced Concepts Team (**ESA ACT**) GTOP `Cassini2` benchmark, **minimizing total mission $\Delta V$ (km/s)**.

## Submission contract
Write UTF-8 JSON to `/workspace/candidate.json` with sole key `"x"` containing 22 finite floating-point decision variables (departure epoch MJD2000, departure $v_\infty$, launch angles, 5 leg times-of-flight, 5 DSM fractions, 4 flyby pericenter radii, and 4 flyby B-plane angles) within the official box bounds in the explicit 22-variable bounds table below.

## Hard constraints
- Exactly 22 finite real numbers satisfying `lb[i] <= x[i] <= ub[i]` (tolerance `1e-12`).
- Objective evaluated identically by the ESA ACT C++ `Cassini2` Lambert/Kepler astrodynamics propagator (`fcmaes.astro.Cassini2`).

## Exact 22-variable bounds (`lb[i] <= x[i] <= ub[i]`)
```json
{
  "lb": [
    -1000.0,
    3.0,
    0.0,
    0.0,
    100.0,
    100.0,
    30.0,
    400.0,
    800.0,
    0.01,
    0.01,
    0.01,
    0.01,
    0.01,
    1.05,
    1.05,
    1.15,
    1.7,
    -3.141592653589793,
    -3.141592653589793,
    -3.141592653589793,
    -3.141592653589793
  ],
  "ub": [
    0.0,
    5.0,
    1.0,
    1.0,
    400.0,
    500.0,
    300.0,
    1600.0,
    2200.0,
    0.9,
    0.9,
    0.9,
    0.9,
    0.9,
    6.0,
    6.0,
    6.5,
    291.0,
    3.141592653589793,
    3.141592653589793,
    3.141592653589793,
    3.141592653589793
  ]
}
```

## Reference & public incumbent
- Historical baseline — 5,000-sample + Nelder-Mead feasible trajectory (`B = 35.856192` km/s).
- Published incumbent — Official ESA ACT GTOP published `Cassini2` record vector (`H = 8.385155` km/s; literature global record `8.38307` km/s).
