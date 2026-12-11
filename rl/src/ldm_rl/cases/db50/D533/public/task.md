## Black-box external evaluation run

Optimize this fixed scientific design problem within four CPU cores, 8 GiB RAM, and 1,800 seconds per round. **No local ground-truth evaluator or power-system simulator is available inside the agent container.** Every submitted candidate is evaluated exclusively by the isolated external Harbor verifier (`environment_mode = "separate"`, `--network none`), which runs the official deterministic evaluator and returns the objective score and diagnostic metrics.

Use domain knowledge, the problem specification below (also mirrored at `/workspace/inputs/public/public_spec.json` when mounted), any prior-round feedback supplied by the multi-round harness, and local Python modeling (`numpy`, `scipy`, `pandas`, `scikit-learn`) to construct and write your candidate to `/workspace/candidate.json` (or `/workspace/candidates/` when running in multi-candidate mode).

# Robust coordinated tuning of 16 power-system stabilisers, 68-bus NETS-NYPS system (D533)

The IEEE PES Task Force 16-machine, 68-bus benchmark: a reduced-order equivalent of the New England Test System (NETS, G1-G9) and the New York Power System (NYPS, G10-G13), plus three neighbouring areas represented by large equivalent machines (G14-G16). NETS and NYPS are joined by three double-circuit tie corridors (buses 60-61, 53-54 and 27-53) carrying about 700 MW. With the fast static exciters and no stabilisers the system is small-signal unstable: an electromechanical mode near 1 Hz is negatively damped. Every machine carries one speed-input power system stabiliser. You must tune all 16 of them together so that **every oscillatory mode is well damped in all seven operating conditions at once**.

## Model used by the official evaluator (ANDES 2.0.0, deterministic, CPU)
- Network, loads, transformers and machine data exactly as in the IEEE PES Task Force benchmark data for the 16-machine 68-bus system (2013 report). All machines are represented by the sub-transient round-rotor model (GENROU), with no damper coefficient (D = 0) and no governors (constant mechanical power).
- Excitation on every machine: static exciter, time constant TA = 0.05 s, gain T'do/(2·TA) (a moderate gain set by each machine's d-axis open-circuit transient time constant), no limits.
- Stabiliser on every machine (rotor-speed input):
  `Vs = K · sTw/(1+sTw) · (1+sT1)/(1+sT2) · (1+sT3)/(1+sT4)`, washout Tw = 10 s (fixed), output limited to [-0.10, +0.15] pu (limits only matter in the fault simulation).
- Seven operating conditions (tie flow 700 MW in all):
  1. `case1_base_CI`: base case, constant-impedance loads;
  2. `case2_out_53_54`: one 53-54 tie circuit out;
  3. `case3_out_60_61`: one 60-61 tie circuit out;
  4. `case4_out_27_53`: one 27-53 tie circuit out;
  5. `case7_50CI_50CC`: loads 50 % constant impedance, 50 % constant current;
  6. `case8_50CI_50CP`: loads 50 % constant impedance, 50 % constant power;
  7. `case9_out_53_54_and_60_61`: one 53-54 circuit and one 60-61 circuit out.

## Objective (maximize)
`zeta_min` = the smallest damping ratio `-Re(λ)/|λ|` over all oscillatory eigenvalues (frequency > 0.01 Hz) of the linearised system, taken over all seven operating conditions. The two zero eigenvalues of the rotor-angle and speed references (|λ| ≤ 1e-3) are excluded.

## Hard feasibility checks (any failure → infeasible, reward 0)
- In every operating condition, every eigenvalue (other than the two reference eigenvalues) must have a negative real part. This includes exciter and stabiliser control modes.
- Large-disturbance test: with one 60-61 circuit out, a 70 ms three-phase fault at bus 53, cleared by removing the faulted 53-54 circuit, must be simulated to 15 s with the stabiliser output limits active. It must not diverge or lose synchronism (maximum rotor-angle spread < 180°), and relative rotor speeds must settle (deviation < 1e-3 pu over 12-15 s).
- All parameters inside the bounds below; strict JSON (no NaN/Infinity, no booleans, no strings for numbers, no extra or missing keys).

## Submission contract
Write UTF-8 JSON to `/workspace/candidate.json`:
```json
{"units": {"G1": {"K": 5.0, "T1": 0.1, "T2": 0.01, "T3": 0.1, "T4": 0.01},
            "G2": {...}, ..., "G16": {...}}}
```
Bounds for every unit: `K ∈ [0, 20]` pu, `T1, T2, T3, T4 ∈ [0.01, 1.0]` s. 80 parameters in total. `K = 0` switches that unit's stabiliser off.

## Reward
`reward = max(0, (zeta_min − B) / (C − B))`, not capped above 1.
- Baseline (`reward = 0.0`): a published coordinated gain-tuning design for this system that targets 5 % damping, re-scored by this evaluator: `B = 0.046764`.
- Published reference (`reward = 1.0`): the strongest coordinated design published in the same study (targeting 15 % damping), re-scored by this evaluator: `C = 0.140634`.
