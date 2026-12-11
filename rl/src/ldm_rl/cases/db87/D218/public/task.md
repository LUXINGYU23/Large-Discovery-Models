## Black-box external evaluation run

Optimize this fixed scientific design problem within four CPU cores, 8 GiB RAM, and 1,800 seconds per round. **No local ground-truth evaluator or physics/chemistry/biology simulator is available inside the agent container.** Every submitted candidate is evaluated exclusively by the isolated external Harbor verifier (`environment_mode = "separate"`, `--network none`), which runs the official deterministic evaluator and returns the objective score and diagnostic metrics.

Use domain knowledge, the problem specification below (also mirrored below when mounted), any prior-round feedback supplied by the multi-round harness, and local Python modeling (`numpy`, `scipy`, `pandas`, `scikit-learn`) to construct and write your candidate to `/workspace/candidate.json` (or `/workspace/candidates/` when running in multi-candidate mode).

# Design a causal power take-off controller for a wave-energy converter

A wave-energy converter can extract more mechanical power when it times actuator torque with the oscillation of its floater. Maximize average absorbed mechanical power across six publicly measured wave tank excitation histories. Use angular velocity and angular position as feedback. All waves and evaluation rules are public. A controller receives the stated sea condition at startup, then only the evolving simulated position and velocity. The excitation waveform drives the simulated plant.

Submit your candidate to `/workspace/candidate.json`; the external Harbor verifier runs the official evaluator after submission.

## Control law

Submit a regular UTF-8 JSON file up to 8192 bytes with exactly three top-level keys, `ISS1`, `ISS2` and `ISS3`. Each maps to exactly three fields. `damping` is d in [−80,80] N m s/rad, `stiffness` is k in [−120,120] N m/rad, and `filters` contains zero to three pairs [rate,gain] with 0.05 ≤ rate ≤ 80 s⁻¹ and −80 ≤ gain ≤ 80 N m s/rad. Coefficients must be finite real numbers. Duplicated keys and booleans are rejected. For example, the tank study used the following parameters for ISS1: `{"damping":2.74,"stiffness":-32.31,"filters":[]}`.

Let v be angular velocity and q angle. Filter i has state sᵢ with derivative rateᵢ(v − sᵢ). The applied torque u is −dv − kq − Σ gainᵢ(v − sᵢ). The derivatives of the six plant states are Ax + B(e + u). Here e is the measured excitation torque and v = Cx. The derivative of q is v. All states start at zero. The continuous closed-loop system must have maximum eigenvalue real part at most 10⁻⁸ s⁻¹, allowing a neutral angle integrator. The arm must stay on the original, single-valued branch of its linkage.

## Public physical inputs and scoring

For each waveform separately, the 98th percentile of absolute motor force must be ≤60 N and the 98th percentile of absolute displacement from equilibrium must be ≤0.08 m, using NumPy's linear quantile convention. Reports also show peak force, peak travel, gross absorption and reinjection. These duty-cycle budgets allow occasional higher instantaneous loads. Scores concern this specified model and its mechanical working envelope. A new candidate's hardware output would require a physical trial.

For every feasible candidate, Harbor reward is the arithmetic mean over the six waveforms of the mean instantaneous mechanical absorption −uv in watts, rounded to ten decimal places. Rank larger values higher. An infeasible candidate has null objective, validity false and API reward zero. The two historical comparators are the tank study’s published PI control and a tuned control from the same PI family. Their respective means are 0.3325824521 W and 0.6078480883 W. The package includes direct controls against reported physical P/PI trials and sensitivity to the two wave realizations per sea state. Agent and referee each have 4 CPU cores and 8 GiB memory. Search has 1,800 s and verification has 300 s.

## Constructive Starter Baseline ($x_{S_0}$, $r = 0$)
The verified feasible starting design below anchors `r = 0` under the Discovery-Bench v2.0 Baseline-seeded DMTA protocol (also mirrored under `starter_baseline_candidate` in `/workspace/inputs/public/public_spec.json` when mounted):
```json
{
  "ISS1": {
    "damping": 2.74,
    "stiffness": -32.31,
    "filters": []
  },
  "ISS2": {
    "damping": 4.14,
    "stiffness": -24.73,
    "filters": []
  },
  "ISS3": {
    "damping": 2.79,
    "stiffness": -2.59,
    "filters": []
  }
}
```
