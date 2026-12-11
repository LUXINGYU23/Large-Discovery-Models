# D830: Mixed-Integer IEEE 118-Bus N-1 Security-Constrained AC Optimal Power Flow (`pandapower`)

## Scientific Problem
Solve a **120-dimensional mixed-integer preventive $N-1$ Security-Constrained AC Optimal Power Flow (SC-ACOPF)** on a stressed **1.15x peak-load IEEE 118-bus transmission grid** (`4,878.3 MW` total active demand, 186 transmission corridors, 13 discrete tap-changing transformers, 53 non-slack generators + 1 slack generator).

Real independent system operators (ISOs) must dispatch generators economically while guaranteeing that the grid survives **any single critical transmission line outage** ($N-1$ security) without thermal cascading or voltage collapse. Under stressed peak loading, naive minimum-cost dispatch overloads multiple $N-1$ corridors above `128%` emergency thermal limits; conversely, naive minimum-loss security dispatch costs `$193,447.65/hr`. Reaching the true economic $N-1$-secure frontier requires jointly optimizing generator active-power merit order, reactive voltage setpoints (`gen_vm_pu`, `slack_vm_pu`), and discrete transformer tap ratios (`trafo_tap_pos`) across the full nonlinear AC Newton-Raphson power flow equations and all 6 monitored $N-1$ contingencies (`lines 29, 128, 2, 30, 85, 126`).

## Design Specification
Read `/workspace/inputs/public/public_spec.json` for exact generator bounds `[p_min_mw, p_max_mw]`, quadratic fuel cost coefficients `(c0, c1, c2)`, slack bus limits, contingency corridor endpoints, and the baseline security dispatch:
- **`gen_p_mw`** (`53 floats`): active power output of generators `0..52` within `[p_min_mw, p_max_mw]`.
- **`gen_vm_pu`** (`53 floats in [0.94, 1.06]`): generator bus voltage setpoints (p.u.).
- **`slack_vm_pu`** (`float in [0.94, 1.06]`): slack bus (`bus 68`) voltage setpoint (p.u.).
- **`trafo_tap_pos`** (`13 integers in {-4, -3, -2, -1, 0, 1, 2, 3, 4}`): discrete transformer tap steps (`1.5%` per tap).
- **Hard AC physical & $N-1$ security constraints**:
  1. Base-case AC Newton-Raphson converges with all 118 bus voltages in `[0.94, 1.06]` p.u., all line loadings `<= 100.0%`, slack `P`/`Q` within bounds, and all 53 generator `Q` within `[min_q_mvar, max_q_mvar]`.
  2. All 6 single-line $N-1$ outages (`lines [29, 128, 2, 30, 85, 126]`) converge with emergency line loading `<= 115.0%` and emergency bus voltages in `[0.92, 1.08]` p.u.

## Objective
**Minimize** total hourly generation fuel cost (`$/hr`): $\sum_g (c_{0,g} + c_{1,g} P_g + c_{2,g} P_g^2) + C_{\text{slack}}(P_{\text{slack}})$.
- Feasible minimum-loss security-constrained baseline (`S0`): `$193,447.65/hr` (`base_max_load = 46.99%`, `n1_max_load = 46.99%`).

## Required Output
Write a strict JSON object to `/workspace/candidate.json` (no NaN/Infinity, no extra keys):
```json
{
  "gen_p_mw": [53 floats],
  "gen_vm_pu": [53 floats],
  "slack_vm_pu": 1.04,
  "trafo_tap_pos": [13 integers in -4..4]
}
```
