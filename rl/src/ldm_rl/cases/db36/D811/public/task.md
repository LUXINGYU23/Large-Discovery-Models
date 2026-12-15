# D811 — IEEE 118-Bus Congested (PGLib-OPF v21.07 API) Nonlinear AC Optimal Transmission Switching (AC-OTS)

## Scientific Problem
In heavily congested AC power transmission networks, Braess's paradox occurs: strategically switching **off** (opening) a subset of transmission lines can relieve thermal and phase-angle bottlenecks and **dramatically reduce exact nonlinear AC Optimal Power Flow (AC-OPF) generation cost** while strictly satisfying full nonlinear AC Kirchhoff power-flow equations, bus voltage bounds ($V_{\min} \le |V_i| \le V_{\max}$), thermal MVA ratings (`rateA`), phase-angle difference bounds ($\pm 30^\circ$), off-nominal tap transformers, bus shunts, and generator $P/Q$ limits.

You are optimizing the standard **PGLib-OPF `v21.07` `pglib_opf_case118_ieee__api`** congested benchmark (**118 buses, 54 generators, 186 transmission branches**, $2^{186} \approx 9.8 \times 10^{55}$ possible topologies). On this benchmark, linearized DC-OTS topologies are notoriously **AC-infeasible**, while exact MINLP relaxations (LPAC-OTS / QC-OTS) time out after 12 hours.

## Public Network Data & External Verifier
- **Public Grid Specification**: The complete MATPOWER network file is mounted read-only at `/workspace/inputs/public/pglib_opf_case118_ieee__api.m` (along with `/workspace/inputs/public/public_spec.json`). It defines all 118 buses (`Pd, Qd, Gs, Bs, Vmax, Vmin`), 54 generators (`Pmax, Pmin, Qmax, Qmin` + quadratic/linear cost curves), and all 186 branches (`fbus, tbus, r, x, b, rateA, ratio, angle, angmin, angmax`, 1-indexed in row order `1..186`).
- **Strict External Verifier**: Every candidate topology is evaluated offline by the external **`PowerModels.jl 0.21.3` (`ACPPowerModel`) + `Ipopt 1.7.0`** nonlinear AC-OPF solver (NOT present in your container). Do not try to approximate full nonlinear AC-OPF locally with crude scripts—use graph analysis, PTDF/congestion intuition, and experimental feedback returned across rounds!

## Objective & Published Anchors
- **Objective (MINIMIZE)**: Exact nonlinear AC-OPF total generation cost in **`USD/hr`**.
- **Starter Baseline ($x_{S_0}, r = 0.0$)**: All 186 branches closed (`{"open_lines": []}`) $\rightarrow$ **`242236.788758 USD/hr`**.
## Hard Physical & Format Constraints
1. Write one UTF-8 JSON file per candidate containing **one single design object** with **exact single key `"open_lines"`** (do **not** wrap designs in a batch file or a `{"candidates": [...]}` array envelope; submit multiple separate single-candidate `.json` files via `submit_candidates`):
   ```json
   {"open_lines": [12, 24, 57]}
   ```
2. `"open_lines"` must be a list of **unique 1-indexed integers** in `[1, 186]` (no booleans, floats, strings, or duplicates), length `0..90`.
3. **No nonzero-load bus isolation**: Every bus with $|P_d| + |Q_d| > 0$ must remain incident to at least one closed branch.
4. **Exact Nonlinear AC-OPF Convergence**: `PowerModels.jl + Ipopt` must converge (`LOCALLY_SOLVED` or `ALMOST_LOCALLY_SOLVED`) with finite generation cost while satisfying all AC power-flow, voltage, thermal, phase-angle, and generator constraints. Any infeasible topology is rejected (`feasible = false`).
