# D900: Deep-Space Multi-Gravity-Assist Interplanetary Trajectory Optimization to Mercury (ESA GTOP Messenger Full, 26D)

## Scientific Problem
Design a fuel-optimal **26-dimensional Multi-Gravity-Assist trajectory with 1 Deep-Space Maneuver per leg (MGA-1DSM)** from Earth to Mercury orbit insertion following the full NASA MESSENGER flyby sequence:
**Earth → Earth → Venus → Venus → Mercury → Mercury → Mercury (resonant braking & capture)**.

This is the exact **ESA Advanced Concepts Team (ACT) GTOP `Messenger (Full)`** astrodynamics problem, famous as one of the hardest continuous global optimization benchmarks in aerospace engineering due to its chaotic multi-revolution Lambert arcs, resonant Mercury flyby phase locking, and deep funnel structure.

## Decision Variables (`trajectory_params`: length 26)
Write `/workspace/candidate.json` with a single key `"trajectory_params"` (array of 26 finite floats strictly within the box bounds in `/workspace/inputs/public/public_spec.json`):
- `[0]` `t0_mjd2000` ∈ `[1900.0, 2200.0]`: Launch epoch (MJD2000 days)
- `[1]` `v_inf_km_s` ∈ `[3.0, 4.05]`: Hyperbolic excess launch speed (km/s)
- `[2..3]` `u_launch, v_launch` ∈ `[0, 1]`: Launch velocity spherical direction parameters
- `[4..9]` `T1..T6` (days): Six leg transfer durations (E–E, E–V, V–V, V–M, M–M₁, M–M₂)
- `[10..15]` `eta1..eta6` ∈ `[0.01, 0.99]`: Fractional coast time before each leg's deep-space maneuver (DSM)
- `[16..20]` `rp1..rp5` (planet radii): Pericenter altitudes at the 5 powered/unpowered planetary swingbys
- `[21..25]` `beta1..beta5` (rad): B-plane flyby inclination angles at the 5 swingbys

## Objective
The hidden external verifier propagates the exact heliocentric Keplerian/Lambert trajectory and swingby hyperbolic rotations via the compiled C++ ESA GTOP `messengerfullC` astrodynamics kernel and returns:
- **Objective (maximize)**: `score = -log10(total_delta_v_km_s)` (equivalently minimizing total mission $\Delta V$ in km/s across all 6 DSMs plus Mercury orbit insertion).
- **Baseline (`S0`)**: `Delta-V = 81.7665 km/s` (`score = -1.912575`, reward `0.0`).
- **Reward `1.0`** corresponds to the hidden published ESA ACT world-record frontier.

## Requirements
- Read exact bounds and baseline payload from `/workspace/inputs/public/public_spec.json`.
- Output strictly valid JSON to `/workspace/candidate.json` (no NaN/Inf, no duplicate keys, no extra keys).
