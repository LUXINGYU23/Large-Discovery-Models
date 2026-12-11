# D913: 3D Full-Wave RF Dual-Band (2.4/5.5 GHz) Slotted Microstrip Patch & Parasitic Antenna Design (openEMS FDTD, 32D)

## Scientific Problem
Design a **32-parameter planar 3D RF microstrip antenna** on a 68 × 68 mm² Rogers RO4350B substrate (`ε_r = 3.48`, `κ = 0.003 S/m`, PEC ground plane) that simultaneously achieves deep broadband 50 Ω impedance matching across **both Wi-Fi / 5G ISM bands**:
- **Band 1**: `2.40 – 2.48 GHz`
- **Band 2**: `5.15 – 5.85 GHz`

Every candidate is solved in full 3D time-domain Maxwell's equations by the compiled **openEMS v0.0.35 + CSXCAD C++ 3D FDTD** engine (`--numThreads=1`, 14,000 timesteps, Mur ABC + PEC ground, lumped 50 Ω coaxial probe excitation + exact voltage/current port integrals).

## Decision Variables (32D, `/workspace/candidate.json`)
- `"patch_feed"` (8 floats): `[px_neg, px_pos, py_neg, py_pos, xf_frac, yf_frac, h_sub_mm, pad_r_mm]`
- `"slots"` (3 × 4 floats): 3 rectangular slots etched out of the main copper patch `[cx_frac, cy_frac, wx_mm, wy_mm]`
- `"parasitics"` (3 × 4 floats): 3 coupled parasitic microstrip resonator strips `[cx_mm, cy_mm, wx_mm, wy_mm]`

## Objective & Constraints
- **Objective (maximize)**: `score = min(min_{f in B1} RL_dB(f), min_{f in B2} RL_dB(f)) + 0.15 * mean_{f in B1 U B2} RL_dB(f)` where `RL_dB(f) = -20*log10(|S11(f)|)`.
- **Hard constraints**: feed probe `>= 2.0 mm` inside main patch; every etched slot `>= 1.5 mm` from feed probe; all parasitic strips within `[-34, +34] mm`; passive `max |S11| <= 1.05`.
- **Baseline (`S0`)**: `score = 0.9197 dB` (reward `0.0`).

Read exact bounds from `/workspace/inputs/public/public_spec.json` and write strictly valid JSON to `/workspace/candidate.json`.
