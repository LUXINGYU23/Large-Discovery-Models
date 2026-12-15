# D812 — Egg Model 3D Channelized Subsurface Reservoir 80D Waterflooding Control Optimization (`OPM Flow`)

## Scientific Problem
Optimize the 10-year waterflooding injection schedule across **8 vertical water injection wells (`INJECT1`–`INJECT8`)** in the canonical **Egg Model** 3D channelized subsurface reservoir (**60 × 60 × 7 grid, 18,553 active cells**, $\Delta x = \Delta y = 8\text{ m}, \Delta z = 4\text{ m}$, porosity $\phi = 0.20$, strongly heterogeneous fluvial high-permeability channels; Jansen et al., *Geosci. Data J.* 2014, DOI `10.1002/gdj3.21`).

High-permeability channels cause early water breakthrough at the 4 producers (`PROD1`–`PROD4`, held at constant BHP = `300 bar`), incurring steep water handling penalties (`$40/Sm³` produced water, `$10/Sm³` injected water) against oil revenue (`$300/Sm³`). Dynamic well-by-well rate scheduling across 10 yearly control periods (`8 × 10 = 80` continuous control variables) redirects sweep into bypassed low-permeability oil zones while suppressing premature water breakthrough.

## Well Layout & Reservoir Physics
- **8 Water Injectors `(i, j)` (max BHP = 420 bar, rate bounds `[0.0, 150.0] Sm³/day`)**:
  `INJECT1 (5,57)`, `INJECT2 (30,53)`, `INJECT3 (2,35)`, `INJECT4 (27,29)`, `INJECT5 (50,35)`, `INJECT6 (8,9)`, `INJECT7 (32,2)`, `INJECT8 (57,6)`.
- **4 Oil Producers `(i, j)` (fixed BHP = 300 bar)**:
  `PROD1 (16,43)`, `PROD2 (35,40)`, `PROD3 (23,16)`, `PROD4 (43,18)`.
- **Strict External Verifier**: Every schedule is solved offline by the full 3D two-phase Darcy porous-media PDE simulator **`OPM Flow 2026.10`** (`libopm-simulators-bin`, NOT installed in your container). Use per-producer oil/water-cut diagnostics and yearly breakthrough curves returned across rounds to infer subsurface channel connectivity and optimize sweep!

## Objective & Published Anchors
- **Objective (MAXIMIZE)**: Exact 10-year waterflooding Net Present Value (NPV) in **Million USD (`M$`)** at `t = 3570 days` (Nilsen et al., *Scientific Reports* 14, 25336, 2024, DOI `10.1038/s41598-024-76916-7`):
  $$\text{NPV} = \frac{300\,\text{FOPT}(3570\text{ d}) - 40\,\text{FWPT}(3570\text{ d}) - 10\,\text{FWIT}(3570\text{ d})}{(1.1)^{30/365} \times 10^6} \quad [\text{M\$}]$$
- **Starter Baseline ($x_{S_0}, r = 0.0$)**: Uniform `80.0 Sm³/day` across all 8 injectors × 10 years (`{"injection_rates": [80.0, ..., 80.0]}`) $\rightarrow$ **`54.175244 M$`** (`FOPT ≈ 497k Sm³`, heavy water breakthrough `FWPT ≈ 1.79M Sm³`).
## Submission Format & Hard Constraints
Write one UTF-8 JSON file per candidate containing **one single design object** with **exact single key `"injection_rates"`** (do **not** wrap designs in a batch file or a `{"candidates": [...]}` array envelope; submit multiple separate single-candidate `.json` files via `submit_candidates`):
- Exact length **`80`** finite floating-point numbers in **`[0.0, 150.0]` Sm³/day**, ordered period-major:
  `injection_rates[p * 8 + w]` for period `p in 0..9` (year `p+1`, 360 days/period) and well `w in 0..7` (`INJECT1`..`INJECT8`).
- Full 3D `OPM Flow` simulation must converge cleanly through `3570 days`.
