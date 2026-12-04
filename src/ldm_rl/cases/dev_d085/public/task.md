# Lake Mendota mixing model

Recover Lake Mendota's seasonal thermocline with a conservative mixing law. Submit a transferable
law for heat redistribution in the upper 20 m, conserving the supplied upper-column heat budget.
The data cover 1-, 3-, and 7-day trajectories in 2012, 2016, and 2017. Minimize the objective,
which combines normalized temperature, gradient, and thermocline-depth errors across the panels.

Submit a JSON object of at most 8,192 bytes. Required fields and ranges are:

- `model_weights`: three numbers from 0 to 10 with sum at least 0.00001;
- `model_share`: 0–2; `memory`: 0.05–5000 days; `penetration`: 0.1–50 m;
- `surface_share`: −2–2; `mix`: 0–3; `wind_power`: 0–5; `strat`: 0–25;
- `mix_depth`: 0.1–60 m; `weather`: −1–1.

Optional `depth_memory` has `depth` in 0.1–60 m and `surface`, `wind`, and `stability` in −8–8.
There may be up to six distinct `entrainment` terms, each an array of surface depth (0.05–25),
wind depth coefficient (0–30), density resistance (0–100), and daily exchange fraction (0–1).
An optional `entrainment_gate` is a three-element array `[mode, threshold, width]`, where mode is
`wind`, `heat_loss`, `contrast`, or `cooling`, threshold is −50–50, and width is 0.005–50; it
requires at least one entrainment term. Optional
`storms` are up to six distinct arrays of amplitude (0–2), wind threshold (0–25), and width
(0.02–15). Additional keys, duplicate JSON keys, and nonfinite numbers are invalid.
