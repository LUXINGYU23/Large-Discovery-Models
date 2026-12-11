# D839: Nonlinear Hysteretic 8-Story Steel Moment-Frame Seismic Retrofit & Damper / BRB Co-Design (40D)

Optimize **40 structural and seismic-retrofit variables** across an 8-story, 2-bay ASTM A992 steel moment-resisting building frame (`col_ext_scale[0..7]`, `col_int_scale[0..7]`, `beam_scale[0..7]`, nonlinear fluid viscous dampers `viscous_damper_c[0..7]`, and Buckling-Restrained Braces `brb_fy_mn[0..7]`), evaluated by UC Berkeley **OpenSeesPy** nonlinear dynamic time-history FEM (`Steel02` Menegotto-Pinto fiber elements + `PDelta` geometric nonlinearity + Newmark-$\beta$) across **3 hidden multi-hazard earthquake records** (near-fault pulse, soft-soil long-period basin, and high-frequency subduction).

## Objective
**Minimize** worst-case peak inter-story drift ratio `max_IDR [%]` across all 8 stories and all 3 earthquakes.

## Hard Constraints
1. **Total structural + retrofit budget**: $\text{cost} \le \$0.62\text{M}$ (erected steel + viscous dampers + BRBs).
2. **Non-structural acceleration limit**: peak floor acceleration $\text{PFA}_{\max} \le 1.05\text{ g}$.
3. **Repairability / residual plastic drift**: post-earthquake residual inter-story drift $\le 0.30\%$.
4. **No P-Delta collapse**: all 3 nonlinear dynamic time-history analyses must converge cleanly to $t = 11.0\text{ s}$.

## Baseline & Output Format
See `/workspace/inputs/public/public_spec.json` for geometry, cost law, bounds, and the feasible baseline (`baseline_score = 2.3208%`).
Write your candidate JSON to `/workspace/candidate.json` with exact keys:
```json
{"col_ext_scale": [...8...], "col_int_scale": [...8...], "beam_scale": [...8...], "viscous_damper_c": [...8...], "brb_fy_mn": [...8...]}
```
