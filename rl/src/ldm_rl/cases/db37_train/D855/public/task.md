# D855: Whole-Building Large Office Envelope, Fenestration & HVAC Control Co-Optimization

## Scientific Context
You are co-optimizing the glazing geometry, supply-air psychrometric design, and unoccupied thermal setback schedules of the **US DOE Commercial Reference Large Office** (12-story, 16 thermal zones, 100 multi-layer surfaces with conduction transfer functions, 12 perimeter SplitFlux daylighting controllers, VAV-with-reheat & economizer AirLoopHVAC, chilled/condenser/hot water plant loops, water-cooled centrifugal chiller, cooling tower, and gas boiler) simulated over a full year (**52,560 sub-hourly coupled timesteps** using San Francisco TMY3 weather) in **US DOE EnergyPlus v26.2.0**.

## Black-Box Evaluation Protocol
- The EnergyPlus C++ simulator, building `.epJSON`, and San Francisco TMY3 weather file run strictly inside an isolated external verifier container.
- **Objective (minimize):** Penalized annual Total Source Energy Use Intensity (`MJ/m²·yr`):
  $$F(x) = m(x)\, Y(x), \qquad m(x) = 1 + 0.5\sum_{j=1}^{4} \mathbf{1}[x_{2j-1} - x_{2j} + 0.5488 \ge 0]$$
  where $Y(x)$ is EnergyPlus `Total Source Energy / Energy Per Conditioned Building Area` (`MJ/m²·yr`), and each of the 4 façades (North, East, South, West) must maintain vertical window height $x_{2j} - x_{2j-1} > 0.5488\text{ m}$ to avoid the `50%` penalty per violating façade.
- Occupied hours remain locked to ASHRAE comfort setpoints (`21 °C` heating / `24 °C` cooling). Extreme off-hours setbacks interact strongly with building thermal mass and morning chiller/boiler/VAV peak startup loads, while façade glazing heights trade off solar heat gain against perimeter daylighting dimming.
- **Published Baseline (`S0`):** The box-feasible US DOE ASHRAE 90.1-2004 Large Office reference configuration evaluates to **`1164.36 MJ/m²·yr`** (0 window height violations).
- **Verifier Diagnostics:** Each evaluation returns `penalized_source_eui_MJ_m2`, `raw_source_eui_MJ_m2`, `penalty_multiplier`, `n_window_height_violations`, and per-façade `window_heights_m`.

## Design Space (13 Continuous Variables)
Submit a JSON object with exact single key `"x"` containing 13 finite floats strictly within the published bounds (also in `/workspace/inputs/public/public_spec.json`):

| Index | Variable | Bounds | Units | Baseline `S0` | Description |
|---:|---|---|---|---:|---|
| `0` | `x1_north_win_z_min_m` | `[0.8, 1.25]` | m | `0.9146` | North facade window sill height (bottom z) |
| `1` | `x2_north_win_z_max_m` | `[1.35, 2.2]` | m | `2.2` | North facade window head height (top z) |
| `2` | `x3_east_win_z_min_m` | `[0.8, 1.25]` | m | `0.9146` | East facade window sill height (bottom z) |
| `3` | `x4_east_win_z_max_m` | `[1.35, 2.2]` | m | `2.2` | East facade window head height (top z) |
| `4` | `x5_south_win_z_min_m` | `[0.8, 1.25]` | m | `0.9146` | South facade window sill height (bottom z) |
| `5` | `x6_south_win_z_max_m` | `[1.35, 2.2]` | m | `2.2` | South facade window head height (top z) |
| `6` | `x7_west_win_z_min_m` | `[0.8, 1.25]` | m | `0.9146` | West facade window sill height (bottom z) |
| `7` | `x8_west_win_z_max_m` | `[1.35, 2.2]` | m | `2.2` | West facade window head height (top z) |
| `8` | `x9_cooling_supply_temp_C` | `[12.0, 18.0]` | degC | `12.8` | VAV cooling design supply-air temperature (coupled psychrometric humidity ratio) |
| `9` | `x10_wkday_sat_htg_setback_C` | `[13.0, 21.0]` | degC | `15.6` | Weekday/Saturday unoccupied heating setback temperature |
| `10` | `x11_sun_hol_htg_setback_C` | `[13.0, 21.0]` | degC | `15.6` | Sunday/Holiday all-day heating setback temperature |
| `11` | `x12_wkday_sat_clg_setback_C` | `[24.0, 36.0]` | degC | `26.7` | Weekday/Saturday unoccupied cooling setback temperature |
| `12` | `x13_sun_hol_clg_setback_C` | `[24.0, 36.0]` | degC | `26.7` | Sunday/Holiday all-day cooling setback temperature |

## Output Format
Write one UTF-8 JSON file per candidate containing **one single design object** directly (do **not** wrap designs in a batch file or a `{"candidates": [...]}` array envelope; submit multiple separate single-candidate `.json` files via `submit_candidates`) matching:
```json
{
  "x": [0.9146, 2.2, 0.9146, 2.2, 0.9146, 2.2, 0.9146, 2.2, 12.8, 15.6, 15.6, 26.7, 26.7]
}
```
