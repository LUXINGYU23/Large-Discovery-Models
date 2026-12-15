## Black-box external evaluation run

Optimize this fixed scientific/engineering control problem within four CPU cores, 8 GiB RAM, and 1,800 seconds per round. **No local EPANET simulator or hydraulic network file is available inside the agent container.** Every submitted candidate is evaluated exclusively by the isolated external Harbor verifier (`environment_mode = "separate"`, `--network none`), which runs EPANET 2.2.0 on the sealed Florianópolis network and returns daily electricity cost, feasibility, and physical hydraulic diagnostics.

# Florianópolis Seven-Pump Daily Scheduling (D560)

Design a 24-hour hourly ON/OFF schedule for seven pumps (`B1, B2, B3, B4, B5, B6, B2b`) in the published Florianópolis municipal water distribution benchmark (Cantú-Funes & Coelho, *Engineering Optimization* 2022) to **minimize daily electricity cost** subject to strict hydraulic feasibility in **EPANET 2.2.0**.

## Submission contract
Write one UTF-8 JSON file per candidate containing **one single pump-schedule object** directly with exact keys `B1, B2, B3, B4, B5, B6, B2b`, where each value is a 24-character ASCII string of `'0'` (off) and `'1'` (on) for hours `00:00` through `23:00`. Do **not** wrap designs in a `{"candidates": [...]}` array envelope; submit multiple separate single-design `.json` files via `submit_candidates`.

## Physical system overview (non-leaking engineering priors)
- **Network scale**: 619 junctions, 648 pipes, 6 source reservoirs, 5 elevated storage tanks (`48, 61, 74, 355, 431`), and 7 controllable pumps.
- **Storage tanks** (must stay within bounds over 24 h and end at `>= initial_level`):
  - `Tank 48` (main trunk): elev 69.0 m, init 2.22 m, bounds `[0, 4.2]` m, diam 39.0 m
  - `Tank 61` (mid-zone, upstream of `B5`): elev 52.93 m, init 0.54 m, bounds `[0, 3.5]` m, diam 20.6 m
  - `Tank 74` (lower-zone, near `B6`): elev 39.95 m, init 0.00 m, bounds `[0, 5.0]` m, diam 25.0 m
  - `Tank 355` (upper-zone, served by `B3`): elev 71.66 m, init 2.66 m, bounds `[0, 5.0]` m, diam 22.6 m
  - `Tank 431` (highest-zone, served by `B4`): elev 78.12 m, init 1.65 m, bounds `[0, 5.0]` m, diam 16.0 m
- **Pumps & electricity tariffs** (peak TOU window is `17:00–19:59`):
  - `B1`: primary high-flow intake from Reservoir 42 → main trunk / Tank 48 (`Azul` TOU: `0.3377` peak / `0.2265` off-peak)
  - `B2` & `B2b`: **identical parallel twin source pumps** drawing from coastal wellfield reservoirs into a shared discharge header toward main trunk / Tank 48 (`Verde` TOU: `0.9795` peak / `0.2857` off-peak — 3.4× peak penalty)
  - `B3`: intermediate booster serving upper-zone Tank 355 (`Convencional` flat: `0.2393`)
  - `B4`: upper-zone booster serving highest-elevation Tank 431 (`Monômio` flat: `0.3516`)
  - `B5`: local dead-end pressure booster downstream of Tank 61 (**no downstream tank**; prevents low-pressure junctions during peak hours; `Monômio` flat: `0.3516`)
  - `B6`: local booster near Tank 74 (`Convencional` flat: `0.2393`)

## Public Specification & Constructive Starter Baseline ($x_{S_0}$, $r = 0$, all pumps ON = `2997.08`)
*(Mirrored at `/workspace/inputs/public/public_spec.json` when mounted; full specification and verified starter design included below for blank-container self-containment.)*
```json
{
  "name": "Florianópolis seven-pump daily scheduling (D560)",
  "objective": "Minimize daily electricity cost (currency as in the published Cantú-Funes & Coelho 2022 benchmark), subject to strict 24-hour EPANET 2.2.0 hydraulic feasibility.",
  "design": {
    "keys": [
      "B1",
      "B2",
      "B3",
      "B4",
      "B5",
      "B6",
      "B2b"
    ],
    "value": "Exactly 24 ASCII '0'/'1' characters per pump key (hours 00:00 through 23:00; '1' = pump ON, '0' = pump OFF)."
  },
  "sampling": "One 24-hour historical design day; hourly pump ON/OFF commands, 600 s maximum hydraulic step, EPANET 2.2.0.",
  "system_overview": {
    "network_scale": "Municipal gravity-pumped distribution network (619 junctions, 648 pipes, 6 source reservoirs, 5 elevated storage tanks, 7 controllable pumps). Exact pipe topology, demand curves, and pump head/efficiency curves remain sealed in the external verifier.",
    "tanks": {
      "48": {
        "role": "Main trunk storage tank",
        "elevation_m": 69.0,
        "initial_level_m": 2.22,
        "bounds_m": [
          0.0,
          4.2
        ],
        "diameter_m": 39.0
      },
      "61": {
        "role": "Mid-elevation storage tank (upstream of local booster B5)",
        "elevation_m": 52.93,
        "initial_level_m": 0.54,
        "bounds_m": [
          0.0,
          3.5
        ],
        "diameter_m": 20.6
      },
      "74": {
        "role": "Lower-zone storage tank (near local booster B6)",
        "elevation_m": 39.95,
        "initial_level_m": 0.0,
        "bounds_m": [
          0.0,
          5.0
        ],
        "diameter_m": 25.0
      },
      "355": {
        "role": "Upper-zone storage tank (served by booster B3)",
        "elevation_m": 71.66,
        "initial_level_m": 2.66,
        "bounds_m": [
          0.0,
          5.0
        ],
        "diameter_m": 22.6
      },
      "431": {
        "role": "Highest-elevation storage tank (served by booster B4)",
        "elevation_m": 78.12,
        "initial_level_m": 1.65,
        "bounds_m": [
          0.0,
          5.0
        ],
        "diameter_m": 16.0
      }
    },
    "pumps": {
      "B1": {
        "role": "Primary high-flow intake pump from Reservoir 42 toward main trunk / Tank 48",
        "tariff_class": "Azul TOU",
        "tariff_peak_17_19": 0.3377,
        "tariff_offpeak": 0.2265
      },
      "B2": {
        "role": "Coastal wellfield source pump (parallel twin of B2b sharing discharge header toward Tank 48 / main trunk)",
        "tariff_class": "Verde TOU",
        "tariff_peak_17_19": 0.9795,
        "tariff_offpeak": 0.2857
      },
      "B2b": {
        "role": "Coastal wellfield source pump (identical parallel twin of B2 sharing discharge header)",
        "tariff_class": "Verde TOU",
        "tariff_peak_17_19": 0.9795,
        "tariff_offpeak": 0.2857
      },
      "B3": {
        "role": "Intermediate zone booster serving upper-zone Tank 355",
        "tariff_class": "Convencional flat",
        "tariff_flat": 0.2393
      },
      "B4": {
        "role": "Upper-zone booster serving highest-elevation Tank 431",
        "tariff_class": "Monômio flat",
        "tariff_flat": 0.3516
      },
      "B5": {
        "role": "Local dead-end pressure booster downstream of Tank 61 (no downstream tank; maintains local junction pressure during high-demand hours)",
        "tariff_class": "Monômio flat",
        "tariff_flat": 0.3516
      },
      "B6": {
        "role": "Local booster near Tank 74 (supports local demand pressure during peak hours)",
        "tariff_class": "Convencional flat",
        "tariff_flat": 0.2393
      }
    }
  },
  "physics": [
    "All positive base-demand junctions require nonnegative pressure (>= 0 m) at every EPANET hydraulic event.",
    "All five tanks (48, 61, 74, 355, 431) must remain within their [min, max] level bounds throughout the 24-hour horizon.",
    "Each of the five tanks must finish at hour 24 at or above its own initial level (end_level - initial_level >= 0 m).",
    "The full 24-hour simulation (86,400 s) must complete with zero EPANET hydraulic warnings."
  ],
  "prior": "Peak TOU tariff applies 17:00-19:59: B2 and B2b jump ~3.4x (0.9795 vs 0.2857/kWh), B1 rises ~1.5x (0.3377 vs 0.2265/kWh), while B3/B6 (0.2393/kWh) and B4/B5 (0.3516/kWh) have flat tariffs. Hydraulic coupling means simultaneously turning off all pumps causes negative pressures or tank deficits.",
  "feedback": "Each candidate receives daily electricity cost, feasibility status, explicit physical violation diagnostics (if infeasible), minimum demand pressure (m), tank bounds flag, and flattened 24-hour terminal level deltas (tank_48_end_delta_m, tank_61_end_delta_m, tank_74_end_delta_m, tank_355_end_delta_m, tank_431_end_delta_m, min_tank_end_delta_m).",
  "starter_baseline_candidate": {
    "B1": "111111111111111111111111",
    "B2": "111111111111111111111111",
    "B3": "111111111111111111111111",
    "B4": "111111111111111111111111",
    "B5": "111111111111111111111111",
    "B6": "111111111111111111111111",
    "B2b": "111111111111111111111111"
  }
}
```
