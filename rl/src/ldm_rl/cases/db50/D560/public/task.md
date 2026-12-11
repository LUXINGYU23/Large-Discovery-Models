Design a 24-hour pump schedule for the published Florianópolis hydraulic benchmark. Read the specification below (mirrored at `/workspace/inputs/public/public_spec.json` when mounted). Write one candidate JSON object to /workspace/candidate.json. Minimize cost while satisfying the stated hydraulic constraints.
Write one UTF-8 JSON file per candidate containing **one single pump-schedule object** directly (keys `B1`..`B6`, `B2b`); do **not** wrap designs in a `{"candidates": [...]}` array envelope. Submit multiple separate single-design `.json` files via `submit_candidates`.

## Public Specification & Constructive Starter Baseline ($x_{S_0}$, $r = 0$)
*(Mirrored at `/workspace/inputs/public/public_spec.json` when mounted; full specification and verified starter design included below for blank-container self-containment.)*
```json
{
  "name": "Florianópolis pump schedule design",
  "objective": "Minimize daily electricity cost (currency as in the published benchmark), subject to hydraulic feasibility.",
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
    "value": "Exactly 24 ASCII 0/1 characters per key, from 00:00 through 23:00; 1 commands on."
  },
  "sampling": "One 24-hour historical design case; hourly pump commands, 600 s maximum hydraulic step, EPANET 2.2.0.",
  "physics": [
    "All positive base-demand junctions require nonnegative pressure at every solver event.",
    "All five tank levels must remain inside the source bounds to the solver's head and time-event resolution. Each tank must finish at or above its own initial level.",
    "Complete 24 hours with no hydraulic warnings. The baseline commands all pumps on. Fixed infrastructure, demands, tariffs, valves, initial state and pump curves are set by the evaluator."
  ],
  "prior": "Peak tariff applies 17:00 through 19:59. B2 and B2b cost about 0.97947 at peak vs 0.28569 otherwise. B1 costs 0.33767 vs 0.22648. Other pumps have constant per-kWh tariffs. Hydraulic coupling can make simultaneously turning off all pumps infeasible.",
  "feedback": "Each design receives cost and physical feasibility feedback. Only feasible designs earn normalized reward. reward=(2997.08-cost)/(2997.08-1723.37), uncapped. Invalid designs consume a slot.",
  "budget": {
    "rounds": 2,
    "batch": 8
  },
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
