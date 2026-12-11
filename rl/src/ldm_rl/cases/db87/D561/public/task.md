Design an Alpha v2 level 1 stormwater controller with the two policy types in the specification below (mirrored at `/workspace/inputs/public/public_spec.json` when mounted). Write one candidate to /workspace/candidate.json. Minimize overflow subject to the published scenario and the terminal storage and no-flood constraints.
Write one UTF-8 JSON file per candidate containing **one single stormwater-controller object** directly (either `{"policy": "all_open"}` or `{"policy": "constant_flow", "params": [...]}`); do **not** wrap designs in a `{"candidates": [...]}` array envelope. Submit multiple separate single-design `.json` files via `submit_candidates`.

## Public Specification & Constructive Starter Baseline ($x_{S_0}$, $r = 0$)
*(Mirrored at `/workspace/inputs/public/public_spec.json` when mounted; full specification and verified starter design included below for blank-container self-containment.)*
```json
{
  "name": "pystorms Alpha v2 level 1 stormwater control",
  "objective": "Minimize combined overflow (ft³) at the five outfalls during the scenario, with zero junction flooding and terminal water storage no greater than the maximum of the two feasible source controls under the frozen evaluator.",
  "baseline": {
    "policy": "all_open"
  },
  "candidate": {
    "policy": "constant_flow",
    "params": "10 finite real numbers in the listed order. First 5 desired orifice discharges (ft³/s); last 5 are constant dimensionless weir settings for W1..W5."
  },
  "lower": [
    0,
    5,
    5,
    5,
    5,
    0,
    0.45,
    0.1,
    0.25,
    0.1
  ],
  "upper": [
    2,
    30,
    30,
    30,
    30,
    0.1,
    0.6,
    0.25,
    0.4,
    0.25
  ],
  "physics": "The source constant-flow controller updates all five orifice settings in response to head during the storm. A level-1 two-year design storm drives the published network. Local storage, outlet capacity and downstream congestion interact. A larger weir setting need not reduce CSO. Every proposal must cover the same full event.",
  "scoring": "Feasible designs are scored by combined overflow cost (ft³, minimize). Invalid designs consume their slot.",
  "starter_baseline_candidate": {
    "policy": "all_open"
  }
}
```
