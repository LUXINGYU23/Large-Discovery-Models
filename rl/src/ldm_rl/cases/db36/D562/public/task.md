## Black-box external evaluation run

Optimize this fixed analytical chromatography design problem within four CPU cores, 8 GiB RAM, and 1,800 seconds per round. **No local retention/elution evaluator is available inside the agent container.** Every submitted candidate is evaluated exclusively by the isolated external Harbor verifier (`environment_mode = "separate"`, `--network none`), which runs the official published phenolic-separation model and returns CF, minimum resolution, critical pair, and last-peak retention time.

# Five-Segment Reversed-Phase HPLC Methanol Gradient Design (D562)

Design a five-segment reversed-phase HPLC methanol gradient (`times_min` and `methanol_pct`, four internal knots each) that separates a 12-component lignin phenolic standard within 60 minutes. Write one UTF-8 JSON file per candidate containing **one single JSON object** with keys `times_min` and `methanol_pct` directly (do **not** wrap designs in a `{"candidates": [...]}` array envelope); submit multiple separate single-design `.json` files via `submit_candidates`.

## Public Specification & Constructive Starter Baseline ($x_{S_0}$, $r = 0$)
*(The public problem specification is mirrored at `/workspace/inputs/public/public_spec.json`.)*
```json
{
  "title": "Five-segment reversed-phase liquid chromatography gradient for a 12-component lignin phenolic standard",
  "controls": {
    "times_min": "four strictly increasing internal knot times in (0, 60) min with each of the five segments spanning at least 1.0 min",
    "methanol_pct": "four nondecreasing internal solvent B percentages in [10, 30] with each segment ramp rate at most 20.0 %B/min"
  },
  "endpoint_knots": [
    [
      0,
      10
    ],
    [
      60,
      30
    ]
  ],
  "gradient": "linear between successive knots (min segment duration 1.0 min, max ramp rate 20.0 %B/min); hold final B after 60 min; fixed 0.8 mL/min, 35 °C, 150 × 4.6 mm C18, 5 µm; A is water with 1% v/v acetic acid, B is methanol with 1% v/v acetic acid",
  "analytes": [
    "p-hydroxybenzoic acid",
    "vanillic acid",
    "syringic acid",
    "p-hydroxybenzaldehyde",
    "vanillin",
    "syringaldehyde",
    "acetovanillone",
    "acetosyringone",
    "caffeic acid",
    "p-coumaric acid",
    "ferulic acid",
    "sinapic acid"
  ],
  "goal": "Maximize the lowest resolution of adjacent eluted peaks, then shorten last-peak retention time. At 60 min all compounds must have eluted. For valid methods CF = 100000 × min(round(Rmin,2),9.99) + 10 × min(round(60 − t_last,1),99.9), as in the published study.",
  "feedback": "validity, CF, unbounded normalized reward, minimum resolution, identities of the limiting pair, and last-peak retention time in min",
  "reference_method": {
    "times_min": [
      12,
      24,
      36,
      48
    ],
    "methanol_pct": [
      14,
      18,
      22,
      26
    ]
  },
  "reference_diagnostics": {
    "CF": 76113,
    "min_resolution": 0.759697,
    "critical_pair": [
      "VL",
      "SYA"
    ],
    "last_retention_time_min": 48.67908
  },
  "submitted_object": {
    "times_min": "four finite real values",
    "methanol_pct": "four finite real values"
  },
  "chemical_abbreviations": {
    "VL": "vanillin",
    "SYA": "syringic acid",
    "COA": "p-coumaric acid",
    "AV": "acetovanillone",
    "AS": "acetosyringone",
    "FEA": "ferulic acid",
    "HYA": "p-hydroxybenzoic acid",
    "VAA": "vanillic acid",
    "HA": "p-hydroxybenzaldehyde",
    "SA": "syringaldehyde",
    "CAA": "caffeic acid",
    "SIA": "sinapic acid"
  },
  "starter_baseline_candidate": {
    "times_min": [
      12,
      24,
      36,
      48
    ],
    "methanol_pct": [
      14,
      18,
      22,
      26
    ]
  }
}
```
