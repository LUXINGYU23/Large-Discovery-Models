# RNA secondary-structure design

Design a 123-nucleotide RNA sequence to maximize the equilibrium probability of the target secondary structure at 37 °C. The verifier scores the complete target in the ViennaRNA 2.7.2 equilibrium ensemble.

Read the target, allowed pairs, and (in seeded runs) the starting sequence and starting probability from `/workspace/inputs/public/public_spec.json`. A dot denotes an unpaired position. Matching parentheses indicate paired positions. Use uppercase `A`, `C`, `G` or `U` at each position. In opening-to-closing order, each target pair must be `AU`, `UA`, `GC`, `CG`, `GU` or `UG`.

## Submission

Write one UTF-8 JSON file per candidate containing **one single design object** directly using the sole key `"sequence"`: `{"sequence": "<123-nt RNA string>"}`. Use documented keys only and do **not** wrap designs in a `{"candidates": [...]}` array envelope; submit multiple separate single-design `.json` files via `submit_candidates`.

The isolated external verifier computes all official ViennaRNA 2.7.2 equilibrium probabilities after submission and returns feedback across multi-round discovery managed by the runner (which may include raw target probability and per-position disagreement diagnostics when enabled). Illegal submissions receive a rejection reason. You may use the local Python scientific stack to propose designs.

## Reference
- **Starter Baseline ($S_0$, $r = 0$)**: `0.220287` (starter sequence provided in `/workspace/inputs/public/public_spec.json` in seeded runs).
