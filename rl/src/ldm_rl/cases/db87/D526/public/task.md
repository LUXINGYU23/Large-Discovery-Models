# RNA secondary-structure design

Design a 123-nucleotide RNA sequence to maximize the equilibrium probability of the target secondary structure at 37 °C. The verifier scores the complete target in the ViennaRNA 2.7.2 equilibrium ensemble.

Read the target, starting sequence, starting probability and allowed pairs below (also mirrored at `/workspace/inputs/public/public_spec.json` when mounted). A dot denotes an unpaired position. Matching parentheses indicate paired positions. Use uppercase `A`, `C`, `G` or `U` at each position. In opening-to-closing order, each target pair must be `AU`, `UA`, `GC`, `CG`, `GU` or `UG`.

## Submission

Write one UTF-8 JSON file per candidate containing **one single design object** directly: `{"sequence":"<your sequence>"}`. Use the documented `sequence` key only and do **not** wrap designs in a `{"candidates": [...]}` array envelope; submit multiple separate single-design `.json` files via `submit_candidates`.

Each evaluated legal design receives its scalar target equilibrium probability from the external verifier. You may use the local Python scientific stack to analyze sequences before submitting.

## Reference Anchors ($S_0$ and Target Scalar $H$)
- **Starter Baseline ($S_0$, $r = 0$)**: `0.220287` (starter sequence provided above / in `public_spec.json`).
