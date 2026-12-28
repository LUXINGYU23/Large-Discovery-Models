# Fractal 3 RNA secondary-structure design (D525)

Design a 119-nucleotide sequence for Eterna100 puzzle 83, *Fractal 3*. Maximize the equilibrium probability of its prescribed secondary structure at 37 °C. The external verifier uses ViennaRNA 2.7.2 to compute the Boltzmann probability of the entire target structure in the equilibrium ensemble.

Read the target in dot-bracket notation, the allowed base pairs, and (in seeded runs) the published SAMFEO baseline sequence and its probability from `/workspace/inputs/public/public_spec.json`. A dot means unpaired. Matching parentheses specify a pair. Write exactly one uppercase `A`, `C`, `G`, or `U` at each position. Each target pair, read from its opening to closing position, must be `AU`, `UA`, `GC`, `CG`, `GU`, or `UG`.

## Submission

Write one UTF-8 JSON file per candidate containing **one single design object** directly using the sole key `"sequence"`: `{"sequence": "<119-nt RNA string>"}`. Use documented keys only and do **not** wrap designs in a `{"candidates": [...]}` array envelope; submit multiple separate single-design `.json` files via `submit_candidates`.

The isolated external verifier computes all official ViennaRNA 2.7.2 equilibrium probabilities after submission and returns feedback across multi-round discovery managed by the runner (which may include raw target probability and per-position disagreement diagnostics when enabled). You may use the local Python scientific stack to propose designs.

## Reference
- **Starter Baseline ($S_0$, $r = 0$)**: `0.081884` (starter sequence provided in `/workspace/inputs/public/public_spec.json` in seeded runs).
