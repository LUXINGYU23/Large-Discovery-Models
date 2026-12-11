# Fractal 3 RNA secondary-structure design (D525)

Design a 119-nucleotide sequence for Eterna100 puzzle 83, *Fractal 3*. Maximize the equilibrium probability of its prescribed secondary structure at 37 °C. The external verifier uses ViennaRNA 2.7.2 to compute the Boltzmann probability of the entire target structure in the equilibrium ensemble.

Read the target in dot-bracket notation, the published SAMFEO baseline sequence, its probability, and the allowed base pairs below (also mirrored at `/workspace/inputs/public/public_spec.json` when mounted). A dot means unpaired. Matching parentheses specify a pair. Write exactly one uppercase `A`, `C`, `G`, or `U` at each position. Each target pair, read from its opening to closing position, must be `AU`, `UA`, `GC`, `CG`, `GU`, or `UG`.

## Submission

Write UTF-8 JSON to `/workspace/candidate.json`. To submit one design, use `{"sequence":"<full sequence>"}`. To submit a round, use `{"candidates":[{"sequence":"<full sequence>"}, ...]}` and include exactly eight distinct new designs. The placeholder and ellipsis stand for your actual bases and remaining entries. Use the documented keys only. When a suite runner explicitly requests separate files, write one single-design object per requested slot.

The standard discovery budget is 20 rounds of eight designs. A runner can set a shorter evaluation horizon. Commit the whole round before requesting feedback. Use designs from prior rounds as starting points and submit new sequences. The best legal design determines the round result. Earlier slots break exact ties. A round with zero legal designs is invalid.

For multiround play, the runner may supply each previously submitted sequence, its raw probability, and the probabilities of disagreement at all 119 positions. For a paired position, disagreement means the nucleotide lacks its prescribed partner. For an unpaired position, it means the nucleotide has a partner. Array entries follow sequence order. Use only earlier completed rounds for feedback. The isolated verifier performs all official scoring after submission. You may use the local Python scientific stack to propose designs.

## Reference Anchors ($S_0$ and Target Scalar $H$)
- **Starter Baseline ($S_0$, $r = 0$)**: `0.081884` (starter sequence provided above / in `public_spec.json`).
- **Dated Same-Protocol Incumbent Target ($H$, $r = 1$)**: `0.285473` (target scalar disclosed; incumbent sequence $x_H$ strictly withheld in verifier-only storage; uncapped above `1.0`).
