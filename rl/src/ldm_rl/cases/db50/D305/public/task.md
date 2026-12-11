## Black-box external evaluation run

Optimize this fixed scientific design problem within four CPU cores, 8 GiB RAM, and 1,800 seconds per round. **No local ground-truth evaluator or physics/chemistry/biology simulator is available inside the agent container.** Every submitted candidate is evaluated exclusively by the isolated external Harbor verifier (`environment_mode = "separate"`, `--network none`), which runs the official deterministic evaluator and returns the objective score and diagnostic metrics.

Use domain knowledge, the problem specification below (also mirrored below when mounted), any prior-round feedback supplied by the multi-round harness, and local Python modeling (`numpy`, `scipy`, `pandas`, `scikit-learn`) to construct and write your candidate to `/workspace/candidate.json` (or `/workspace/candidates/` when running in multi-candidate mode).

# Eterna100-V2 RNA Inverse Folding: Hoglafractal (D305)

Design a **400-nucleotide RNA sequence** (`A`, `C`, `G`, `U`) that folds **exactly** into the target secondary structure of **Eterna100-V2 Puzzle #97 (`Hoglafractal`, exact 400-nt dot-bracket structure below)** as its Minimum Free Energy (MFE) structure under the **ViennaRNA 2.8.0** Turner-2004 nearest-neighbor thermodynamic model (37 °C), while **minimizing the partition-function Normalized Ensemble Defect (NED)** in $[0, 1]$.

## Target secondary structure (`Hoglafractal`, length 400)
```text
(.(((..(((((....(((((......))))))))))((((...((((.....))))))))(((..(((....)))))).(((...((((...((((......))))))))(((..(((.....))))))((.((....)))).((((....(((..(((......))))))((.((.....))))(((....))).(((((.....((.((......))))(((.....)))((....)).((((((......(((......)))((.....))...(((((((...))))))).......))))))......))))).....))))....)))...)))..)...(.((.((((....((....))((....))((((((...)))))).)))))).)
```

## Submission contract
Write UTF-8 JSON to `/workspace/candidate.json` with sole key `"sequence"` containing a 400-character uppercase RNA string over `{A, C, G, U}`.

## Hard constraints
- Exact length 400, strictly RNA nucleotides `A, C, G, U`.
- Exact MFE secondary structure match: `RNA.fold_compound(sequence).mfe()[0] == target_structure` (13 of 15 published SOTA algorithm trials in Koodli et al. 2021 failed this constraint).

## Reference & public incumbent
- Historical baseline — Published `NEMO` (Portela 2018, *Nucleic Acids Res.*) valid exact-MFE solution (`B = 0.198030` NED); published `DesiRNA` achieves `0.17210` NED.
- Published incumbent — Published Eterna citizen-scientist solution from `eternagame/eterna100-benchmarking` (`H = 0.056481` NED — 3.5× lower thermodynamic defect than NEMO).

## Constructive Starter Baseline ($x_{S_0}$, $r = 0$)
The verified feasible starting design below anchors `r = 0` under the Discovery-Bench v2.0 Baseline-seeded DMTA protocol (also mirrored under `starter_baseline_candidate` in `/workspace/inputs/public/public_spec.json` when mounted):
```json
{
  "sequence": "GAGCGAAGUGCAUACCUCUCCGAAAAAGGAGAUGCACCCGCGAAACGUGAAAAACGUGCGGGGUUAGUGGAAACACACCAGGGAAACCGCAAAUUCCAAAAAAGGAAGCGGCGAACGGUGAAAAACCUCGGGUCCGAAAGGCCACACGGAAAGGUAAGCAGAAGAAUGCACCCAUAGGAAAACUUGAGCGAAAGCUAAACCCAAAAACUAUCGAAAAAGAAGGAGGAAAAUUCGGGAAACCAUUAGUAAAAAGAGCUGAAAAAAGCGGAAAAACCUAACGACAGCAAAGCUGUCGGGAAAAAUACUAAAAAAAAGGGUUAAAAACGUGAAAACCCAAACGUGACAAAGGAGACUCAAAAGGCGAAAGCGGGGAACCUGACAGAAACUGUCAAUGAGCUGC"
}
```
