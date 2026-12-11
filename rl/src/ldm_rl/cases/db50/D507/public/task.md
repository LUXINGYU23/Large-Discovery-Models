## Black-box external evaluation run

Optimize this fixed scientific design problem within four CPU cores, 8 GiB RAM, and 1,800 seconds per round. **No local ground-truth evaluator or physics/chemistry/biology simulator is available inside the agent container.** Every submitted candidate is evaluated exclusively by the isolated external Harbor verifier (`environment_mode = "separate"`, `--network none`), which runs the official deterministic evaluator and returns the objective score and diagnostic metrics.

Use domain knowledge, the problem specification below (also mirrored below when mounted), any prior-round feedback supplied by the multi-round harness, and local Python modeling (`numpy`, `scipy`, `pandas`, `scikit-learn`) to construct and write your candidate to `/workspace/candidate.json` (or `/workspace/candidates/` when running in multi-candidate mode).

# Allosteric FMN RNA Riboswitch Design: Exclusion 6 (D507)

Design a **74-nucleotide allosteric RNA riboswitch** (`A`, `C`, `G`, `U`) following the published **Eterna / RiboLogic `Exclusion 6`** architecture (`EternaBench`, Wayment-Steele et al., *Nature Methods* 2022; Wu et al., *PNAS* 2022) that switches its **MS2 coat-protein reporter hairpin** from **ON (exposed, without FMN)** to **OFF (sequestered, in 200 µM FMN)**.

## Fixed sequence & synthesis constraints
- Length **74 nt**, matching the template below (42 freely designable positions `N`, fixed FMN aptamer binding core `AGGAUAU` / `AGAAGG`, fixed MS2 reporter hairpin `ACAUGAGGAUCACCCAUGU`):
  `NNNNNNNNNNAGGAUAUNNNNNNNNNNNNNNNNNNAGAAGGNNNNACAUGAGGAUCACCCAUGUNNNNNNNNNN`
- No synthesis-disrupting homopolymer runs: must NOT contain `GGGG`, `CCCC`, or `AAAAA`.

## Thermodynamic objective (maximize)
Using exact **ViennaRNA 2.8.0** Boltzmann partition functions at 37 °C ($RT = 0.61632\text{ kcal/mol}$) and the published EternaBench FMN affinity bonus $\alpha = [\text{FMN}] / K_d^{\text{FMN}} = 200\,\mu\text{M} / 2.2\,\mu\text{M} \approx 90.909$:
- Compute $P(\text{MS2} \mid -\text{FMN}) = Z_{\text{MS2}} / Z_{\text{free}}$ and $P(\text{MS2} \mid +\text{FMN}) = (Z_{\text{MS2}} + \alpha Z_{\text{MS2,FMN}}) / (Z_{\text{free}} + \alpha Z_{\text{FMN}})$.
- Effective dissociation constants ($K_d^{\text{MS2}} = 1.0\text{ nM}$, assay ceiling $250.0\text{ nM}$): $K_{d,\text{ON}} = 1/P(\text{MS2} \mid -\text{FMN})$, $K_{d,\text{OFF}} = 1/P(\text{MS2} \mid +\text{FMN})$.
- **Maximize** the effective thermodynamic Activation Ratio:
  $$\text{AR}_{\text{eff}} = \frac{\min(K_{d,\text{OFF}},\, 250.0)}{\min(K_{d,\text{ON}},\, 250.0)}.$$
  By two-state conservation, the theoretical thermodynamic ceiling is $\text{AR}_{\text{eff}} \le 67.40$ (achieved only when $P_{\text{ON}} \approx 0.270$, $P_{\text{FMN}} \approx 0.730$, and simultaneous folding leakage $P_{\text{both}} \to 0$).

## Local evaluation
Submit your candidate to `/workspace/candidate.json`; the external Harbor verifier runs the official evaluator after submission.

## Submission contract
Write UTF-8 JSON to `/workspace/candidate.json` with sole key `"sequence"` containing a valid 74-nt uppercase RNA string over `{A, C, G, U}`.

## Exact template & folding constraints (length 74)
- `sequence_template`: `NNNNNNNNNNAGGAUAUNNNNNNNNNNNNNNNNNNAGAAGGNNNNACAUGAGGAUCACCCAUGUNNNNNNNNNN`
- `ms2_constraint`:    `.............................................(((((x((xxxx)))))))..........`
- `ligand_constraint`: `.........(xxxxxx(..................)xxxxx)................................`
- `both_constraint`:   `.........(xxxxxx(..................)xxxxx)...(((((x((xxxx)))))))..........`
- `forbidden_motifs`:  `['GGGG', 'CCCC', 'AAAAA']`

## Reference & published SOTA
- Baseline (`reward = 0.0`): Published median **`RiboLogic`** automated design for `Exclusion 6` (`B = 2.422962`; best of 97 published RiboLogic designs achieves `31.729`).
- Published SOTA (`reward = 1.0`): Published Eterna citizen-scientist champion design by **`ElNando888`** (`H = 51.090443`, wet-lab experimental AR = 5.17× in EternaBench).

## Constructive Starter Baseline ($x_{S_0}$, $r = 0$)
The verified feasible starting design below anchors `r = 0` under the Discovery-Bench v2.0 Baseline-seeded DMTA protocol (also mirrored under `starter_baseline_candidate` in `/workspace/inputs/public/public_spec.json` when mounted):
```json
{
  "sequence": "AAGGAAUAUGAGGAUAUUGAUGCGAAACCUACUCAAGAAGGCAUAACAUGAGGAUCACCCAUGUGACCCUUAUA"
}
```
