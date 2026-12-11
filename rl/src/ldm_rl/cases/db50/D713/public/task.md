# D713 — Genome-Scale *E. coli* `iAF1260` Aerobic Acetate Overproduction Knockout Design

## 1. Biological & Metabolic Engineering Problem
Design a set of **1 to 5 distinct reaction knockouts** drawn from the **1,685 candidate reactions** (`allowed_reactions` in `/workspace/inputs/public/public_spec.json`; the pool of the authors' own preprocessing: gene-associated, non-exchange reactions whose single knockout still allows growth) of *Escherichia coli* K-12 MG1655 (**BiGG `iAF1260`**, sealed inside the external black-box COBRApy verifier) under aerobic minimal D-glucose medium (`EX_glc__D_e >= -10.0`, `EX_o2_e >= -18.5`, non-growth-associated ATP maintenance `ATPM >= 8.39` `mmol/(gDW*h)`) to maximize **extracellular acetate secretion flux (`EX_ac_e`)** at maximal mutant biomass growth rate (Bai et al., *Journal of Computational Biology* 32(1), `DOI: 10.1089/cmb.2024.0538`).

Under the two-stage bilevel Flux Balance Analysis (FBA) protocol (`COBRApy 0.32.1`, `GLPK` simplex solver in ordinary double-precision floating point):
1. **Stage 1 (Mutant Biomass Maximization)**: All reaction IDs in `knockouts` have lower and upper flux bounds set to `0.0`, and cellular biomass growth rate $\mu^* = \max v_{\text{BIOMASS\_Ec\_iAF1260\_core\_59p81M}}$ is solved. The mutant strain must remain viable: $\mu^*$ rounded to four decimals must be strictly greater than $0.10\,\text{h}^{-1}$ (that is, $\mu^* \ge 0.10005\,\text{h}^{-1}$), as in the authors' `evaluate_fitness.m`.
2. **Stage 2 (Growth-Coupled Acetate Flux Evaluation)**: Fixing the biomass lower bound at $\mu_{\text{floor}} = \lfloor \mu^* / 10^{-7} \rfloor \times 10^{-7}\,\text{h}^{-1}$, the verifier solves for the maximum steady-state acetate secretion flux $v_{\max}(\text{EX\_ac\_e})$ (primary objective) as well as the minimum guaranteed acetate flux $v_{\min}(\text{EX\_ac\_e})$ across the growth-optimal face.
3. **Set-Order Invariance**: `knockouts` represents an unordered reaction set and is canonically sorted on entry in a fresh isolated solver process; any permutation of reaction IDs yields bit-identical outputs.

## 2. Candidate JSON Schema (`/workspace/candidate.json`)
Write a JSON object with exact key `knockouts`:
```json
{
  "knockouts": ["RXN_ID_1", "RXN_ID_2", "RXN_ID_3"]
}
```
- `knockouts` must be a list of **`1` to `5` unique string reaction IDs**, every element belonging strictly to `allowed_reactions` (1,685 IDs) in `/workspace/inputs/public/public_spec.json`.

## 3. Hard Feasibility & Viability Constraints (`valid = 1`)
1. **Schema, Allowed Pool, Uniqueness & Cardinality ($1 \le |\text{knockouts}| \le 5$)**: Invalid JSON, duplicate keys, non-strings, duplicate reaction IDs, unknown/forbidden reactions, or cardinality outside `[1, 5]` fast-fail immediately with `valid = 0` and a clear `error` message.
2. **Mutant Viability ($\mu^*$ rounded to four decimals $> 0.10\,\text{h}^{-1}$)**: Synthetic-lethal or severely growth-impaired knockout sets whose optimal biomass growth, rounded to four decimals, is not above $0.10\,\text{h}^{-1}$ (or infeasible FBA) are rejected (`valid = 0`) with a descriptive `error` reporting $\mu^*$ vs `0.10 h^-1`.

## 4. Objective, Disclosed Starter Baseline ($x_{S_0}, S_0$), Target ($H$), and Online Feedback
- **Primary Objective (`maximize`)**: Acetate secretion flux at maximal mutant growth `product_flux_at_max_growth_mmol_gDW_h` $= v_{\max}(\text{EX\_ac\_e})$ in `mmol/(gDW*h)`.
- **Published Starter Baseline Score ($S_0$, corresponds to $r = 0.0$)**: `22.727003023207306 mmol/(gDW*h)` (published ReacKnock 5-knockout comparator in Bai et al. Table 6 & Xu et al. *PLOS ONE* 2013 `e72150`, $\mu^* = 0.145722\,\text{h}^{-1}$).
- **Exact Feasible Starter Baseline (`baseline_candidate` $x_{S_0}$, mirrored in `/workspace/inputs/public/public_spec.json`)**:
```json
{
  "knockouts": [
    "CO2tex",
    "F6PA",
    "GLCDpp",
    "PFK",
    "PGL"
  ]
}
```
- **Published Human Frontier Target Score (`incumbent_target_score` $H$, corresponds to $r = 1.0$)**: `23.528198234154182 mmol/(gDW*h)` (published `NBQPSO-FBA` 5-knockout record in Bai et al. Table 6, `23.5282 mmol/(gDW*h)` at $\mu^* = 0.106211\,\text{h}^{-1}$; theoretical maximum acetate flux that still allows growth $\ge 0.10\,\text{h}^{-1}$: `25.6923 mmol/(gDW*h)`, printed as `25.69` in the header of the acetate block of Bai et al. Table 6).
- **Online Verifier Feedback**: For `valid = 1` candidates, online feedback returns `valid`, `feasible`, `objective` (`mmol/(gDW*h)`), and whitelisted physical `diagnostics`:
  `["mutant_growth_rate_h_inv", "product_flux_at_max_growth_mmol_gDW_h", "min_guaranteed_product_flux_mmol_gDW_h", "carbon_yield_product_per_glucose", "num_knockouts"]`.
  The diagnostic `min_guaranteed_product_flux_mmol_gDW_h` is `null` if its own LP does not solve to optimality or the solver fails on it (it is never replaced by a placeholder number, and the candidate keeps its growth and objective).
  For `valid = 0` candidates, the verifier fast-fails with `objective = null`, no reward at all (`null`, not `0`), and a clear `error` reason. Normalized progress `reward` and `structural_distance` are strictly hidden during online evaluation.
