# D920: Genome-Scale *E. coli* `iJO1366` Growth-Coupled Succinate Strain Design via Bilevel `RobustKnock` (COBRApy, 100 Rxns)

## Scientific Problem
Design a genetically engineered microaerobic *Escherichia coli* K-12 MG1655 strain using the published genome-scale metabolic reconstruction **`iJO1366`** (2,583 reactions, 1,805 metabolites) under glucose minimal medium (`EX_glc__D_e >= -10.0 mmol/gDW/h`, microaerobic `EX_o2_e >= -2.5 mmol/gDW/h`, WT growth rate `0.3669 h^-1`).

Select **at most 8 reaction knockouts** from the 100 curated non-essential central metabolic reactions listed in `/workspace/inputs/public/public_spec.json` to achieve **obligate growth-coupled succinate secretion (`EX_succ_e`)** even under pessimistic alternative flux optima (`RobustKnock`, Tepper & Shlomi 2010).

## Decision Variables (`knockout_reactions`: 1..8 unique reaction IDs)
Write `/workspace/candidate.json` with a single key `"knockout_reactions"` (JSON array of 1 to 8 unique reaction ID strings drawn strictly from `candidate_reactions` in `/workspace/inputs/public/public_spec.json`).

## Hard Constraints
1. **Synthetic Knockout Budget**: `1 <= len(knockout_reactions) <= 8` unique valid candidate reaction IDs.
2. **Strain Viability Floor**: Inner FBA maximum biomass growth rate $\mu_{\max}(K) \ge 0.12\text{ h}^{-1}$.

## Objective (maximize)
Exact bilevel **`RobustKnock` guaranteed minimum succinate secretion flux** at $\ge 99\%$ of the strain's optimal growth rate:
$$v_{\text{EX\_succ\_e}}^{\text{guar}}(K) = \min_{v} v_{\text{EX\_succ\_e}} \quad \text{s.t.} \; S v = 0,\; v_{\text{biomass}} \ge 0.99\,\mu_{\max}(K),\; v_j = 0\;\forall j \in K$$
- **Baseline (`S0`)**: `['LDH_D', 'PFL']` (`v_guar = 0.0000 mmol/gDW/h`, reward `0.0`).
- **Reward `1.0`** corresponds to the hidden multi-knockout epistatic `RobustKnock` frontier.
