# D767 — Genome-Scale *E. coli* `iML1515` Mixed Gene-Knockout & Flux-Regulation Ethanol Strain Design (`OMIX`)

## 1. Scientific & Metabolic Engineering Problem
Design a growth-coupled *Escherichia coli* (`iML1515`) metabolic engineering strategy combining **reaction knockouts**, **transcriptional/enzymatic up-regulations**, and **down-regulations** to maximize the **guaranteed minimum ethanol secretion flux** (`EX_etoh_e`) under the **OMIX** bilevel steady-state flux-regulation protocol (Xu, Jiang, Wang & Li, *Briefings in Bioinformatics* 2026).

All **342 candidate reaction/module IDs** (`candidate_ids`) and their reaction names and flux bounds are provided offline in `/workspace/inputs/public/candidates_etoh.json`. Under the OMIX protocol at fold-change regulation factor **$F = 1.3$**:
- The wild-type reference flux distribution $v^w$ satisfies $S v^w = 0$, $\text{lb} \le v^w \le \text{ub}$, at optimal wild-type biomass growth rate $v^w_{\text{biomass}} = \mu_{\text{WT}}$.
- The engineered mutant flux distribution $v^m$ satisfies $S v^m = 0$, $\text{lb} \le v^m \le \text{ub}$, viability lower bound $v^m_{\text{biomass}} \ge 0.05\,\mu_{\text{WT}}$, knockout bounds $v^m_j = 0$ ($j \in \text{KO}$), $1.3\times$ up-regulation coupling $v^m_j \ge 1.3\,v^w_j$ ($j \in \text{UP}$), and $1.3\times$ down-regulation coupling $v^w_j \ge 1.3\,v^m_j$ ($j \in \text{DOWN}$).
- Because cells can route carbon away from ethanol unless stoichiometry + flux regulation couple ethanol synthesis to biomass/redox balance, the objective evaluates the **worst-case (minimum guaranteed) mutant ethanol secretion flux** $\min_{(v^w, v^m) \in \mathcal{P}} v^m_{\text{EX\_etoh\_e}}$.

## 2. Candidate JSON Schema (`/workspace/candidate.json`)
Write a JSON object with **exact** keys:
```json
{
  "knockouts": ["RXN_1", ...],
  "up_regulations": ["RXN_2", ...],
  "down_regulations": ["RXN_3", ...]
}
```
- Every string in all three lists must belong to the 342-reaction `candidate_ids` pool in `/workspace/inputs/public/candidates_etoh.json`.
- The three sets (`knockouts`, `up_regulations`, `down_regulations`) must be **pairwise disjoint** with **no duplicates**.
- **Intervention Budget**: total genetic interventions $K = |\text{knockouts}| + |\text{up\_regulations}| + |\text{down\_regulations}|$ must satisfy **$1 \le K \le 5$**.

## 3. Hard Biological Feasibility Constraints
1. **Joint Wild-Type / Mutant Steady-State & Regulation Feasibility**: The coupled `(v_w, v_m)` steady-state and $F = 1.3$ flux-regulation linear program must admit a non-empty feasible polytope with viable mutant growth $\mu_{\text{mut}} \ge 0.05\,\mu_{\text{WT}}$.
2. **Non-Negative Product Flux**: $v_{\min}(\text{EX\_etoh\_e}) \ge 0.0\,\text{mmol gDW}^{-1}\,\text{h}^{-1}$.

## 4. Objective, Anchor Scores ($S_0$, $H$), and Verifier Feedback
- **Primary Objective (Maximize)**: Guaranteed minimum ethanol secretion flux $s(x) = v_{\min}(\text{EX\_etoh\_e})$ in $\text{mmol gDW}^{-1}\,\text{h}^{-1}$.
- **Normalized Progress**: $r(x) = \frac{s(x) - S_0}{H - S_0}$ (unclipped for feasible candidates; `valid = 0` yields `s = null, r = null`).
- **Published Starter Baseline $x_{S_0}$ (`K = 3, F = 1.3`, `r = 0.0`)**:
  - `min_guaranteed_etoh_flux` $= 6.178520\,\text{mmol gDW}^{-1}\,\text{h}^{-1}$
  ```json
  {
  "knockouts": [
    "TPI",
    "EX_o2_e/O2tex"
  ],
  "up_regulations": [
    "PDH"
  ],
  "down_regulations": []
}
  ```
- **Published Human Frontier Target Scalar $H$ (`K = 5, F = 1.3`, `r = 1.0`)**:
  - `min_guaranteed_etoh_flux` $= 15.719051\,\text{mmol gDW}^{-1}\,\text{h}^{-1}$
- **Whitelisted Verifier Diagnostics Returned Each Round**:
  `["min_guaranteed_etoh_flux", "mutant_max_growth_hr", "wt_growth_hr", "mutant_growth_fraction", "n_interventions", "n_knockouts", "n_up_regulations", "n_down_regulations"]`
