# D858: Gastric Cancer EGFR/c-MET Signaling ODE MAP Calibration (136D, Raimundez_PCB2020)

## Scientific Context
You are performing a 136-parameter **Maximum A Posteriori (MAP)** calibration of a mechanistic nonlinear ordinary differential equation (ODE) signaling model of **EGFR and c-MET (MET exon 14 skipping / amplification) crosstalk** in human gastric cancer cell lines (**MKN1** and **Hs746T**) treated with **EGF**, **cetuximab (CET)**, and a **c-MET kinase inhibitor (METinh)** (Raimúndez et al., *PLOS Comput. Biol.* 2020; PEtab benchmark suite, Schmiester et al., *PLOS Comput. Biol.* 2021).

Evaluations run inside an isolated external **AMICI 1.2.0** (compiled C++ **SUNDIALS CVODES** stiff BDF ODE solver, `rtol = atol = 1e-8`) + **PEtab 0.10.0** verifier against **627 real experimental Western-blot measurements** spanning **170 distinct drug/dose/time-course/medium experimental conditions** and **4 steady-state pre-equilibrations**.

## Black-Box Evaluation Protocol
- The compiled C++ ODE solver, SBML reaction network (22 biochemical species), and all 627 experimental measurements live exclusively inside the external verifier container.
- All measurement noise standard deviations are **fixed experimentally** (`0` estimated noise parameters).
- **Objective (minimize):** Total Negative Log-Posterior (`NLP`, in nats):
  $$\text{NLP}(x) = -\ln \mathcal{L}_{\text{data}}(x) - \ln p_{\text{prior}}(x)$$
  where $-\ln \mathcal{L}_{\text{data}}$ sums the exact PEtab Gaussian negative log-likelihood across all 627 measurements and $-\ln p_{\text{prior}}$ sums the 32 published parameter priors (17 `parameterScaleNormal` priors on receptor affinities & kinase rates, 15 zero-centered `laplace(0, 3)` sparsity priors on cell-line/medium differential parameters `d_*`).
- **Published Baseline (`S0`):** The canonical prior-mode / unit-neutral parameter point (`0.0` in `log10` scale for flat positive rates/scalings, `0.0` for linear `d_*`, and exact prior mean $\mu$ for the 17 Gaussian-prior parameters) evaluates to **`NLP = 77392.4213`** (`nllh_data = 77342.0788`, `nlp_prior = 50.3426`, `170/170` conditions converged).
- **Tight Coupling Structure:** The 136 parameters split into **27 core signaling kinetic & affinity rates**, **15 c-MET cross-activation ratios (`xi_*`)**, **15 cell-line/medium differential shifts (`d_*`, linear scale `[-3, 3]`)**, and **79 blot-specific observable scaling factors (`s_*`)**. Kinetics and observable scalings are strongly coupled: fitting scalings alone at neutral kinetics captures only ~10% of the objective gap, and collapsing scalings (`s_* -> 10^-5`) worsens `NLP` to `109,905`.
- **Feasibility & Stability:** Every candidate must satisfy all 136 box bounds and achieve clean CVODES integration on all `170/170` experimental conditions (`status == 0`, finite `llh`).
- **Verifier Diagnostics:** Each evaluation returns `nlp_total`, `nllh_data`, `nlp_prior`, `conditions_converged`, `conditions_total`, and `eval_wall_s`.

## Design Space (136 Continuous Parameters)
All 136 parameter names, scales (`log10` for 121 parameters, `lin` for 15 `d_*` parameters), exact bounds `[lb, ub]` in **parameter scale**, prior types/parameters, groups, and baseline `S0` values are provided in **`/workspace/inputs/public/public_spec.json`**.

> **Important Scale Convention:** Submit values in **parameter scale** (`log10(theta)` for the 121 `log10` parameters, e.g., `[-5.0, 3.0]` or `[-3.0, 3.0]`; linear value for the 15 `lin` `d_*` parameters in `[-3.0, 3.0]`), matching `/workspace/inputs/public/public_spec.json` verbatim.

## Output Format
Write one UTF-8 JSON file per candidate containing **one single design object** directly (do **not** wrap designs in a batch file or a `{"candidates": [...]}` array envelope; submit multiple separate single-candidate `.json` files via `submit_candidates`):
```json
{
  "params": {
    "KD_EGFR_CET": -0.4089,
    "KD_EGFR_EGF": 0.301,
    "...": 0.0
  }
}
```
