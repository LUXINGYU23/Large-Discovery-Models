# D865: Whole-Body 16-Organ Clinical PBPK Calibration (Mavoglurant Study A2121, 28D)

## Scientific Context
You are calibrating a **28-dimensional hierarchical whole-body Physiologically Based Pharmacokinetic (PBPK)** model of **mavoglurant** (a metabotropic glutamate receptor 5 antagonist) across **16 coupled physiological organ compartments** (Lungs, Heart, Brain, Skeletal Muscle, Adipose, Skin, Spleen, Pancreas, Liver, Stomach, Gut, Bone, Kidneys, Arterial Blood, Venous Blood, Rest of Body) against **268 real human plasma concentration measurements** from **20 healthy subjects** in Novartis Clinical Study A2121 (Elmokadem et al., *CPT: Pharmacometrics & Systems Pharmacology* 12(3): 300–310, 2023, DOI `10.1002/psp4.12926`).

## Black-Box Evaluation Protocol
- The full 16-organ coupled physiological ODE system together with all 20 patients' clinical covariates (body weights, IV infusion doses/durations, sampling schedules) and all 268 observed venous plasma concentrations live exclusively inside the external verifier container.
- **Objective (minimize):** Exact hierarchical Bayesian negative log-posterior $\mathrm{NLP}(\theta) = -\log p(y \mid \theta) - \log p(\theta)$ (in nats), combining the exact normalized LogNormal clinical observation likelihood (including the $-N \log \sigma$ determinant term so inflating $\sigma$ strictly degrades the objective) with the published informative physiological priors (`LogNormal` on clearance and tissue partition coefficients, `Truncated Cauchy(0, 0.5)` on $\sigma$ and $\omega$, `Normal(0, 1)` on patient random effects $\eta_1, \dots, \eta_{20}$).
- **Published Baseline (`S0`):** The exact published prior median vector (`sigma = 0.5`, `CLint_hat = exp(7.1)`, `Kb* = exp(mu_prior)`, `omega = 0.5`, `eta_i = 0.0`) evaluates to **`NLP(S0) = 1371.346660`** nats (reward `0.0`, `log_conc_rmse = 0.4427`).
- **Verifier Diagnostics:** Each evaluation returns `neg_log_posterior`, `neg_log_likelihood`, `neg_log_prior`, `log_conc_rmse`, and `worst_patient_log_rmse`.

## Design Space (28 Continuous Hierarchical PBPK Parameters)
Submit a JSON object with exact single key `"params"` mapping all 28 parameter names below to finite floats inside bounds (also stored in `/workspace/inputs/public/public_spec.json`):

| Parameter | Group | Units | Bounds | Baseline `S0` | Description |
|---|---|---|---|---:|---|
| `sigma` | `ERROR_MODEL` | `log-SD` | `[0.02, 3]` | `0.5` | Proportional log-plasma concentration residual error SD (Truncated Cauchy(0, 0.5) prior) |
| `CLint_hat` | `CLEARANCE` | `L/h` | `[300, 5000]` | `1211.97` | Population typical hepatic intrinsic clearance (LogNormal(7.1, 0.25) prior) |
| `KbBR` | `PARTITION` | `-` | `[0.5, 15]` | `3.00417` | Brain-to-blood tissue partition coefficient (LogNormal(1.1, 0.25) prior) |
| `KbMU` | `PARTITION` | `-` | `[0.2, 10]` | `1.34986` | Skeletal muscle-to-blood tissue partition coefficient (LogNormal(0.3, 0.25) prior) |
| `KbAD` | `PARTITION` | `-` | `[1, 30]` | `7.38906` | Adipose tissue-to-blood partition coefficient (LogNormal(2.0, 0.25) prior) |
| `KbBO` | `PARTITION` | `-` | `[0.2, 8]` | `1.03045` | Bone-to-blood tissue partition coefficient (LogNormal(0.03, 0.25) prior) |
| `KbRB` | `PARTITION` | `-` | `[0.2, 10]` | `1.34986` | Rest-of-body-to-blood tissue partition coefficient (LogNormal(0.3, 0.25) prior) |
| `omega` | `IIV` | `log-SD` | `[0.01, 1]` | `0.5` | Inter-individual variability SD on intrinsic clearance (Truncated Cauchy(0, 0.5) on (0, 1]) |
| `eta_01` | `PATIENT_RE` | `z-score` | `[-4.5, 4.5]` | `0` | Patient 01 non-centered clearance random effect (Standard Normal(0, 1) prior) |
| `eta_02` | `PATIENT_RE` | `z-score` | `[-4.5, 4.5]` | `0` | Patient 02 non-centered clearance random effect (Standard Normal(0, 1) prior) |
| `eta_03` | `PATIENT_RE` | `z-score` | `[-4.5, 4.5]` | `0` | Patient 03 non-centered clearance random effect (Standard Normal(0, 1) prior) |
| `eta_04` | `PATIENT_RE` | `z-score` | `[-4.5, 4.5]` | `0` | Patient 04 non-centered clearance random effect (Standard Normal(0, 1) prior) |
| `eta_05` | `PATIENT_RE` | `z-score` | `[-4.5, 4.5]` | `0` | Patient 05 non-centered clearance random effect (Standard Normal(0, 1) prior) |
| `eta_06` | `PATIENT_RE` | `z-score` | `[-4.5, 4.5]` | `0` | Patient 06 non-centered clearance random effect (Standard Normal(0, 1) prior) |
| `eta_07` | `PATIENT_RE` | `z-score` | `[-4.5, 4.5]` | `0` | Patient 07 non-centered clearance random effect (Standard Normal(0, 1) prior) |
| `eta_08` | `PATIENT_RE` | `z-score` | `[-4.5, 4.5]` | `0` | Patient 08 non-centered clearance random effect (Standard Normal(0, 1) prior) |
| `eta_09` | `PATIENT_RE` | `z-score` | `[-4.5, 4.5]` | `0` | Patient 09 non-centered clearance random effect (Standard Normal(0, 1) prior) |
| `eta_10` | `PATIENT_RE` | `z-score` | `[-4.5, 4.5]` | `0` | Patient 10 non-centered clearance random effect (Standard Normal(0, 1) prior) |
| `eta_11` | `PATIENT_RE` | `z-score` | `[-4.5, 4.5]` | `0` | Patient 11 non-centered clearance random effect (Standard Normal(0, 1) prior) |
| `eta_12` | `PATIENT_RE` | `z-score` | `[-4.5, 4.5]` | `0` | Patient 12 non-centered clearance random effect (Standard Normal(0, 1) prior) |
| `eta_13` | `PATIENT_RE` | `z-score` | `[-4.5, 4.5]` | `0` | Patient 13 non-centered clearance random effect (Standard Normal(0, 1) prior) |
| `eta_14` | `PATIENT_RE` | `z-score` | `[-4.5, 4.5]` | `0` | Patient 14 non-centered clearance random effect (Standard Normal(0, 1) prior) |
| `eta_15` | `PATIENT_RE` | `z-score` | `[-4.5, 4.5]` | `0` | Patient 15 non-centered clearance random effect (Standard Normal(0, 1) prior) |
| `eta_16` | `PATIENT_RE` | `z-score` | `[-4.5, 4.5]` | `0` | Patient 16 non-centered clearance random effect (Standard Normal(0, 1) prior) |
| `eta_17` | `PATIENT_RE` | `z-score` | `[-4.5, 4.5]` | `0` | Patient 17 non-centered clearance random effect (Standard Normal(0, 1) prior) |
| `eta_18` | `PATIENT_RE` | `z-score` | `[-4.5, 4.5]` | `0` | Patient 18 non-centered clearance random effect (Standard Normal(0, 1) prior) |
| `eta_19` | `PATIENT_RE` | `z-score` | `[-4.5, 4.5]` | `0` | Patient 19 non-centered clearance random effect (Standard Normal(0, 1) prior) |
| `eta_20` | `PATIENT_RE` | `z-score` | `[-4.5, 4.5]` | `0` | Patient 20 non-centered clearance random effect (Standard Normal(0, 1) prior) |

## Output Format
Write one UTF-8 JSON file per candidate containing **one single design object** directly (do **not** wrap designs in a batch file or a `{"candidates": [...]}` array envelope; submit multiple separate single-candidate `.json` files via `submit_candidates`):
```json
{
  "params": {
    "sigma": 0.5,
    "CLint_hat": 1211.967,
    ...
    "eta_20": 0.0
  }
}
```
