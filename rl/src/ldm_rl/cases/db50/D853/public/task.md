# D853 — HDR Prostate Brachytherapy Dwell-Time Planning on a Sealed Clinical Patient

## 1. Clinical and physical problem
A prostate-cancer patient receives high-dose-rate (HDR) brachytherapy as monotherapy: **38 Gy in 4 fractions**, delivered by an **192Ir Flexisource** that steps through **13 implanted catheters** and stops at **55 dwell positions**. You design the **dwell time at each of the 55 positions**. The dose in every tissue voxel is the sum of the contributions of all dwell positions, each proportional to its dwell time (TG-43 dose kernel, roughly inverse-square in the distance to the source).

The patient is the public test case `Prostate_BT_01` of **TROTS, The Radiotherapy Optimisation Test Set** (Zenodo `10.5281/zenodo.3461021`), and the planning problem is the one of Breedveld et al., *Fast automated multi-criteria planning for HDR brachytherapy explored for prostate cancer*, Phys. Med. Biol. 64 (2019) 205002 (`10.1088/1361-6560/ab44ff`), Table 2. The patient's delineated anatomy and the clinical dose-kernel data are **sealed inside the external verifier**: 7750 prostate voxels, 4062 urethra voxels, 3869 rectum voxels and 2466 bladder voxels (rectum and bladder are the parts within 15 mm of the prostate). You never see voxel positions or dose values; you see only the dose-volume read-outs listed in section 5. There is no network access.

What you do know is where the source stops. The table in section 6 gives the 3D coordinates (mm, patient coordinate system of the CT) of all 55 dwell positions; the same data are in `/workspace/inputs/public/public_spec.json` (`dwell_positions`).

## 2. Candidate JSON (`/workspace/candidate.json`)
```json
{"dwell_times": [t_0, t_1, ..., t_54]}
```
- Exactly one key, `dwell_times`: a list of **exactly 55 JSON numbers**, in the dwell-position order of section 6.
- Each value must satisfy **`0 <= t_i <= 300`** (native dwell-time unit of the TROTS file; the dose is linear in every `t_i`).
- Anything else (other keys, duplicate keys, wrong length, strings, booleans, nested lists, NaN/Infinity, values outside the range) is rejected with `valid = 0` and an `error` text.

## 3. Objective (minimise)
**Urethra LTCP overdose penalty** (wish-list priority 2 of the paper: cost function "LTCP" with reference dose 90% = 34.2 Gy and alpha = -0.5):

`urethra_ltcp = mean over the 4062 urethra voxels of exp(0.5 * (d_i - 34.2))`, with `d_i` the voxel dose in Gy.

Lower is better. The value cannot go below 0.

## 4. Hard constraints (`valid = 1` only if all eight hold)
All voxel counts use the exact indicator `d_i >= threshold`. Rows 1-5 are the hard constraints of the paper's wish-list. Rows 6-8 lock the paper's other objectives (prostate coverage goal, rectum V70, bladder V70) at the level of the published plan, so the urethra can only be spared further without giving anything else up.

| # | Structure | Requirement | Exact test used by the verifier |
|---|---|---|---|
| 1 | Urethra | D1% <= 120% | at most **40** of 4062 voxels with dose >= **45.6 Gy** |
| 2 | Rectum | maximum dose <= 100% | every voxel dose <= **38.0 Gy** |
| 3 | Bladder | maximum dose <= 100% | every voxel dose <= **38.0 Gy** |
| 4 | Rectum | D1cc <= 80% | at most **216** of 3869 voxels with dose >= **30.4 Gy** |
| 5 | Bladder | D1cc <= 80% | at most **194** of 2466 voxels with dose >= **30.4 Gy** |
| 6 | Prostate | coverage V100 >= 95% | at least **7363** of 7750 voxels with dose >= **38.0 Gy** |
| 7 | Rectum | V70 not worse than the published plan | at most **311** of 3869 voxels with dose >= **26.6 Gy** |
| 8 | Bladder | V70 not worse than the published plan | at most **47** of 2466 voxels with dose >= **26.6 Gy** |

The 30.4 Gy and 26.6 Gy levels are the double-precision products `0.8 * 38` and `0.7 * 38` of the TROTS file (`30.400000000000002` and `26.599999999999998`).

## 5. Starter plan, target and feedback
- **Starter plan `x_S0` (valid, `r = 0`)**: the dwell times in the last column of the table in section 6 (also `baseline_candidate` in `/workspace/inputs/public/public_spec.json`). It is a conventional first-order plan: an equal-weight linear dose-penalty optimisation (prostate dose below 100%, urethra dose above 110%, rectum and bladder dose above 70% of the prescription are penalised), uniformly rescaled until the prostate coverage is exactly 95%, dwell times rounded to 0.01. Its read-outs: prostate V100 = 7363 voxels, urethra Dmax = 43.91 Gy, rectum Dmax = 33.19 Gy, bladder Dmax = 31.12 Gy, rectum V70 = 158 voxels, bladder V70 = 32 voxels.
- **Starter score `S0`**: `urethra_ltcp = 14.008618987564649`.
- **Published human frontier `H` (`r = 1`)**: `urethra_ltcp = 5.3721062878441606`, the value of the plan published with the TROTS data set for this patient (the automatically generated multi-criteria plan of the paper). That plan is not given to you.
- **Feedback for a valid candidate**: `valid`, `feasible`, `objective` (= `urethra_ltcp`) and these diagnostics: `urethra_ltcp`, `prostate_v100_pct`, `prostate_v100_voxels`, `prostate_d90_gy`, `prostate_v150_pct`, `urethra_dmax_gy`, `urethra_v120_voxels`, `rectum_dmax_gy`, `bladder_dmax_gy`, `rectum_v80_voxels`, `bladder_v80_voxels`, `rectum_v70_voxels`, `bladder_v70_voxels`, `total_dwell_time`.
- **Feedback for an invalid candidate**: `valid = 0`, `objective = null`, no diagnostics, and an `error` text that names every violated constraint with its measured value and its limit, for example `Hard constraint(s) violated: prostate V100 coverage violated: 7235/7750 voxels >= 38.0 Gy (93.3548%) < required 7363 voxels (95%)`.
- The normalised progress score and any distance to the published plan are never shown during the evaluation.

## 6. Dwell positions and starter plan

| index | catheter | position in catheter | x (mm) | y (mm) | z (mm) | starter dwell time |
|---|---|---|---|---|---|---|
| 0 | 1 | 1 | -3.202 | -182.960 | -724.411 | 2.61 |
| 1 | 1 | 2 | -2.806 | -181.913 | -734.344 | 0.00 |
| 2 | 1 | 3 | -2.743 | -181.435 | -739.319 | 0.00 |
| 3 | 2 | 1 | 4.682 | -192.858 | -714.479 | 51.48 |
| 4 | 2 | 2 | 4.624 | -192.215 | -719.436 | 0.00 |
| 5 | 2 | 3 | 4.610 | -191.509 | -724.385 | 42.95 |
| 6 | 2 | 4 | 4.544 | -191.028 | -729.353 | 9.28 |
| 7 | 2 | 5 | 4.409 | -190.431 | -734.307 | 24.52 |
| 8 | 2 | 6 | 4.595 | -189.840 | -739.267 | 33.54 |
| 9 | 3 | 1 | -5.938 | -188.180 | -715.500 | 22.73 |
| 10 | 3 | 2 | -5.732 | -187.343 | -725.458 | 8.78 |
| 11 | 3 | 3 | -5.717 | -186.823 | -730.430 | 6.15 |
| 12 | 3 | 4 | -5.680 | -186.364 | -735.408 | 8.02 |
| 13 | 3 | 5 | -5.575 | -185.914 | -740.384 | 24.31 |
| 14 | 4 | 1 | -17.382 | -187.813 | -714.468 | 15.21 |
| 15 | 4 | 2 | -16.812 | -187.089 | -724.418 | 8.56 |
| 16 | 4 | 3 | -16.545 | -186.693 | -729.390 | 5.30 |
| 17 | 4 | 4 | -16.211 | -186.318 | -734.360 | 5.11 |
| 18 | 4 | 5 | -16.078 | -185.972 | -739.346 | 8.28 |
| 19 | 5 | 1 | -26.811 | -191.802 | -722.404 | 24.32 |
| 20 | 5 | 2 | -26.321 | -191.163 | -727.338 | 32.77 |
| 21 | 5 | 3 | -25.945 | -190.485 | -732.276 | 0.00 |
| 22 | 5 | 4 | -25.533 | -189.777 | -737.204 | 31.11 |
| 23 | 6 | 1 | 9.832 | -196.668 | -720.483 | 44.17 |
| 24 | 6 | 2 | 9.690 | -196.247 | -725.463 | 0.38 |
| 25 | 6 | 3 | 9.442 | -195.581 | -730.406 | 0.18 |
| 26 | 6 | 4 | 9.394 | -195.073 | -735.378 | 0.86 |
| 27 | 6 | 5 | 9.233 | -194.490 | -740.337 | 1.36 |
| 28 | 7 | 1 | -1.271 | -193.591 | -715.500 | 11.54 |
| 29 | 8 | 1 | -22.378 | -195.076 | -715.500 | 54.63 |
| 30 | 8 | 2 | -21.731 | -194.986 | -720.445 | 0.00 |
| 31 | 8 | 3 | -20.565 | -193.165 | -740.312 | 28.17 |
| 32 | 9 | 1 | -29.344 | -196.672 | -717.436 | 0.00 |
| 33 | 9 | 2 | -29.148 | -196.088 | -722.397 | 17.74 |
| 34 | 9 | 3 | -28.891 | -195.633 | -727.367 | 16.98 |
| 35 | 9 | 4 | -28.808 | -195.015 | -732.327 | 3.43 |
| 36 | 10 | 1 | 5.267 | -203.057 | -717.458 | 4.75 |
| 37 | 10 | 2 | 5.238 | -202.464 | -722.421 | 19.94 |
| 38 | 10 | 3 | 5.238 | -201.793 | -727.374 | 0.00 |
| 39 | 10 | 4 | 5.009 | -201.105 | -732.320 | 5.79 |
| 40 | 10 | 5 | 4.910 | -200.322 | -737.255 | 17.87 |
| 41 | 11 | 1 | -24.779 | -202.978 | -717.439 | 3.43 |
| 42 | 11 | 2 | -24.576 | -202.410 | -722.397 | 0.00 |
| 43 | 11 | 3 | -24.225 | -201.668 | -727.320 | 0.00 |
| 44 | 11 | 4 | -24.032 | -201.110 | -732.282 | 0.00 |
| 45 | 11 | 5 | -23.766 | -200.256 | -737.199 | 3.73 |
| 46 | 12 | 1 | -2.367 | -207.244 | -720.460 | 59.51 |
| 47 | 12 | 2 | -2.272 | -205.725 | -730.339 | 4.53 |
| 48 | 12 | 3 | -2.090 | -204.838 | -735.256 | 11.01 |
| 49 | 12 | 4 | -1.930 | -204.037 | -740.187 | 52.55 |
| 50 | 13 | 1 | -19.873 | -208.288 | -718.500 | 23.34 |
| 51 | 13 | 2 | -19.591 | -207.902 | -723.474 | 97.88 |
| 52 | 13 | 3 | -19.499 | -207.382 | -728.445 | 0.00 |
| 53 | 13 | 4 | -19.128 | -206.833 | -733.396 | 0.00 |
| 54 | 13 | 5 | -19.043 | -206.140 | -738.345 | 96.27 |

Starter plan as JSON (also a valid example of the submission format):
```json
{"dwell_times": [2.61, 0.0, 0.0, 51.48, 0.0, 42.95, 9.28, 24.52, 33.54, 22.73, 8.78, 6.15, 8.02, 24.31, 15.21, 8.56, 5.3, 5.11, 8.28, 24.32, 32.77, 0.0, 31.11, 44.17, 0.38, 0.18, 0.86, 1.36, 11.54, 54.63, 0.0, 28.17, 0.0, 17.74, 16.98, 3.43, 4.75, 19.94, 0.0, 5.79, 17.87, 3.43, 0.0, 0.0, 0.0, 3.73, 59.51, 4.53, 11.01, 52.55, 23.34, 97.88, 0.0, 0.0, 96.27]}
```
