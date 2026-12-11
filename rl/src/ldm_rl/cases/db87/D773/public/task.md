# D773: Porous Zeolite 13X 5-Step Post-Combustion $\mathrm{CO}_2$ Capture VSA/PSA Purity Maximization

## Scientific Objective
Maximize the cyclic-steady-state **log-impurity reduction score** $s = -\log_{10}(\max(1 - \mathrm{purity},\; 10^{-15}))$ (**higher is better**, equivalent to maximizing $\mathrm{CO}_2$ product purity while eliminating near-ceiling compression as $\mathrm{purity} \to 1$) of a 5-step VSA/PSA cycle packed with commercial benchmark **Zeolite 13X** capturing $\mathrm{CO}_2$ from coal flue gas ($15\%\;\mathrm{CO}_2 / 85\%\;\mathrm{N}_2$ at $313.15\text{ K}$), subject to strict $\ge 90\%$ $\mathrm{CO}_2$ recovery evaluated by **PSASimulator.jl** (Yancy-Caballero et al. 2020 *Mol. Syst. Des. Eng.* `5(7):1205–1218`, DOI `10.1039/D0ME00060D`, Table S4).

## Physical Process & Governing Equations
- **5-Step Light-Reflux VSA/PSA Cycle** (`L = 1.0 m`, `N = 10` WENO finite volumes, non-isothermal Ergun + dual-site Langmuir PDE integrated to cyclic steady state; exact Zeolite 13X parameters in `/workspace/inputs/public/public_spec.json`).
- **6 Continuous Operating Variables & Published Table 4 Bounds**:
  - `P_0_Pa` $\in [1.0 \times 10^5,\; 1.0 \times 10^6]$ (adsorption feed pressure, Pa)
  - `t_ads_s` $\in [5.0,\; 1000.0]$ (adsorption step duration, s)
  - `alpha` $\in [0.01,\; 0.99]$ (light reflux ratio, dimensionless)
  - `v_0_m_s` $\in [0.1,\; 2.0]$ (feed velocity, m/s)
  - `beta` $\in [0.01,\; 1.0]$ (heavy reflux ratio, dimensionless)
  - `P_l_Pa` $\in [1.0 \times 10^4,\; 5.0 \times 10^4]$ (evacuation pressure, Pa; must satisfy $P_0 > P_l$)
- **Strict Constraints**:
  1. Normalized $\mathrm{CO}_2$ recovery $\mathrm{recovery} / \mathrm{MB} \ge 0.90$
  2. Cyclic steady-state mass balance $|\mathrm{MB} - 1.0| \le 0.01$ and all native `PSASimulator.jl` constraints `<= 1e-6`.
- **Objective (maximize, near-ceiling log transform)**:
  $$s = -\log_{10}(\max(1 - \mathrm{purity},\; 10^{-15}))$$

## Candidate JSON Schema (`/workspace/candidate.json`)
```json
{"P_0_Pa": 150000.0, "t_ads_s": 250.0, "alpha": 0.15, "v_0_m_s": 0.30, "beta": 1.0, "P_l_Pa": 10000.0}
```

## Disclosed Starter Baseline
- **Starter Baseline ($x_{S_0}$, verbatim published Zeolite 13X Table S10 operating point)**:
  ```json
  {"P_0_Pa": 763336.0, "t_ads_s": 46.0896, "alpha": 0.0951027, "v_0_m_s": 0.96592, "beta": 1.0, "P_l_Pa": 10497.9}
  ```
  - Official Verifier score: **`s = 0.999503`** (raw `purity = 0.89989`, `rec/MB = 0.9132 >= 0.90`, `MB = 1.0004`, $r = 0.0$).
