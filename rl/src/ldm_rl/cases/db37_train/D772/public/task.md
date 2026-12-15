# D772: Porous $\mathrm{Cu\text{-}TDPAT}$ MOF 5-Step Post-Combustion $\mathrm{CO}_2$ Capture VSA/PSA Productivity Maximization

## Scientific Objective
Maximize the cyclic-steady-state **$\mathrm{CO}_2$ productivity** (in **$\mathrm{mol\;CO_2 / (kg_{ads} \cdot s)}$**, **higher is better**) of a 5-step Vacuum/Pressure Swing Adsorption (VSA/PSA) cycle packed with the porous metal–organic framework **$\mathrm{Cu\text{-}TDPAT}$** capturing $\mathrm{CO}_2$ from coal-fired flue gas ($15\%\;\mathrm{CO}_2 / 85\%\;\mathrm{N}_2$ at $313.15\text{ K}$), subject to strict US DOE purity ($\ge 90\%$) and recovery ($\ge 90\%$) constraints evaluated by the Argonne National Laboratory **PSASimulator.jl** non-isothermal WENO finite-volume PDE solver (Yancy-Caballero et al. 2020 *Mol. Syst. Des. Eng.* `5(7):1205–1218`, DOI `10.1039/D0ME00060D`, Table S10).

## Physical Process & Governing Equations
- **5-Step Light-Reflux VSA/PSA Cycle** (`L = 1.0 m` fixed bed, `N = 10` WENO finite volumes, integrated to cyclic steady state):
  1. Pressurization with feed ($P_l \to P_0$)
  2. High-pressure adsorption ($t_{\text{ads}}$, superficial feed velocity $v_0$, molar feed rate $\dot{n}_0 = P_0 v_0 / (R T_0)$)
  3. Heavy reflux / co-current blowdown ($P_0 \to P_I = 10^4\text{ Pa}$, reflux fraction $\alpha$)
  4. Counter-current evacuation ($P_I \to P_l$)
  5. Light reflux / purge (fraction $\beta$)
- **Adsorbent**: Porous **$\mathrm{Cu\text{-}TDPAT}$** MOF with dual-site Langmuir $\mathrm{CO}_2/\mathrm{N}_2$ adsorption isotherms and coupled non-isothermal mass/energy/momentum Ergun PDEs (exact material & isotherm parameter vectors provided in `/workspace/inputs/public/public_spec.json`).
- **6 Continuous Operating Variables & Published Table 4 Bounds**:
  - `P_0_Pa` $\in [1.0 \times 10^5,\; 1.0 \times 10^6]$ (adsorption feed pressure, Pa)
  - `t_ads_s` $\in [5.0,\; 1000.0]$ (adsorption step duration, s)
  - `alpha` $\in [0.01,\; 0.99]$ (light reflux ratio, dimensionless)
  - `v_0_m_s` $\in [0.1,\; 2.0]$ (inlet interstitial/superficial feed velocity, m/s)
  - `beta` $\in [0.01,\; 1.0]$ (heavy reflux ratio, dimensionless)
  - `P_l_Pa` $\in [1.0 \times 10^4,\; 5.0 \times 10^4]$ (evacuation vacuum pressure, Pa; must satisfy $P_0 > P_l$)
- **Strict Constraints (US DOE Post-Combustion Capture)**:
  1. $\mathrm{CO}_2$ product purity $\ge 0.90$
  2. Normalized $\mathrm{CO}_2$ recovery $\mathrm{recovery} / \mathrm{MB} \ge 0.90$
  3. Cyclic steady-state mass balance $|\mathrm{MB} - 1.0| \le 0.01$ and all native `PSASimulator.jl` constraints `<= 1e-6`.

## Candidate JSON Schema (`/workspace/candidate.json`)
```json
{"P_0_Pa": 250000.0, "t_ads_s": 120.0, "alpha": 0.12, "v_0_m_s": 0.80, "beta": 1.0, "P_l_Pa": 10000.0}
```

## Disclosed Starter Baseline
- **Starter Baseline ($x_{S_0}$, verbatim published Cu-TDPAT Table S5 feasible operating point)**:
  ```json
  {"P_0_Pa": 160000.0, "t_ads_s": 657.72, "alpha": 0.21, "v_0_m_s": 0.16, "beta": 1.0, "P_l_Pa": 10000.0}
  ```
  - Official Verifier score: **`productivity = 0.00036847 mol CO2/(kg*s)`** (`purity = 0.9469`, `recovery = 0.9531`, `MB = 1.0001`, $r = 0.0$).
