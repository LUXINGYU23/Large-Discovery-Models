# D766 — Temperature-Indexed Plating-Constrained 24D Multistage Fast-Charging Map for LG M50 21700 Cells

## 1. Scientific & Engineering Problem
Design a temperature-indexed **8-stage Multistage Constant-Current (MSCC) fast-charging map** across three ambient temperatures (`0 °C`, `10 °C`, and `25 °C`) for a commercial **5.0 Ah LG M50 21700** cylindrical `NMC811 / Graphite-SiOx` lithium-ion cell (`O'Kane et al., PCCP 2022` coupled electrochemical–thermal–SEI–lithium-plating Doyle–Fuller–Newman model).

At each ambient temperature $T_{\text{amb}} \in \{0, 10, 25\}\,^\circ\text{C}$, the cell starts from uniform equilibrium at **$2\%$ SOC** and temperature $T_{\text{init}} = T_{\text{amb}}$ under natural convection ($h = 10.0\,\text{W m}^{-2}\,\text{K}^{-1}$). Charging executes 8 equal-capacity constant-current stages spanning $2\% \to 80\%$ SOC ($\Delta \text{SOC} = 9.75\%$ per stage, i.e. stage $k$ runs at $c_k\,\text{C}$ for $0.0975 / c_k \times 3600\,\text{s}$ or until terminal voltage hits $4.20\,\text{V}$), followed by a $4.20\,\text{V}$ constant-voltage hold until current tapers to $\text{C}/20$.

Because graphite solid-state diffusivity and intercalation exchange-current density obey steep Arrhenius scaling, cold-temperature (`0 °C`) charging exhibits a strongly non-convex bimodal electrothermal regime between anode-separator lithium-plating overpotential $\eta_{\text{pl}}(x=L_n, t)$ and Joule/entropic self-heating: intermediate `0 °C` currents ($\sim 0.20\text{--}1.35\,\text{C}$) fail to warm the cell rapidly enough before high-SOC graphite polarization drops below $+5.0\,\text{mV}$, so plating-safe `0 °C` schedules must either stay in the ultra-low trickle regime ($\le 0.18\,\text{C}$, as in $x_{S_0}$) while accelerating `10 °C` / `25 °C` stages, or deliver a strong early low-SOC self-heating current ($\ge 1.45\,\text{C}$) followed by steep monotonic tapering down toward $\sim 0.25\text{--}0.30\,\text{C}$ at high SOC. Meanwhile, room-temperature (`25 °C`) aggressive C-rates are bounded by the $45.10\,^\circ\text{C}$ thermal degradation ceiling.

## 2. Candidate JSON Schema (`/workspace/candidate.json`)
Write a JSON object with **exact** keys:
```json
{
  "crates_0C":  [c0_1, c0_2, c0_3, c0_4, c0_5, c0_6, c0_7, c0_8],
  "crates_10C": [c10_1, c10_2, c10_3, c10_4, c10_5, c10_6, c10_7, c10_8],
  "crates_25C": [c25_1, c25_2, c25_3, c25_4, c25_5, c25_6, c25_7, c25_8]
}
```
- Every array must contain **exactly 8 finite floating-point numbers** (stages 1..8 from $2\%$ to $80\%$ SOC).
- **Domain bounds**: every C-rate must satisfy $0.10 \le c \le 3.00\,\text{C}$.

## 3. Hard Physical Feasibility Constraints
A candidate is `valid = 1` (`feasible = true`) if and only if the coupled DFN-Thermal-SEI-Plating PDE system converges at all three ambient temperatures (`0 °C`, `10 °C`, `25 °C`) and satisfies on the $2\% \to 80\%$ SOC charging window ($0 \le t \le t_{80}$, where $t_{80}$ is the time at which transferred charge reaches $3.90\,\text{Ah}$):
1. **Target SOC Attainment**: Transferred charge reaches at least $3.90\,\text{Ah}$ ($80\%$ SOC) at all three temperatures.
2. **Anode–Separator Lithium-Plating Safety Buffer**: Minimum lithium-plating reaction overpotential at the anode–separator interface satisfies
   $$\min_{0 \le t \le t_{80}} \eta_{\text{pl,sep}}(t) \ge +5.0\,\text{mV}$$
   at `0 °C`, `10 °C`, and `25 °C`.
3. **Thermal Degradation Ceiling**: Peak volume-averaged cell temperature satisfies
   $$\max_{0 \le t \le t_{80}} T_{\text{cell}}(t) \le 45.10\,^\circ\text{C}$$
   at `0 °C`, `10 °C`, and `25 °C` (`45.0 °C` ceiling with `0.10 °C` published table-rounding margin).
4. **Terminal Voltage Guard**: $\max_t V_{\text{cell}}(t) \le 4.25\,\text{V}$.

## 4. Objective, Anchor Scores ($S_0$, $H$), and Verifier Feedback
- **Primary Objective (Minimize)**: Mean $2\% \to 80\%$ SOC charging time across the three ambient temperatures:
  $$J(x) = \frac{t_{80}(0\,^\circ\text{C}) + t_{80}(10\,^\circ\text{C}) + t_{80}(25\,^\circ\text{C})}{3} \quad [\text{min}]$$
- **Directed Score & Normalized Progress**: $s(x) = -J(x)$, $r(x) = \frac{s(x) - S_0}{H - S_0}$ (unclipped for feasible candidates; `valid = 0` yields `s = null, r = null`).
- **Constructible Conservative Baseline $x_{S_0}$ (`r = 0.0`)**:
  - `mean_t80_min` $= 144.543989\,\text{min}$ ($S_0 = -144.543989$)
  ```json
  {
  "crates_0C": [
    0.18,
    0.17,
    0.16,
    0.15,
    0.14,
    0.13,
    0.11,
    0.1
  ],
  "crates_10C": [
    1.45,
    1.38,
    1.28,
    1.18,
    1.02,
    0.86,
    0.7,
    0.5
  ],
  "crates_25C": [
    1.55,
    1.45,
    1.32,
    1.22,
    1.12,
    1.02,
    0.9,
    0.75
  ]
}
  ```
- **Published Human Frontier Target Scalar $H$ (`r = 1.0`)**:
  - `mean_t80_min` $= 46.603018\,\text{min}$ ($H = -46.603018$)
- **Whitelisted Verifier Diagnostics Returned Each Round**:
  `["t80_0C_min", "t80_10C_min", "t80_25C_min", "mean_t80_min", "min_eta_sep_0C_mV", "min_eta_sep_10C_mV", "min_eta_sep_25C_mV", "max_T_0C_C", "max_T_10C_C", "max_T_25C_C"]`
