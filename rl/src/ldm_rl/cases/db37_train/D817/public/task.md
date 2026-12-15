# D817 — Field-Scale 3D Microbially Induced Calcite Precipitation (MICP) CO₂ Caprock Leakage Mitigation (OPM Flow)

## Problem Statement
Design a 5-phase **Microbially Induced Calcite Precipitation (MICP)** injection strategy (`15` continuous durations in days) to seal a vertical caprock leakage pathway in a 3D geological $\text{CO}_2$ sequestration reservoir modeled in **OPM Flow** (`WATER` + `MICP` + `WMICP` coupled reactive biogeochemical transport, Tveit & Landa-Marbán 2022, DOI `10.48550/arXiv.2201.00669`; Landa-Marbán et al. *IJGGC* 2021).

- **3D Domain**: Quarter-symmetry 3D two-aquifer + caprock system (`100 m × 100 m × 30 m`, `37 × 37 × 30` grid, `13,710` active cells). Upper aquifer: $z \in [0, 5]\text{ m}$; 20 m sealing caprock: $z \in [5, 25]\text{ m}$ with a single $1\text{ m} \times 1\text{ m}$ vertical leakage path at $x \in [12, 13]\text{ m},\ y \in [14, 15]\text{ m}$; lower aquifer: $z \in [25, 30]\text{ m}$ ($\phi_0 = 0.15$, aquifer $k = 10^{-14}\text{ m}^2$, leakage $k_l = 2\times 10^{-14}\text{ m}^2$).
- **Injection Phases**: A multi-segment vertical MICP well at $(0, 0)$ in the lower aquifer executes 5 sequential phases (separated by 0.01 h water convergence buffers):
  1. **Phase I**: Microbial suspension (`0.01 kg/m³`, `Q = 0.02 m³/s`) → water flush → shut-in
  2. **Phase II**: Oxygen growth solution (`0.04 kg/m³ O₂`, `Q = 0.02 m³/s`) → water flush → shut-in
  3. **Phase III**: Urea solution (`60 kg/m³`, `Q = 0.02 m³/s`) → water flush → shut-in
  4. **Phase IV**: Co-injection (`0.04 kg/m³ O₂ + 60 kg/m³ urea`, `Q = 0.02 m³/s`) → water flush → shut-in
  5. **Phase V**: Co-injection (`0.04 kg/m³ O₂ + 60 kg/m³ urea`, `Q = 0.02 m³/s`) → water flush → shut-in

## Objective (**MAXIMIZE**)
Maximize the published Eq. (13) MICP leakage-plugging objective (Tveit & Landa-Marbán 2022):
$$J(\hat{x}) = \sum_{p \in \{\text{III}, \text{IV}, \text{V}\} } \max_{c \in \mathcal{L}} \phi_c(c, t_3^p) - \gamma \sum_{p=1}^{5} (s_p + w_p + n_p), \quad \gamma = 7.14 \times 10^{-3}\,\text{d}^{-1}$$
where $\phi_c(c, t_3^p)$ is the calcite volume fraction inside the 20-cell vertical caprock leakage path $\mathcal{L}$ at the end of Phase $p$.

- **Baseline Score ($S_0$, $r=0$)**: **`-0.059779`**
## Candidate Schema & Hard Constraints
Write strict JSON to `/workspace/candidate.json` (also mirrored in `/workspace/inputs/public/public_spec.json` when mounted):
```json
{
  "sol_days": [1.0, 1.0, 1.0, 1.0, 1.0],
  "wat_days": [0.05, 0.05, 0.05, 0.05, 0.05],
  "nof_days": [2.0, 2.0, 2.0, 2.0, 2.0]
}
```
- Exact keys: `sol_days`, `wat_days`, `nof_days` (each a list of 5 finite non-boolean floats).
- Bounds (in days): `sol_days[p] ∈ [0.0, 5.0]`, `wat_days[p] ∈ [0.0, 5.0]`, `nof_days[p] ∈ [0.0, 6.0]`.
- Minimum total duration: `sum(sol_days) + sum(wat_days) + sum(nof_days) >= 0.01` days.
- The JSON shown above is the complete published starter baseline $x_{S_0}$ ($S_0 = -0.059779$).
