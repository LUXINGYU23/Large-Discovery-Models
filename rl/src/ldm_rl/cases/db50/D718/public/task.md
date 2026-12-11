# CoMT-CAMD Binary Zeotropic Mixture & Subcritical Organic Rankine Cycle Co-Design

## Chemical & Process Engineering Objective
Jointly select **two distinct organic working-fluid components** (`smiles_pair` from the 62-molecule non-associating $\le 6$-segment CoMT-CAMD design space in `/workspace/inputs/public/public_spec.json`), their **molar composition** (`mole_fraction_1` $\in [0.01, 0.99]$), and **subcritical ORC operating pressures and superheat** (`p_cond_bar`, `p_evap_bar`, `dt_superheat_K`) to exploit **non-isothermal zeotropic temperature glide** across the condenser and evaporator and **maximize net power output $P_{\text{net}}$ (`kW`)**, evaluated with **heterosegmented polar GC-PC-SAFT + Joback (`FeOs 0.8.0`)**.

## Hard Thermodynamic, Stability & Pinch Constraints
1. Single-phase liquid miscibility stability (`State.is_stable()`) at condenser bubble point;
2. 10-node discretized two-phase condenser temperature-glide pinch check $\Delta T_{\text{cond}}(h) \ge 10.0\,\text{K}$ against cooling water ($25\,^\circ\text{C} \to 40\,^\circ\text{C}$);
3. Heat-source pinch $T_{\text{hs,in}} - T_3 \ge 20.0\,\text{K}$, evaporator bubble approach $20.0\,\text{K}$, and heat-source outlet restriction $T_{\text{hs,out}} \ge 125.0\,^\circ\text{C}$;
4. Subcritical mixture pressure bounds $1.0\,\text{bar} \le p_{\text{cond}} < p_{\text{evap}} \le 50.0\,\text{bar}$ and $10^{-3} \le p / p_{\text{crit,mix}} \le 0.80$.

## Submission Contract
Write `/workspace/candidate.json` with keys `"smiles_pair"`, `"p_cond_bar"`, `"p_evap_bar"`, `"dt_superheat_K"`, and `"mole_fraction_1"`. Both component order and non-canonical SMILES atom numbering are invariant.
