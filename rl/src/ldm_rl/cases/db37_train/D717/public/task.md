# CoMT-CAMD Pure Working-Fluid & Subcritical Organic Rankine Cycle Co-Design

## Chemical & Process Engineering Objective
Jointly design a **pure organic working fluid** (`smiles` from the 62-molecule non-associating $\le 6$-segment CoMT-CAMD molecular space in `/workspace/inputs/public/public_spec.json`; any valid RDKit SMILES representation is accepted and canonicalized) and its **3 subcritical Organic Rankine Cycle (ORC) state variables** (`t_cond_K`, `t_evap_K`, `dt_superheat_K`) to **maximize net electrical power output $P_{\text{net}}$ (`kW`)** from a $175\,^\circ\text{C}$ ($C_p = 65\,\text{kW/K}$) waste-heat stream with a $125\,^\circ\text{C}$ minimum outlet temperature restriction, evaluated using **heterosegmented polar GC-PC-SAFT + Joback (`FeOs 0.8.0`)**.

## Hard Thermodynamic & Pinch Constraints
1. Heat-source pinch approaches: $T_{\text{hs,in}} - T_3 \ge 20\,\text{K}$, $T_{\text{hs,evap,pinch}} - T_{\text{evap,liq}} = 20\,\text{K}$, $T_{\text{hs,out}} - T_2 \ge 20\,\text{K}$, and fouling/acid-dewpoint guard $T_{\text{hs,out}} \ge 125.0\,^\circ\text{C}$;
2. Condenser pinch approach against cooling water ($25\,^\circ\text{C} \to 40\,^\circ\text{C}$): $T_{\text{cond}} - T_{\text{cool,pinch}} \ge 10\,\text{K}$;
3. Subcritical pressure envelope: $1.0\,\text{bar} \le p_{\text{cond}} < p_{\text{evap}} \le 50.0\,\text{bar}$ and $10^{-3} \le p / p_{\text{crit}} \le 0.80$;
4. Dry turbine exhaust: $T_4 \ge T_{\text{cond}}$.

## Submission Contract
Write `/workspace/candidate.json` with keys `"smiles"`, `"t_cond_K"`, `"t_evap_K"`, and `"dt_superheat_K"`.
