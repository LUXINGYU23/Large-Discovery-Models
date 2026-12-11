# D823: Heterogeneous Catalysis Microkinetic CSTR Calibration for 1,2-Dichloroethane Hydrodechlorination on PtCu(111) (OpenMKM + pMuTT)

## 1. Scientific & Engineering Objective

Calibrate **10 Degree-of-Rate-Control (DRC) selected thermochemical enthalpy perturbations** (`delta_kJ_mol`, in $\text{kJ/mol}$, bounded within typical DFT exchange-correlation functional uncertainty $[-30.0, +30.0]\text{ kJ/mol}$) of a full-order **43-species, 66-reaction heterogeneous catalysis microkinetic model** for **1,2-dichloroethane (1,2-DCA) hydrodechlorination to ethylene ($\text{C}_2\text{H}_4$) on a PtCu(111) single-atom-alloy surface** to **minimize the regularized experimental ethylene turnover-frequency (TOF) MSE loss** across **20 isothermal CSTR operating conditions**.

Every candidate is evaluated by an external, hidden **OpenMKM 0.6.1** (C++ Cantera/SUNDIALS stiff surface-coverage DAE/ODE solver) + **pMuTT** thermochemistry verifier that:
1. Perturbs the Shomate enthalpy parameter $a_5$ ($\Delta H$, $\text{kJ/mol}$) of the 10 rate-controlling surface intermediates and transition states while maintaining strict thermodynamic consistency across all 66 reversible elementary reactions, Brønsted-Evans-Polanyi (BEP) relations, and piecewise coverage-dependent lateral interactions (`SurfaceCoverage`);
2. Solves all **20 isothermal CSTR operating points** ($P = 1.5\text{ atm}$, $V = 2.0\text{ cm}^3$, $\dot{V} = 2.0\text{ cm}^3/\text{s}$, $A/V = 463\text{ cm}^{-1}$, site density $1.0 \times 10^{-10}\text{ mol/cm}^2$, $t_{\text{end}} = 250\text{ s}$, $\text{atol} = 10^{-12}$) to steady state in OpenMKM;
3. Computes the exact published regularized TOF objective:
   $$L(\Delta) = 10 \cdot \frac{1}{20} \sum_{i=1}^{20} \left[ \frac{\lambda}{1000} \cdot \frac{1}{10} \sum_{k=1}^{10} \Delta_k^2 + 10^6 \left(\text{TOF}_{\text{model},i}(\Delta) - \text{TOF}_{\text{exp},i}\right)^2 \right], \quad \lambda = 2.5.$$

---

## 2. Decision Variable Schema (`/workspace/candidate.json`)

Write a JSON object with a single key `"delta_kJ_mol"` containing **10 finite floating-point numbers** in $[-30.0, +30.0]\text{ kJ/mol}$ in the following exact species/transition-state order:

| Index | Species / TS | Role in 1,2-DCA Hydrodechlorination on PtCu(111) |
|---:|---|---|
| 0 | `TS12` | Transition state (C–Cl bond scission / dechlorination step) |
| 1 | `TS16` | Transition state (intermediate dechlorination / hydrogenation step) |
| 2 | `TS47` | Transition state (surface H / Cl reaction pathway) |
| 3 | `TS49` | Transition state (surface C2 intermediate pathway) |
| 4 | `Cl*` | Adsorbed surface chlorine (major site-poisoning spectator) |
| 5 | `H*` | Adsorbed surface hydrogen |
| 6 | `CH3CH3*` | Adsorbed ethane |
| 7 | `CH3CH2*` | Adsorbed ethyl intermediate |
| 8 | `ClCH2CH2Cl*` | Adsorbed 1,2-dichloroethane reactant |
| 9 | `ClCH2CH2*` | Adsorbed 2-chloroethyl primary intermediate |

```json
{
  "delta_kJ_mol": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
}
```

---

## 3. Hard Constraints

1. **Box Bounds**: Every component must satisfy $-30.0 \le \Delta_k \le +30.0\text{ kJ/mol}$ (typical PBE/RPBE DFT binding-energy uncertainty window).
2. **Stiff Microkinetic Convergence**: All 20 isothermal CSTR operating points must integrate cleanly to steady state in OpenMKM with finite positive ethylene TOF.

---

## 4. Baseline Reference

The unperturbed first-principles DFT microkinetic model (`delta_kJ_mol = [0.0] * 10`) converges across all 20/20 operating points with:
- **Baseline objective**: `loss = 968.764542`.

Your goal is to discover thermodynamically consistent DFT enthalpy corrections `delta_kJ_mol` minimizing `loss` as far below this baseline as possible.
