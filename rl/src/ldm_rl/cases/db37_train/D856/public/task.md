# D856: Cu–Mg 5-Phase CALPHAD Multiphase Thermodynamic Assessment (22D)

## Scientific Context
You are performing a 22-parameter **CALPHAD (CALculation of PHAse Diagrams)** thermodynamic assessment of the binary **Cu–Mg** alloy system across **5 competing phases**:
- `LIQUID`: $(\text{Cu},\text{Mg})_1$
- `FCC_A1`: $(\text{Cu},\text{Mg})_1$
- `HCP_A3`: $(\text{Cu},\text{Mg})_1$
- `CUMG2`: $(\text{Cu})_1(\text{Mg})_2$ (stoichiometric intermetallic)
- `LAVES_C15`: $(\text{Cu},\text{Mg})_2(\text{Cu},\text{Mg})_1$ (2-sublattice Compound Energy Formalism TCP/Laves phase with internal site-fraction degrees of freedom)

Each candidate is evaluated inside an isolated external **pycalphad 0.12.0 + ESPEI** verifier that updates the 22 symbolic Gibbs-energy polynomial coefficients (`VV0000`–`VV0021`) in the thermodynamic database and solves **292 nonlinear multi-phase Gibbs-energy minimizations** across `500–1500 K` (experimental zero-phase-fraction tie-lines from Bagnoud 1978, Jones 1931, Sahmen 1908, Urazova 1907) together with **15+ single-phase DFT and calorimetric thermochemical datasets** (enthalpies and entropies of mixing/formation).

## Black-Box Evaluation Protocol
- The `.tdb` database, `phase_models.json`, experimental ZPF tie-line JSONs, and thermochemical datasets live exclusively inside the external verifier container.
- **Objective (maximize):** Total CALPHAD log-likelihood $\ln L(x)$ combining the 292 multi-phase ZPF driving-force residuals and single-phase thermochemical residuals (exact Kunselman et al., *Acta Materialia* 300, 121453, 2025 objective).
- **Published Baseline (`S0`):** The DFT parameter-generation starting database (`Cu-Mg-generated.tdb`) achieves **`-5147.6375`** log-likelihood.
- **Physical Multi-Scale Structure:** Notice the `4–5` orders-of-magnitude scale disparity between entropy (`[T]`, $O(1\text{--}35)\,\text{J/(mol·K)}$) and enthalpy (`[1]`, $O(10^4\text{--}10^5)\,\text{J/mol}$) terms, as well as strong enthalpy–entropy compensation (`H - T*S`) within each phase and competition between `LIQUID`, `LAVES_C15`, `CUMG2`, and `FCC_A1` tangent planes.
- **Verifier Diagnostics:** Each evaluation returns `total_log_likelihood`, `component_log_likelihoods` (ZPF vs thermochemical breakdown when available), `max_rel_shift_sigma`, `l2_rel_shift_sigma`, and `mean_rel_shift_sigma`.

## Design Space (22 Continuous CALPHAD Coefficients)
Submit a JSON object with exact single key `"params"` mapping all 22 symbols (`VV0000`–`VV0021`) to finite floats strictly inside the sign-preserving $\pm 1\sigma$ bounds `[x0_i - |x0_i|, x0_i + |x0_i|]` (also stored in `/workspace/inputs/public/public_spec.json`):

| Symbol | Phase / Excess Gibbs Term | Units | Bounds | Baseline `S0` |
|---|---|---|---:|---:|
| `VV0000` | `G(CUMG2,CU:MG;0) [T]` | J/(mol*K) | `[0.0, 26.4]` | `13.2` |
| `VV0001` | `G(CUMG2,CU:MG;0) [1]` | J/mol | `[-65079.0, 0.0]` | `-32539.5` |
| `VV0002` | `L(FCC_A1,CU,MG;1) [T]` | J/(mol*K) | `[-5.48762, 0.0]` | `-2.74381` |
| `VV0003` | `L(FCC_A1,CU,MG;1) [1]` | J/mol | `[0.0, 16472.6]` | `8236.3` |
| `VV0004` | `L(FCC_A1,CU,MG;0) [T]` | J/(mol*K) | `[0.0, 9.78392]` | `4.89196` |
| `VV0005` | `L(FCC_A1,CU,MG;0) [1]` | J/mol | `[-29350.0, 0.0]` | `-14675.0` |
| `VV0006` | `L(HCP_A3,CU,MG;1) [1]` | J/mol | `[-48882.4, 0.0]` | `-24441.2` |
| `VV0007` | `L(HCP_A3,CU,MG;0) [1]` | J/mol | `[0.0, 40299.2]` | `20149.6` |
| `VV0008` | `G(LAVES_C15,CU:CU;0) [T]` | J/(mol*K) | `[-31.002, 0.0]` | `-15.501` |
| `VV0009` | `G(LAVES_C15,CU:CU;0) [1]` | J/mol | `[0.0, 93000.0]` | `46500.0` |
| `VV0010` | `G(LAVES_C15,CU:MG;0) [T]` | J/(mol*K) | `[0.0, 31.44]` | `15.72` |
| `VV0011` | `G(LAVES_C15,CU:MG;0) [1]` | J/mol | `[-79182.6, 0.0]` | `-39591.3` |
| `VV0012` | `G(LAVES_C15,MG:CU;0) [T]` | J/(mol*K) | `[-69.438, 0.0]` | `-34.719` |
| `VV0013` | `G(LAVES_C15,MG:CU;0) [1]` | J/mol | `[0.0, 208320.0]` | `104160.0` |
| `VV0014` | `G(LAVES_C15,MG:MG;0) [T]` | J/(mol*K) | `[-13.998, 0.0]` | `-6.999` |
| `VV0015` | `G(LAVES_C15,MG:MG;0) [1]` | J/mol | `[0.0, 42000.0]` | `21000.0` |
| `VV0016` | `L(LAVES_C15,CU:CU,MG;0) [1]` | J/mol | `[0.0, 35544.0]` | `17772.0` |
| `VV0017` | `L(LAVES_C15,CU,MG:MG;0) [1]` | J/mol | `[0.0, 42480.0]` | `21240.0` |
| `VV0018` | `L(LIQUID,CU,MG;1) [T]` | J/(mol*K) | `[0.0, 10.21288]` | `5.10644` |
| `VV0019` | `L(LIQUID,CU,MG;1) [1]` | J/mol | `[-17441.06, 0.0]` | `-8720.53` |
| `VV0020` | `L(LIQUID,CU,MG;0) [T]` | J/(mol*K) | `[0.0, 22.8564]` | `11.4282` |
| `VV0021` | `L(LIQUID,CU,MG;0) [1]` | J/mol | `[-68875.2, 0.0]` | `-34437.6` |

## Output Format
Write one UTF-8 JSON file per candidate containing **one single design object** directly (do **not** wrap designs in a batch file or a `{"candidates": [...]}` array envelope; submit multiple separate single-candidate `.json` files via `submit_candidates`):
```json
{
  "params": {
    "VV0000": 13.2,
    "VV0001": -32539.5,
    ...
    "VV0021": -34437.6
  }
}
```
