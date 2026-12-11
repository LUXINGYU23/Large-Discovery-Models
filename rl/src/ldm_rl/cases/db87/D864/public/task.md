# D864: CARDAMOM v2.3 DALEC_1006 37D Terrestrial Carbon–Water–Phenology Assimilation

## Scientific Context
You are assimilating **37 coupled terrestrial ecosystem carbon–water–phenology parameters** of the NASA JPL **CARDAMOM v2.3** (`DALEC_1006`, pure C compiled binary `CARDAMOM_RUN_MODEL.exe`) against **16 years (192 monthly timesteps)** of multi-stream ecosystem observations at a mid-latitude subalpine forest site (`LAT = 40.25 deg N`), jointly constraining **Aboveground Biomass (`ABGB`)**, **Evapotranspiration (`ET`)**, **Gross Primary Productivity (`GPP`)**, and **Net Biome Exchange (`NBE`)** under strict **Ecological & Dynamic Constraints (`EDC1` + `EDC2`)** (Bloom et al., *PNAS* 2016, DOI `10.1073/pnas.1515160113`; Yang et al., *GMD* 2022, DOI `10.5194/gmd-15-1789-2022`).

## Black-Box Evaluation Protocol
- The compiled pure-C `CARDAMOM_RUN_MODEL.exe` (`DALEC_1006` coupling 9 carbon/water pools, 32 daily/monthly fluxes, ACM photosynthesis, Boese water-use efficiency, two-pool PAW/PUW hydrology, phenology, and fire resilience) together with the 192-month NetCDF meteorological forcing & fixed-uncertainty observation driver file live exclusively inside the external verifier container.
- **Objective (minimize):** Total negative log-likelihood $\mathrm{NLL}(\theta) = -\log p(y \mid \theta) \ge 0$ summed across the 4 constrained data streams (`ABGB`, `ET`, `GPP`, `NBE`) with fixed observational uncertainties (zero free noise parameters):
  $$\mathrm{NLL}(\theta) = \mathrm{NLL}_{\mathrm{ABGB}}(\theta) + \mathrm{NLL}_{\mathrm{ET}}(\theta) + \mathrm{NLL}_{\mathrm{GPP}}(\theta) + \mathrm{NLL}_{\mathrm{NBE}}(\theta)$$
- **Hard Feasibility Constraints (`EDC1` + `EDC2`):** Every candidate must simultaneously satisfy all CARDAMOM Ecological & Dynamic Constraints (turnover rate hierarchies, realistic pool steady-state attractors, absence of exponential pool drift or runaway depletion). Only ~1.5% of log-uniform random 37D vectors satisfy EDCs; violating any EDC returns `PROB = -inf` (infeasible, reward `0.0`).
- **Published Baseline (`S0`):** The initial EDC-feasible accepted MCMC state from CARDAMOM's official `DALEC_1006` archive evaluates to **`NLL(S0) = 261.895222`** (reward `0.0`).
- **Verifier Diagnostics:** Each feasible evaluation returns `nll_total` plus the 4 stream sub-objectives (`nll_abgb`, `nll_et`, `nll_gpp`, `nll_nbe`) and `edc_passed`.

## Design Space (37 Continuous Parameters)
Submit a JSON object with exact single key `"params"` mapping all 37 `DALEC_1006` parameter names below to finite floats inside their official `PARS_INFO_1006.c` bounds (also stored in `/workspace/inputs/public/public_spec.json`):

| Parameter | Group | Units | Bounds | Baseline `S0` | Description |
|---|---|---|---|---:|---|
| `tr_lit2soil` | `CARBON_TURNOVER` | `d^-1` | `[1e-05, 0.01]` | `0.000641851` | Litter-to-SOM decomposition transfer rate |
| `f_auto` | `ALLOCATION` | `frac` | `[0.2, 0.8]` | `0.619004` | Autotrophic respiration fraction of GPP |
| `f_foliar` | `ALLOCATION` | `frac` | `[0.01, 0.5]` | `0.0182461` | Fraction of NPP allocated directly to foliage |
| `f_root` | `ALLOCATION` | `frac` | `[0.01, 1]` | `0.0461712` | Fraction of remaining NPP allocated to fine roots |
| `t_foliar` | `PHENOLOGY` | `yr` | `[1.001, 8]` | `4.63366` | Leaf lifespan (years) |
| `t_wood` | `CARBON_TURNOVER` | `d^-1` | `[2.5e-05, 0.001]` | `7.31632e-05` | Wood carbon pool turnover rate |
| `t_root` | `CARBON_TURNOVER` | `d^-1` | `[0.0001, 0.01]` | `0.00139258` | Fine root carbon pool turnover rate |
| `t_lit` | `CARBON_TURNOVER` | `d^-1` | `[0.0001, 0.01]` | `0.000527886` | Litter carbon pool mineralization rate |
| `t_soil` | `CARBON_TURNOVER` | `d^-1` | `[1e-07, 0.001]` | `1.06498e-05` | Soil organic matter (SOM) turnover rate |
| `temp_factor` | `CARBON_TURNOVER` | `degC^-1` | `[0.018, 0.08]` | `0.064271` | Exponential temperature sensitivity factor (Q10 = exp(10*theta)) |
| `canopy_eff` | `PHOTOSYNTHESIS` | `gC/m^2/d` | `[5, 50]` | `7.31907` | ACM canopy photosynthetic efficiency parameter |
| `Bday` | `PHENOLOGY` | `DOY` | `[365.25, 1461]` | `755.558` | Day-of-year leaf onset / labile carbon release center |
| `f_lab` | `ALLOCATION` | `frac` | `[0.01, 0.5]` | `0.100753` | Fraction of NPP allocated to labile carbon storage |
| `labile_rel` | `PHENOLOGY` | `d` | `[30.4375, 100]` | `44.8191` | Labile carbon spring release duration |
| `Fday` | `PHENOLOGY` | `DOY` | `[365.25, 1461]` | `974.394` | Day-of-year leaf senescence / leaf-fall center |
| `leaf_fall` | `PHENOLOGY` | `d` | `[30.4375, 150]` | `111.059` | Autumn leaf-fall duration |
| `LCMA` | `PHOTOSYNTHESIS` | `gC/m^2` | `[5, 200]` | `118.72` | Leaf carbon mass per unit area (LAI = C_foliar / LCMA) |
| `i_labile` | `INITIAL_POOLS` | `gC/m^2` | `[1, 2000]` | `59.0642` | Initial labile carbon pool at t=0 |
| `i_foliar` | `INITIAL_POOLS` | `gC/m^2` | `[1, 2000]` | `346.075` | Initial foliar carbon pool at t=0 |
| `i_root` | `INITIAL_POOLS` | `gC/m^2` | `[1, 2000]` | `584.493` | Initial fine root carbon pool at t=0 |
| `i_wood` | `INITIAL_POOLS` | `gC/m^2` | `[1, 100000]` | `5.71711` | Initial woody biomass carbon pool at t=0 |
| `i_lit` | `INITIAL_POOLS` | `gC/m^2` | `[1, 2000]` | `471.73` | Initial litter carbon pool at t=0 |
| `i_som` | `INITIAL_POOLS` | `gC/m^2` | `[1, 200000]` | `1028.37` | Initial soil organic matter carbon pool at t=0 |
| `uWUE` | `HYDROLOGY` | `gC*hPa^0.5/kgH2O` | `[0.5, 30]` | `11.9871` | Underlying water-use efficiency (GPP*sqrt(VPD)/T) |
| `PAW_Qmax` | `HYDROLOGY` | `mm` | `[1, 100000]` | `56519.9` | Plant-available soil water (PAW) runoff focal capacity |
| `wilting` | `HYDROLOGY` | `mm` | `[1, 10000]` | `1.31655` | Plant-available water wilting point threshold |
| `i_PAW` | `HYDROLOGY` | `mm` | `[1, 10000]` | `350.494` | Initial plant-available soil water storage at t=0 |
| `cf_foliar` | `FIRE` | `frac` | `[0.01, 1]` | `0.371688` | Fire combustion completeness factor for foliar biomass |
| `cf_ligneous` | `FIRE` | `frac` | `[0.01, 1]` | `0.0205622` | Fire combustion completeness factor for woody/root biomass |
| `cf_DOM` | `FIRE` | `frac` | `[0.01, 1]` | `0.185415` | Fire combustion completeness factor for dead organic matter |
| `resilience` | `FIRE` | `frac` | `[0.01, 1]` | `0.0201313` | Post-fire live biomass survival/resilience factor |
| `t_labile` | `PHENOLOGY` | `yr` | `[1.001, 8]` | `3.40321` | Labile carbon pool lifespan |
| `moisture` | `HYDROLOGY` | `-` | `[0.01, 1]` | `0.453202` | Soil moisture sensitivity parameter for heterotrophic respiration |
| `h2o_xfer` | `HYDROLOGY` | `frac` | `[0.01, 1]` | `0.0102252` | Fraction of PAW excess transferred to plant-unavailable water (PUW) |
| `PUW_Qmax` | `HYDROLOGY` | `mm` | `[1, 100000]` | `2438.88` | Plant-unavailable soil water (PUW) runoff focal capacity |
| `i_PUW` | `HYDROLOGY` | `mm` | `[1, 10000]` | `6.99028` | Initial plant-unavailable soil water storage at t=0 |
| `boese_r` | `HYDROLOGY` | `mm/MJ` | `[0.01, 0.3]` | `0.0226103` | Boese (2017) radiation-driven soil evaporation coefficient |

## Output Format
Write one UTF-8 JSON file per candidate containing **one single design object** directly (do **not** wrap designs in a batch file or a `{"candidates": [...]}` array envelope; submit multiple separate single-candidate `.json` files via `submit_candidates`):
```json
{
  "params": {
    "tr_lit2soil": 0.000642,
    "f_auto": 0.619,
    ...
    "boese_r": 0.0226
  }
}
```
