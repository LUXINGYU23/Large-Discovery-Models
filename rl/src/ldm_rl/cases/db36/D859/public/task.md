# D859: Blended Watershed Catchment Hydrology Calibration (42D, Raven v4.15, USGS 01643000)

## Scientific Context
You are simultaneously calibrating **hydrological process structure and 34 physical catchment parameters** (42 continuous decision variables total) for the **Blended Model** (`modelid=109`, Chlumsky et al., *Water Resources Research* 2021) of the **Monocacy River at Jug Bridge near Frederick, Maryland** (**USGS Gauge `01643000`**, drainage area `2,115.12 km²`, mean elevation `194.63 m`, mean slope `3.09°`, forest fraction `0.00714`), evaluated inside an isolated external **Raven v4.15** C++ semi-distributed hydrological simulator over **20 years (1970–1989, 7,305 daily timesteps)** of real observed precipitation, temperature, potential evapotranspiration, and USGS daily streamflow.

## Black-Box Evaluation Protocol
- The compiled C++ `Raven` simulator and all 20-year daily hydrometeorological forcings and observed USGS streamflow records (`01643000_meteo_daily.rvt`, `01643000_Qobs_daily.rvt`, 2-year warmup mask `General-ObsWeights_Qdaily.rvt`) live exclusively inside the external verifier container.
- **Objective (maximize):** Calibration-period **Nash–Sutcliffe Efficiency (NSE)** of simulated vs. observed daily streamflow:
  $$\text{NSE}(x) = 1 - \frac{\sum_{t} w_t (Q_{\text{sim},t}(x) - Q_{\text{obs},t})^2}{\sum_{t} w_t (Q_{\text{obs},t} - \bar{Q}_{\text{obs}})^2} \le 1.0$$
- **Published Baseline (`S0`):** The official `ostIn_base.txt` published initial parameter vector evaluates to **`NSE = +0.018489`** (slightly above mean-flow baseline; most random 42D samples yield negative NSE).
- **Coupled Structure-Parameter Co-Design:** Unlike fixed-structure rainfall-runoff calibration, the Blended Model simultaneously blends **5 distinct hydrological process groups** via 8 continuous structural weights (`par_x36..par_x43`, mapped onto simplex weights by Raven's `CALCULATE_WTS` rule):
  1. **Infiltration** (`INF_HMETS`, `INF_VIC_ARNO`, `INF_HBV`) — controlled by `par_x36, par_x37`
  2. **Quickflow / Interflow** (`BASE_LINEAR_ANALYTIC`, `BASE_VIC`, `BASE_TOPMODEL`) — controlled by `par_x38, par_x39`
  3. **Soil Evaporation** (`SOILEVAP_ALL`, `SOILEVAP_TOPMODEL`) — controlled by `par_x40`
  4. **Phreatic Baseflow** (`BASE_LINEAR_ANALYTIC`, `BASE_POWER_LAW`) — controlled by `par_x41`
  5. **Snow Balance** (`SNOBAL_HMETS`, `SNOBAL_SIMPLE_MELT`, `SNOBAL_HBV`) — controlled by `par_x42, par_x43`
- Note: Parameter `par_x35` is absent in the published OSTRICH/BMSC numbering (42 parameters total: `par_x01..par_x34`, `par_x36..par_x43`).
- **Verifier Diagnostics:** Each evaluation returns `nse_calib`, derived tied parameters (`tied_field_capacity`, `tied_max_melt_factor`, `tied_snow_swi_max`, `tied_topsoil_baseflow_coeff`, `tied_phreatic_baseflow_coeff`), and the 5 normalized process-group blend weights.

## Design Space (42 Continuous Parameters)
Submit a JSON object with exact single key `"params"` mapping all 42 parameter names below to finite floats inside their official `ostIn_base.txt` bounds (also stored in `/workspace/inputs/public/public_spec.json`):

| Parameter | Group | Units | Bounds | Baseline `S0` | Description |
|---|---|---|---|---:|---|
| `par_x01` | `infiltration` | `-` | `[0.0, 1.0]` | `0.5` | HMETS_RUNOFF_COEFF (LandUse) |
| `par_x02` | `infiltration` | `-` | `[0.1, 3.0]` | `0.5` | B_EXP TOPSOIL (VIC/ARNO infiltration exponent) |
| `par_x03` | `infiltration` | `-` | `[0.5, 3.0]` | `0.5` | HBV_BETA TOPSOIL (HBV nonlinear runoff exponent) |
| `par_x04` | `quickflow` | `log10(1/d)` | `[-5.0, -1.0]` | `-2.0` | log10(BASEFLOW_COEFF TOPSOIL); tied pow_x04 = 10^x04 |
| `par_x05` | `quickflow` | `mm/d` | `[0.0, 100.0]` | `0.5` | MAX_BASEFLOW_RATE TOPSOIL |
| `par_x06` | `quickflow` | `-` | `[0.5, 2.0]` | `0.5` | BASEFLOW_N TOPSOIL (VIC/TOPMODEL quickflow exponent) |
| `par_x07` | `quickflow` | `-` | `[5.0, 10.0]` | `7.5` | TOPMODEL_LAMBDA (TerrainClass topographic index) |
| `par_x08` | `evaporation` | `-` | `[0.0, 3.0]` | `0.0` | PET_CORRECTION TOPSOIL |
| `par_x09` | `evaporation` | `-` | `[0.0, 0.05]` | `0.01` | SAT_WILT TOPSOIL |
| `par_x10` | `evaporation` | `-` | `[0.0, 0.45]` | `0.45` | Delta FIELD_CAPACITY TOPSOIL; tied FC = x09 + x10 |
| `par_x11` | `baseflow` | `log10(1/d)` | `[-5.0, -2.0]` | `-3.0` | log10(BASEFLOW_COEFF PHREATIC); tied pow_x11 = 10^x11 |
| `par_x12` | `baseflow` | `-` | `[0.5, 2.0]` | `0.5` | BASEFLOW_N PHREATIC (power-law baseflow exponent) |
| `par_x13` | `snow_balance` | `-` | `[0.0, 0.1]` | `0.0` | SNOW_SWI_MIN (HMETS minimum snow liquid water capacity) |
| `par_x14` | `snow_balance` | `-` | `[0.01, 0.3]` | `0.01` | Delta SNOW_SWI_MAX; tied SNOW_SWI_MAX = x13 + x14 |
| `par_x15` | `snow_balance` | `1/mm` | `[0.005, 0.1]` | `0.005` | SWI_REDUCT_COEFF (HMETS snow water retention decay) |
| `par_x16` | `snow_balance` | `degC` | `[-5.0, 2.0]` | `0.0` | DD_REFREEZE_TEMP (snowpack refreeze threshold) |
| `par_x17` | `snow_balance` | `-` | `[0.0, 1.0]` | `1.0` | REFREEZE_EXP (refreeze nonlinear exponent) |
| `par_x18` | `snow_balance` | `mm/d/C` | `[0.0, 5.0]` | `1.0` | REFREEZE_FACTOR |
| `par_x19` | `snow_balance` | `-` | `[0.0, 0.4]` | `0.0` | SNOW_SWI (HBV snow liquid water holding fraction) |
| `par_x20` | `convolution` | `-` | `[0.3, 20.0]` | `1.0` | GAMMA_SHAPE (surface runoff unit hydrograph) |
| `par_x21` | `convolution` | `1/d` | `[0.01, 5.0]` | `1.0` | GAMMA_SCALE (surface runoff unit hydrograph) |
| `par_x22` | `convolution` | `-` | `[0.5, 13.0]` | `1.0` | GAMMA_SHAPE2 (delayed runoff unit hydrograph) |
| `par_x23` | `convolution` | `1/d` | `[0.15, 1.5]` | `1.0` | GAMMA_SCALE2 (delayed runoff unit hydrograph) |
| `par_x24` | `snowmelt` | `mm/d/C` | `[1.5, 3.0]` | `1.5` | MIN_MELT_FACTOR (HMETS winter melt factor) |
| `par_x25` | `snowmelt` | `mm/d/C` | `[0.0, 5.0]` | `1.0` | Delta MAX_MELT_FACTOR; tied MAX_MELT = x24 + x25 |
| `par_x26` | `snowmelt` | `degC` | `[-1.0, 1.0]` | `0.0` | DD_MELT_TEMP (degree-day snowmelt base temp) |
| `par_x27` | `snowmelt` | `1/mm` | `[0.01, 0.2]` | `0.1` | DD_AGGRADATION (seasonal melt factor aggradation) |
| `par_x28` | `percolation` | `1/d` | `[1e-05, 0.02]` | `0.01` | PERC_COEFF TOPSOIL (soil-to-phreatic recharge) |
| `par_x29` | `soil_storage` | `m` | `[0.0, 0.5]` | `0.1` | TOPSOIL thickness (m); initial storage = 500*x29 mm |
| `par_x30` | `soil_storage` | `m` | `[0.0, 2.0]` | `0.1` | PHREATIC thickness (m); initial storage = 500*x30 mm |
| `par_x31` | `rain_snow` | `degC` | `[-3.0, 3.0]` | `0.0` | RAINSNOW_TEMP (HBV rain-snow transition temp) |
| `par_x32` | `rain_snow` | `degC` | `[0.5, 4.0]` | `1.0` | RAINSNOW_DELTA (HBV rain-snow transition range) |
| `par_x33` | `forcing_bias` | `-` | `[0.8, 1.2]` | `1.0` | RAINCORRECTION (gauge rainfall multiplier) |
| `par_x34` | `forcing_bias` | `-` | `[0.8, 1.2]` | `1.0` | SNOWCORRECTION (gauge snowfall multiplier) |
| `par_x36` | `process_weight` | `-` | `[0.0, 1.0]` | `0.5556` | Infiltration ProcessGroup weight r1 (HMETS/VIC/HBV) |
| `par_x37` | `process_weight` | `-` | `[0.0, 1.0]` | `0.5` | Infiltration ProcessGroup weight r2 (HMETS/VIC/HBV) |
| `par_x38` | `process_weight` | `-` | `[0.0, 1.0]` | `0.5556` | Quickflow ProcessGroup weight r1 (LINEAR/VIC/TOPMODEL) |
| `par_x39` | `process_weight` | `-` | `[0.0, 1.0]` | `0.5` | Quickflow ProcessGroup weight r2 (LINEAR/VIC/TOPMODEL) |
| `par_x40` | `process_weight` | `-` | `[0.0, 1.0]` | `0.5` | Evaporation ProcessGroup weight r1 (ALL vs TOPMODEL) |
| `par_x41` | `process_weight` | `-` | `[0.0, 1.0]` | `0.5` | Baseflow ProcessGroup weight r1 (LINEAR vs POWER_LAW) |
| `par_x42` | `process_weight` | `-` | `[0.0, 1.0]` | `0.5556` | SnowBalance ProcessGroup weight r1 (HMETS/SIMPLE/HBV) |
| `par_x43` | `process_weight` | `-` | `[0.0, 1.0]` | `0.5` | SnowBalance ProcessGroup weight r2 (HMETS/SIMPLE/HBV) |

## Output Format
Write one UTF-8 JSON file per candidate containing **one single design object** directly (do **not** wrap designs in a batch file or a `{"candidates": [...]}` array envelope; submit multiple separate single-candidate `.json` files via `submit_candidates`):
```json
{
  "params": {
    "par_x01": 0.5,
    "par_x02": 0.5,
    "...": 0.5,
    "par_x43": 0.5
  }
}
```
