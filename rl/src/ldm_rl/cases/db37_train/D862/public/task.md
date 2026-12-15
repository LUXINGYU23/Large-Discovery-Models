# D862: WASP-43b JWST/MIRI 4-Phase Exoplanet Atmospheric 2D Radiative Transfer Retrieval (16D)

## Scientific Context
You are performing a **16-parameter simultaneous 4-phase 2D atmospheric retrieval** of the tidally locked hot Jupiter **WASP-43b** against **44 real James Webb Space Telescope (JWST) MIRI/LRS thermal emission measurements** spanning 4 orbital phases (`0.00` nightside, `0.25` evening terminator, `0.50` dayside eclipse, `0.75` morning terminator) across eleven `0.5 um` spectral bins (`5.25–10.25 um`, excluding the `10.6–11.8 um` MIRI shadowed region; Bell et al., *Nature Astronomy* 2024, DOI `10.1038/s41550-024-02230-x`; Yang et al., *MNRAS* 2024, DOI `10.1093/mnras/stae1427`).

## Black-Box Evaluation Protocol
- The Numba-compiled **NEMESISPY** 2D correlated-$k$ disc-integrated radiative transfer forward model (5-point Gauss-Lobatto zenith quadrature, 40 atmospheric pressure layers from `20 bar` to `1e-3 bar`, ExoMol/HITEMP correlated-$k$ opacity tables for `H2O`, `CO2`, `CO`, `CH4`, `NH3`, `H2-H2`/`H2-He` collision-induced absorption, and PHOENIX 4300 K stellar spectrum) together with all 44 JWST/MIRI observed `Fp/Fs` flux ratios and fixed uncertainties live exclusively inside the external verifier container.
- **Objective (minimize):** Total 4-phase chi-squared $\chi^2_{44}(\theta) \ge 0$ with fixed Bell et al. (2024) measurement uncertainties (`b = 1.0`, zero free error-inflation parameters):
  $$\chi^2_{44}(\theta) = \sum_{p \in \{0, 0.25, 0.5, 0.75\}} \sum_{j=1}^{11} \left(\frac{F_{p,j}^{\text{sim}}(\theta) - F_{p,j}^{\text{obs}}}{\sigma_{p,j}}\right)^2$$
- **Published Baseline (`S0`):** A symmetric (`delta = 0 deg`, `epsilon = 1.0`, `n = 1.0`) Guillot radiative-equilibrium solar-metallicity atmospheric prior evaluates to **`chi2_44(S0) = 7275.942131`** (reward `0.0`).
- **Verifier Diagnostics:** Each evaluation returns `chi2_total_44`, `reduced_chi2_44`, and the 4 phase-resolved sub-objectives (`chi2_phase_0.00`, `chi2_phase_0.25`, `chi2_phase_0.50`, `chi2_phase_0.75`).

## Design Space (16 Continuous 2D Thermal-Map & Chemical Parameters)
Submit a JSON object with exact single key `"params"` mapping all 16 parameter names below to finite floats within their Table 1 prior bounds (also stored in `/workspace/inputs/public/public_spec.json`):

| Parameter | Group | Units | Bounds | Baseline `S0` | Description |
|---|---|---|---|---:|---|
| `delta` | `THERMAL_MAP` | `deg` | `[-45, 45]` | `0` | Dayside longitudinal hotspot offset (positive = eastward) |
| `epsilon` | `THERMAL_MAP` | `-` | `[0.5, 1.2]` | `1` | Dayside longitudinal width scaling factor |
| `n` | `THERMAL_MAP` | `-` | `[0, 2]` | `1` | Dayside longitudinal cosine power-law exponent |
| `log_kappa_day` | `TP_DAY` | `log10(m^2/kg)` | `[-4, 2]` | `-2` | Log10 mean thermal infrared opacity (dayside) |
| `log_gamma_day` | `TP_DAY` | `log10(-)` | `[-4, 1]` | `-0.5` | Log10 visible-to-infrared opacity ratio (dayside) |
| `log_f_day` | `TP_DAY` | `log10(-)` | `[-4, 1]` | `-0.301` | Log10 radiative heat redistribution factor (dayside) |
| `T_int_day` | `TP_DAY` | `K` | `[100, 1000]` | `200` | Internal heat flux temperature (dayside) |
| `log_kappa_night` | `TP_NIGHT` | `log10(m^2/kg)` | `[-4, 2]` | `-2` | Log10 mean thermal infrared opacity (nightside) |
| `log_gamma_night` | `TP_NIGHT` | `log10(-)` | `[-4, 1]` | `-0.5` | Log10 visible-to-infrared opacity ratio (nightside) |
| `log_f_night` | `TP_NIGHT` | `log10(-)` | `[-4, 1]` | `-1` | Log10 radiative heat redistribution factor (nightside) |
| `T_int_night` | `TP_NIGHT` | `K` | `[100, 1000]` | `200` | Internal heat flux temperature (nightside) |
| `log_vmr_H2O` | `CHEMISTRY` | `log10(VMR)` | `[-10, -2]` | `-3.3` | Log10 volume mixing ratio of H2O |
| `log_vmr_CO2` | `CHEMISTRY` | `log10(VMR)` | `[-10, -2]` | `-6` | Log10 volume mixing ratio of CO2 |
| `log_vmr_CO` | `CHEMISTRY` | `log10(VMR)` | `[-10, -2]` | `-3.3` | Log10 volume mixing ratio of CO |
| `log_vmr_CH4` | `CHEMISTRY` | `log10(VMR)` | `[-10, -2]` | `-6` | Log10 volume mixing ratio of CH4 |
| `log_vmr_NH3` | `CHEMISTRY` | `log10(VMR)` | `[-10, -2]` | `-6` | Log10 volume mixing ratio of NH3 |

## Output Format
Write one UTF-8 JSON file per candidate containing **one single design object** directly (do **not** wrap designs in a batch file or a `{"candidates": [...]}` array envelope; submit multiple separate single-candidate `.json` files via `submit_candidates`):
```json
{
  "params": {
    "delta": 0.0,
    "epsilon": 1.0,
    ...
    "log_vmr_NH3": -6.0
  }
}
```
