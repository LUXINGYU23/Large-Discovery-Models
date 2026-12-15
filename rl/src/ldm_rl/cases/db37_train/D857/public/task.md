# D857: Planck 2018 Full-Likelihood 27D Cosmological & Foreground Global MAP

## Scientific Context
You are performing a full 27-parameter **Maximum A Posteriori (MAP)** inference against the real ESA **Planck 2018 (PR3)** satellite Cosmic Microwave Background (CMB) temperature, polarization, and gravitational-lensing angular power spectra (`base_plikHM_TTTEEE_lowl_lowE_lensing`, multipoles $\ell = 2\text{--}2508$), evaluated inside an isolated external **CAMB 2.0.5** (compiled Fortran Einstein–Boltzmann perturbation solver with RECFAST recombination and `mead2016` nonlinear lensing) + **Cobaya 3.6.2** + **clipy** verifier.

## Black-Box Evaluation Protocol
- The CAMB Boltzmann solver and all four official ESA Planck `.clik` likelihoods (`Commander` low-$\ell$ TT, `SimAll` low-$\ell$ EE, `Plik` high-$\ell$ TT/TE/EE, and `SMICA` CMB lensing) live exclusively inside the external verifier container.
- Fixed flat $\Lambda$CDM baseline settings: $\Omega_k = 0$, $w = -1$, $N_{\text{eff}} = 3.046$, 1 massive neutrino with $\sum m_\nu = 0.06\,\text{eV}$, $H_0 \in [40, 100]\,\text{km/s/Mpc}$ (parameters yielding unphysical $H_0$ outside `[40, 100]` are invalid).
- **Objective (minimize):** Total negative twice log-posterior $\chi^2_{\text{total}}(x) = -2\ln\mathcal{P}(x)$:
  $$\chi^2_{\text{total}}(x) = \chi^2_{\text{plik\_TTTEEE}}(x) + \chi^2_{\text{lowl\_TT}}(x) + \chi^2_{\text{lowl\_EE}}(x) + \chi^2_{\text{lensing}}(x) + \chi^2_{\text{prior}}(x)$$
  where $\chi^2_{\text{prior}}(x)$ is the sum of the 13 Gaussian calibration/galactic-dust priors plus the joint SZ prior $(( \text{ksz\_norm} + 1.6\,\text{A\_sz} - 9.5 ) / 3.0)^2$.
- **Published Baseline (`S0`):** The official Planck 2018 `.inputparams` nominal starting center evaluates to **`4646.5305`** (`chi2_highl_plik_TTTEEE = 4171.93`, `chi2_lowl_EE = 398.31`, `chi2_lensing = 44.83`, `chi2_lowl_TT = 29.42`, `chi2_prior = 2.04`).
- **Coupled 27D Structure:** Beyond the 6 base $\Lambda$CDM parameters, achieving the true global MAP requires jointly optimizing 21 strongly correlated multifrequency extragalactic foreground (`A_cib_217`, `xi_sz_cib`, `A_sz`, `ksz_norm`, `ps_A_*`), Galactic dust (`gal545_A_*`, `galf_TE_A_*`), and inter-frequency calibration (`A_planck`, `calib_100T`, `calib_217T`) parameters against the high-$\ell$ TT/TE/EE covariance matrix.
- **Verifier Diagnostics:** Each evaluation returns `chi2_total`, `chi2_data`, `chi2_prior`, `chi2_lowl_TT`, `chi2_lowl_EE`, `chi2_highl_plik_TTTEEE`, and `chi2_lensing`.

## Design Space (27 Continuous Parameters)
Submit a JSON object with exact single key `"params"` mapping all 27 parameter names below to finite floats inside their official Planck bounds (also stored in `/workspace/inputs/public/public_spec.json`):

| Parameter | Group | Bounds | Prior | Baseline `S0` |
|---|---|---|---|---:|
| `omegabh2` | `cosmology` | `[0.005, 0.1]` | flat | `0.0221` |
| `omegach2` | `cosmology` | `[0.001, 0.99]` | flat | `0.12` |
| `theta_MC_100` | `cosmology` | `[0.5, 10.0]` | flat | `1.0411` |
| `tau` | `cosmology` | `[0.01, 0.8]` | flat | `0.06` |
| `logA` | `cosmology` | `[1.61, 3.91]` | flat | `3.1` |
| `ns` | `cosmology` | `[0.8, 1.2]` | flat | `0.96` |
| `A_planck` | `calibration` | `[0.9, 1.1]` | N(1.0, 0.0025) | `1.0` |
| `calib_100T` | `calibration` | `[0.0, 3.0]` | N(1.0002, 0.0007) | `1.0002` |
| `calib_217T` | `calibration` | `[0.0, 3.0]` | N(0.99805, 0.00065) | `0.99805` |
| `A_cib_217` | `foreground_TT` | `[0.0, 200.0]` | flat | `67.0` |
| `xi_sz_cib` | `foreground_TT` | `[0.0, 1.0]` | flat | `0.0` |
| `A_sz` | `foreground_TT` | `[0.0, 10.0]` | joint SZ: ksz_norm + 1.6*A_sz ~ N(9.5, 3.0) | `7.0` |
| `ksz_norm` | `foreground_TT` | `[0.0, 10.0]` | joint SZ: ksz_norm + 1.6*A_sz ~ N(9.5, 3.0) | `0.0` |
| `ps_A_100_100` | `foreground_TT` | `[0.0, 400.0]` | flat | `257.0` |
| `ps_A_143_143` | `foreground_TT` | `[0.0, 400.0]` | flat | `47.0` |
| `ps_A_143_217` | `foreground_TT` | `[0.0, 400.0]` | flat | `40.0` |
| `ps_A_217_217` | `foreground_TT` | `[0.0, 400.0]` | flat | `104.0` |
| `gal545_A_100` | `foreground_dust_TT` | `[0.0, 50.0]` | N(8.6, 2.0) | `7.0` |
| `gal545_A_143` | `foreground_dust_TT` | `[0.0, 50.0]` | N(10.6, 2.0) | `9.0` |
| `gal545_A_143_217` | `foreground_dust_TT` | `[0.0, 100.0]` | N(23.5, 8.5) | `21.0` |
| `gal545_A_217` | `foreground_dust_TT` | `[0.0, 400.0]` | N(91.9, 20.0) | `80.0` |
| `galf_TE_A_100` | `foreground_dust_TE` | `[0.0, 10.0]` | N(0.130, 0.042) | `0.13` |
| `galf_TE_A_100_143` | `foreground_dust_TE` | `[0.0, 10.0]` | N(0.130, 0.036) | `0.13` |
| `galf_TE_A_100_217` | `foreground_dust_TE` | `[0.0, 10.0]` | N(0.46, 0.09) | `0.46` |
| `galf_TE_A_143` | `foreground_dust_TE` | `[0.0, 10.0]` | N(0.207, 0.072) | `0.207` |
| `galf_TE_A_143_217` | `foreground_dust_TE` | `[0.0, 10.0]` | N(0.69, 0.09) | `0.69` |
| `galf_TE_A_217` | `foreground_dust_TE` | `[0.0, 10.0]` | N(1.938, 0.54) | `1.938` |

## Output Format
Write one UTF-8 JSON file per candidate containing **one single design object** directly (do **not** wrap designs in a batch file or a `{"candidates": [...]}` array envelope; submit multiple separate single-candidate `.json` files via `submit_candidates`):
```json
{
  "params": {
    "omegabh2": 0.0221,
    "omegach2": 0.12,
    ...
    "galf_TE_A_217": 1.938
  }
}
```
