# D866: DSSAT-CERES-Wheat 32D Ecotype Calibration on CIMMYT Multi-Genotype Field Trials

## Scientific Context
You are calibrating **32 continuous physiological ecotype parameters** of the **DSSAT-CERES-Wheat** crop–soil–atmosphere mechanistic process simulator (`dscsm048`, compiled Fortran **DSSAT v4.8.2.0**) against **108 real multi-genotype field measurements** collected at CIMMYT CENEB (Ciudad Obregón, Sonora, Mexico — `WW23` well-watered irrigated wheat trials across 9 spring wheat genotypes × 12 phenological, canopy, biomass, yield, and grain-nitrogen traits; Vargas-Rojas, Reynolds, & Wang, *in silico Plants* 2026, DOI `10.1093/insilicoplants/diag001`).

## Black-Box Evaluation Protocol
- The compiled Fortran `dscsm048` Cropping System Model (coupling daily solar radiation interception, photosynthesis, phenological thermal/photoperiod/vernalization progression, leaf-area expansion & senescence, tillering/death dynamics, root-soil water balance, and soil-plant nitrogen cycling) together with all weather (`CIOB*.WTH`), soil (`SOIL.SOL`), experimental management (`CIOB2301.WHX`), and observed field traits live exclusively inside the external verifier container.
- **Objective (minimize):** Exact published PEST balanced weighted least-squares objective $\Phi(\theta)$ across all 108 observations in 4 balanced trait groups (`phenology`, `yield`, `lai`, `biomass`):
  $$\Phi(\theta) = \sum_{i=1}^{108} w_i^2 \left(y_i^{\text{sim}}(\theta) - y_i^{\text{obs}}\right)^2$$
- **Published Baseline (`S0`):** The literature CIMMYT ecotype prior `CI0001` (exact PEST initial vector in `CI0701/pest_control_bal.pst`) evaluates to **`Phi(S0) = 3.998837`** with balanced group contributions (`phi_phenology = 1.000`, `phi_yield = 0.999`, `phi_lai = 1.000`, `phi_biomass = 0.999`). Random uniform 32D vectors typically score `Phi >> 4.0` (reward `0.0`).
- **Physical Ordering Constraints:** Candidates must satisfy `LSPHE > LSPHS` (leaf senescence end > start) and `TDPHE > TDPHS` (tiller death end > start), and produce valid crop maturity on all 9 treatments without crop failure (`-99`).
- **Verifier Diagnostics:** Each evaluation returns `phi_total` plus the 4 trait-group sub-objectives (`phi_phenology`, `phi_yield`, `phi_lai`, `phi_biomass`) and `observations_matched`.

## Design Space (32 Continuous Ecotype Parameters)
Submit a JSON object with exact single key `"params"` mapping all 32 parameter names below to finite floats inside their official PEST bounds (also stored in `/workspace/inputs/public/public_spec.json`):

| Parameter | Group | Units | Bounds | Baseline `S0` | Description |
|---|---|---|---|---:|---|
| `P1` | `PHEN` | `PVTU` | `[100.0, 500.0]` | `400.0` | Duration end-juvenile to terminal spikelet |
| `P2FR1` | `PHEN` | `frac` | `[0.0, 0.6]` | `0.25` | Fraction of P2 to jointing |
| `P2` | `PHEN` | `TU` | `[100.0, 500.0]` | `280.0` | Duration terminal spikelet to end leaf growth |
| `P3` | `PHEN` | `TU` | `[100.0, 500.0]` | `200.0` | Duration end leaf growth to end spike growth |
| `P4FR1` | `PHEN` | `frac` | `[0.15, 0.35]` | `0.25` | Fraction of P4 to anthesis |
| `P4FR2` | `PHEN` | `frac` | `[0.05, 0.5]` | `0.1` | Fraction of P4 from anthesis to grain-fill start |
| `P4` | `PHEN` | `TU` | `[100.0, 500.0]` | `260.0` | Duration end spike growth to end grain-fill lag |
| `VEFF` | `VERN` | `-` | `[0.0, 1.0]` | `0.6` | Vernalization effect (fractional reduction in development rate) |
| `PARUE` | `RUE` | `g/MJ` | `[1.0, 6.0]` | `2.0` | PAR conversion to dry matter pre-grain-fill |
| `PARU2` | `RUE` | `g/MJ` | `[1.0, 6.0]` | `2.5` | PAR conversion to dry matter post-grain-fill |
| `PHL2` | `LEAF` | `leaf#` | `[4.0, 200.0]` | `13.0` | Leaf number at which phyllochron factor PHF3 starts |
| `PHF3` | `LEAF` | `-` | `[1.0, 1.6]` | `1.0` | Factor multiplying phyllochron beyond PHL2 |
| `LA1S` | `LEAF` | `cm^2` | `[1.0, 20.0]` | `10.0` | Area of standard first leaf |
| `LAFV` | `LEAF` | `frac/leaf` | `[0.01, 0.8]` | `0.3` | Fractional leaf area increase during vegetative phase |
| `LAFR` | `LEAF` | `frac/leaf` | `[0.1, 3.0]` | `0.4` | Fractional leaf area increase during reproductive phase |
| `SLAS` | `LEAF` | `cm^2/g` | `[100.0, 600.0]` | `350.0` | Specific leaf area of standard leaf |
| `LSPHS` | `LSEN` | `GS` | `[4.0, 5.7]` | `5.4` | Zadoks/growth stage when final leaf senescence starts |
| `LSPHE` | `LSEN` | `GS` | `[5.5, 6.5]` | `6.1` | Growth stage when final leaf senescence ends |
| `TIL#S` | `TILL` | `leaf#` | `[2.3, 7.0]` | `2.3` | Leaf number at which tillering begins |
| `TIPHE` | `TILL` | `GS` | `[1.95, 4.0]` | `1.95` | Growth stage at which tillering ends |
| `TIFAC` | `TILL` | `-` | `[0.5, 2.0]` | `2.0` | Tillering rate multiplier |
| `TDPHS` | `TDTH` | `GS` | `[1.5, 4.0]` | `2.8` | Growth stage when tiller death starts |
| `TDPHE` | `TDTH` | `GS` | `[2.0, 6.0]` | `6.0` | Growth stage when tiller death ends |
| `TDFAC` | `TDTH` | `-` | `[0.0, 20.0]` | `4.0` | Tiller death rate factor |
| `RDGS` | `ROOT` | `cm/d` | `[1.0, 5.0]` | `3.0` | Root depth growth rate standard |
| `HTSTD` | `CANOPY` | `cm` | `[60.0, 150.0]` | `100.0` | Standard canopy height |
| `AWNS` | `CANOPY` | `-` | `[0.0, 10.0]` | `5.0` | Awn score (0=none, 10=very long) |
| `KCAN` | `CANOPY` | `-` | `[0.65, 0.95]` | `0.85` | PAR light extinction coefficient |
| `RS%S` | `COMP` | `%` | `[10.0, 60.0]` | `30.0` | Reserves concentration standard |
| `GN%S` | `COMP` | `%` | `[1.0, 3.5]` | `2.2` | Standard grain nitrogen concentration |
| `GN%MN` | `COMP` | `%` | `[0.0, 6.0]` | `1.9` | Minimum grain nitrogen concentration |
| `TKFH` | `KILL` | `degC` | `[-25.0, -10.0]` | `-20.0` | Cold-hardened killing temperature |

## Output Format
Write one UTF-8 JSON file per candidate containing **one single design object** directly (do **not** wrap designs in a batch file or a `{"candidates": [...]}` array envelope; submit multiple separate single-candidate `.json` files via `submit_candidates`):
```json
{
  "params": {
    "P1": 400.0,
    "P2FR1": 0.25,
    ...
    "TKFH": -20.0
  }
}
```
