# D861: CERN FCC-ee Z-Pole 36D Nonlinear Multipole Optics Optimization (Xsuite)

## Scientific Context
You are optimizing **36 nonlinear multipole magnet families** (arc chromatic sextupole scales, interaction-region chromatic sextupoles, harmonic sextupoles, 16 octupole families, and 6 decapole families) for the **CERN Future Circular Electron-Positron Collider (FCC-ee) Z-pole (45.6 GeV)** 91 km storage ring lattice (`fccee_z_lcc.json`, 19,113 lattice elements, Local Chromaticity Correction optics; Raimondi et al., *Phys. Rev. Accel. Beams* 28, 021002, 2025, DOI `10.1103/PhysRevAccelBeams.28.021002`).

## Black-Box Evaluation Protocol
- The full 19,113-element CERN FCC-ee lattice and compiled C **Xsuite** (`xtrack`/`xobjects`) 6D symplectic + mean synchrotron radiation tracker live exclusively inside the external verifier container.
- **Objective (maximize):** Mean 100-turn survival fraction $J(\theta) \in [0, 1]$ across **48 test particles** spanning both transverse **Dynamic Aperture (DA)** (`20` particles: 5 radii `[6, 12, 18, 24, 30] sigma` × 4 angles) and off-momentum **Momentum Acceptance (MA)** (`28` particles: 7 energy deviations `[-1.8%, ..., +1.8%]` × 4 radii `[4, 10, 16, 22] sigma`), where each particle contributes `1.0` if it survives all 100 turns and `at_turn / 100` if lost earlier.
- **Published Chromatic-Matched Baseline (`S0`):** Keeping the 14 sextupole families at their chromaticity-matched values (`dqx = 12.11, dqy = 5.24`) while setting all 22 octupole and decapole nonlinear correctors to `0.0` achieves **`J(S0) = 0.539583`** (reward `0.0`). Unstable optics (diverging closed orbit or one-turn matrix) fail Twiss and score `0.0`.
- **Verifier Diagnostics:** Each stable evaluation returns `survival_total`, `survival_da_20`, `survival_ma_28`, `full_100turn_alive_frac`, linear tunes (`qx`, `qy`), and chromaticities (`dqx`, `dqy`).

## Design Space (36 Nonlinear Multipole Knobs)
Submit a JSON object with exact single key `"params"` mapping all 36 magnet family names below to finite floats within bounds (also stored in `/workspace/inputs/public/public_spec.json`):

| Parameter | Group | Units | Bounds | Baseline `S0` | Description |
|---|---|---|---|---:|---|
| `sfscale` | `ARC_SEXT` | `scale` | `[0.7, 1.4]` | `1.05216` | Global focusing arc chromatic sextupole scale factor |
| `sdscale` | `ARC_SEXT` | `scale` | `[0.7, 1.4]` | `1.03925` | Global defocusing arc chromatic sextupole scale factor |
| `ksdm1l` | `IR_SEXT` | `m^-3` | `[-3, 3]` | `-0.207755` | Left IR chromatic defocusing sextupole family M1 |
| `ksdm1r` | `IR_SEXT` | `m^-3` | `[-3, 3]` | `-0.280777` | Right IR chromatic defocusing sextupole family M1 |
| `ksdy1l` | `IR_SEXT` | `m^-3` | `[-3, 3]` | `-1.54707` | Left vertical chromaticity correction sextupole Y1 |
| `ksdy1r` | `IR_SEXT` | `m^-3` | `[-3, 3]` | `-1.15102` | Right vertical chromaticity correction sextupole Y1 |
| `ksfm2l` | `IR_SEXT` | `m^-3` | `[-3, 3]` | `0.241755` | Left IR chromatic focusing sextupole family M2 |
| `ksfm2r` | `IR_SEXT` | `m^-3` | `[-3, 3]` | `0.51704` | Right IR chromatic focusing sextupole family M2 |
| `ksfx1l` | `IR_SEXT` | `m^-3` | `[-3, 3]` | `1.10211` | Left horizontal chromaticity correction sextupole X1 |
| `ksfx1r` | `IR_SEXT` | `m^-3` | `[-3, 3]` | `0.407641` | Right horizontal chromaticity correction sextupole X1 |
| `ksf3il` | `HARM_SEXT` | `m^-3` | `[-3, 3]` | `0.118` | Left inner harmonic sextupole family F3I |
| `ksf3ir` | `HARM_SEXT` | `m^-3` | `[-3, 3]` | `0.118` | Right inner harmonic sextupole family F3I |
| `ksf3ml` | `HARM_SEXT` | `m^-3` | `[-3, 3]` | `0.255` | Left middle harmonic sextupole family F3M |
| `ksf3mr` | `HARM_SEXT` | `m^-3` | `[-3, 3]` | `0.255` | Right middle harmonic sextupole family F3M |
| `koc3fl` | `OCTUPOLE` | `m^-4` | `[-25, 25]` | `0` | Left focusing octupole family 3F |
| `koc3fr` | `OCTUPOLE` | `m^-4` | `[-25, 25]` | `0` | Right focusing octupole family 3F |
| `koc3il` | `OCTUPOLE` | `m^-4` | `[-25, 25]` | `0` | Left inner octupole family 3I |
| `koc3ir` | `OCTUPOLE` | `m^-4` | `[-25, 25]` | `0` | Right inner octupole family 3I |
| `koct1l` | `OCTUPOLE` | `m^-4` | `[-25, 25]` | `0` | Left final-focus octupole family T1 |
| `koct1r` | `OCTUPOLE` | `m^-4` | `[-25, 25]` | `0` | Right final-focus octupole family T1 |
| `koct2l` | `OCTUPOLE` | `m^-4` | `[-25, 25]` | `0` | Left final-focus octupole family T2 |
| `koct2r` | `OCTUPOLE` | `m^-4` | `[-25, 25]` | `0` | Right final-focus octupole family T2 |
| `kocx1l` | `OCTUPOLE` | `m^-4` | `[-25, 25]` | `0` | Left horizontal-plane octupole X1 |
| `kocx1r` | `OCTUPOLE` | `m^-4` | `[-25, 25]` | `0` | Right horizontal-plane octupole X1 |
| `kocy1l` | `OCTUPOLE` | `m^-4` | `[-25, 25]` | `0` | Left vertical-plane octupole Y1 |
| `kocy1r` | `OCTUPOLE` | `m^-4` | `[-25, 25]` | `0` | Right vertical-plane octupole Y1 |
| `dkocx2l` | `OCTUPOLE` | `m^-4` | `[-25, 25]` | `0` | Left differential horizontal octupole trim X2 |
| `dkocx2r` | `OCTUPOLE` | `m^-4` | `[-25, 25]` | `0` | Right differential horizontal octupole trim X2 |
| `dkocy2l` | `OCTUPOLE` | `m^-4` | `[-25, 25]` | `0` | Left differential vertical octupole trim Y2 |
| `dkocy2r` | `OCTUPOLE` | `m^-4` | `[-25, 25]` | `0` | Right differential vertical octupole trim Y2 |
| `kdec1l` | `DECAPOLE` | `m^-5` | `[-2500, 2500]` | `0` | Left primary decapole family DEC1 |
| `kdec1r` | `DECAPOLE` | `m^-5` | `[-2500, 2500]` | `0` | Right primary decapole family DEC1 |
| `kdecdl` | `DECAPOLE` | `m^-5` | `[-2500, 2500]` | `0` | Left defocusing decapole family DECD |
| `kdecdr` | `DECAPOLE` | `m^-5` | `[-2500, 2500]` | `0` | Right defocusing decapole family DECD |
| `kdecfl` | `DECAPOLE` | `m^-5` | `[-2500, 2500]` | `0` | Left focusing decapole family DECF |
| `kdecfr` | `DECAPOLE` | `m^-5` | `[-2500, 2500]` | `0` | Right focusing decapole family DECF |

## Output Format
Write one UTF-8 JSON file per candidate containing **one single design object** directly (do **not** wrap designs in a batch file or a `{"candidates": [...]}` array envelope; submit multiple separate single-candidate `.json` files via `submit_candidates`):
```json
{
  "params": {
    "sfscale": 1.052161,
    "sdscale": 1.0392505,
    ...
    "kdecfr": 0.0
  }
}
```
