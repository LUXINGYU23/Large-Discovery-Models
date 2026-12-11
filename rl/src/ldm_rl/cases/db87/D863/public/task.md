# D863: Mediterranean Sea North Elba 12D Matched-Field Geoacoustic Seabed Inversion (SAGA 5.5 / SNAP)

## Scientific Context
You are performing a 12-parameter **matched-field geoacoustic seabed and source-localization inversion** using real shallow-water ocean acoustic sea-trial measurements collected off **North Elba Island in the Mediterranean Sea** (48-hydrophone vertical line array, continuous-wave tone at **169.9219 Hz**, Gingras & Gerstoft, *J. Acoust. Soc. Am.* 1995, DOI `10.1121/1.412442`).

Evaluations run inside an isolated external compiled Fortran **SAGA 5.5 / SNAP** (SACLANTCEN Normal-Mode Acoustic Propagation) waveguide verifier that solves the depth-separated Sturm–Liouville Helmholtz normal-mode eigenproblem for the measured water sound-speed profile overlying a depth-graded elastic/fluid sediment layer and semi-infinite basement, then compares the predicted complex acoustic pressure replica vector $\mathbf{w}(\mathbf{m}) \in \mathbb{C}^{48}$ against the real measured 48×48 cross-spectral density matrix (CSDM) $\mathbf{K}$.

## Black-Box Evaluation Protocol
- The compiled Fortran `sagasnap` normal-mode waveguide solver and the real 48-hydrophone North Elba cross-spectral density matrix (`elba.in`) live exclusively inside the external verifier container.
- **Objective (minimize):** Normalized Bartlett matched-field misfit $E(\mathbf{m}) \in [0, 1]$:
  $$E(\mathbf{m}) = \operatorname{tr}(\mathbf{K}) - \frac{\mathbf{w}(\mathbf{m})^H \mathbf{K} \mathbf{w}(\mathbf{m})}{\|\mathbf{w}(\mathbf{m})\|_2^2}$$
  where $\mathbf{K}$ is normalized by its largest eigenvalue ($E = 0$ corresponds to a perfect replica match; $E \approx 1$ is orthogonal/mismatched).
- **Published Baseline (`S0`):** The official prior model in `elba.dat` evaluates to **`E(S0) = 0.930349`** (normalized Bartlett power `0.0697`).
- **Waveguide Interference Structure:** Shallow-water normal-mode propagation produces strong oscillatory range–depth–water-depth interference fringes (`r_s`, `z_s`, `H_w`, `z_r1` exhibit sharp periodic sidelobes in the Bartlett ambiguity surface) tightly coupled to the lower-sensitivity seabed geoacoustic parameters (`c_p1`, `c_p2`, `c_b`, `h_s`, `rho_s`, `rho_b`, `alpha_s`, `alpha_b`). Random uniform sampling yields median misfit `~0.91`.
- **Verifier Diagnostics:** Each evaluation returns `bartlett_misfit`, `bartlett_normalized_power`, `bartlett_power_dB`, `propagating_modes`, and `sediment_sound_speed_gradient_s_inv`.

## Design Space (12 Continuous Parameters)
Submit a JSON object with exact single key `"params"` mapping all 12 parameter names below to finite floats inside their official `elba.dat` bounds (also stored in `/workspace/inputs/public/public_spec.json`):

| Parameter | Group | Units | Bounds | Baseline `S0` | Description |
|---|---|---|---|---:|---|
| `r_s` | `source_geometry` | `m` | `[4500.0, 6500.0]` | `6500.0` | Source-to-array horizontal range |
| `z_s` | `source_geometry` | `m` | `[50.0, 90.0]` | `50.0` | Acoustic source depth |
| `c_p1` | `sediment` | `m/s` | `[1450.0, 1550.0]` | `1520.0` | Sediment top compressional sound speed |
| `c_p2` | `sediment` | `m/s` | `[1500.0, 1600.0]` | `1580.0` | Sediment bottom compressional sound speed |
| `c_b` | `basement` | `m/s` | `[1550.0, 1650.0]` | `1600.0` | Sub-bottom basement compressional sound speed |
| `H_w` | `water_column` | `m` | `[127.0, 128.0]` | `127.0` | Water column depth |
| `z_r1` | `array_geometry` | `m` | `[111.0, 113.0]` | `112.72` | Deepest hydrophone depth of 48-element vertical line array |
| `rho_s` | `sediment` | `g/cm^3` | `[1.5, 2.0]` | `1.75` | Sediment bulk density |
| `rho_b` | `basement` | `g/cm^3` | `[1.7, 2.2]` | `1.8` | Basement bulk density |
| `alpha_s` | `sediment` | `dB/lambda` | `[0.0, 0.4]` | `0.13` | Sediment compressional attenuation |
| `alpha_b` | `basement` | `dB/lambda` | `[0.0, 0.4]` | `0.15` | Basement compressional attenuation |
| `h_s` | `sediment` | `m` | `[0.0, 10.0]` | `2.5` | Sediment layer thickness |

## Output Format
Write one UTF-8 JSON file per candidate containing **one single design object** directly (do **not** wrap designs in a batch file or a `{"candidates": [...]}` array envelope; submit multiple separate single-candidate `.json` files via `submit_candidates`):
```json
{
  "params": {
    "r_s": 6500.0,
    "z_s": 50.0,
    ...
    "h_s": 2.5
  }
}
```
