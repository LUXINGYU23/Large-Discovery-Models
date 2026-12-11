# D793: DeepLens 80° FoV 6-Element Aspheric Smartphone Camera Lens Design (`DeepLens`, 108D)

## Scientific Problem
Design a 6-element all-plastic (**6P**) aspheric smartphone camera lens (`80°` class wide-angle field of view, `r_sensor = 3.83 mm`, entrance aperture stop radius `r_0 = 1.09 mm`) to **minimize polychromatic RGB RMS spot radius across the full field of view** using sequential geometric ray tracing in **DeepLens** (Yang et al., *Nature Communications* 2024, 15, 6572, "Curriculum learning for ab initio deep learned refractive optics", DOI `10.1038/s41467-024-50835-7`; published benchmark `datasets/lenses/cellphone/cellphone80deg.json`).

Wide-angle compact smartphone lenses must simultaneously correct spherical aberration, coma, astigmatism, field curvature, and lateral/axial chromatic aberration across 12 strongly coupled even-aspheric surfaces within a tight `7.20 mm` total track length (TTL) and strict non-intersection / manufacturability clearances.

## Optical Stack & 108D Design Vector
Surface `0` is a fixed circular aperture stop at `z = 0.0 mm` with radius `r = 1.0900 mm` and fixed spacing `d_next = 0.0100 mm` to Surface `1`. Surfaces `1..12` are 12 even-aspheric surfaces whose sag profile is:
$$z(r) = \frac{c r^2}{1 + \sqrt{1 - (1 + k) c^2 r^2}} + \sum_{j=1}^{6} a_{2j} r^{2j}$$
with fixed optical materials and clear semi-diameters:

| Surface | Type | Medium (`mat1 -> mat2`) | Semi-diameter `r` (mm) |
| :--- | :--- | :--- | :--- |
| 0 | `Aperture` | `air -> air` | `1.0900` |
| 1 | `Aspheric` | `air -> coc` | `1.2615` |
| 2 | `Aspheric` | `coc -> air` | `1.4630` |
| 3 | `Aspheric` | `air -> polystyr` | `1.5295` |
| 4 | `Aspheric` | `polystyr -> air` | `1.7438` |
| 5 | `Aspheric` | `air -> coc` | `1.8280` |
| 6 | `Aspheric` | `coc -> air` | `1.9222` |
| 7 | `Aspheric` | `air -> polystyr` | `2.0544` |
| 8 | `Aspheric` | `polystyr -> air` | `2.2288` |
| 9 | `Aspheric` | `air -> okp4` | `2.6672` |
| 10 | `Aspheric` | `okp4 -> air` | `2.8222` |
| 11 | `Aspheric` | `air -> polycarb` | `2.8568` |
| 12 | `Aspheric` | `polycarb -> air` | `3.4938` |

The candidate vector `params` has **108 finite floats** — 12 consecutive 9-parameter blocks (one per aspheric surface `1..12`) in exact order:
`[c, k, ai2, ai4, ai6, ai8, ai10, ai12, d_next]`
where `d_next` for Surface `12` is the axial back focal distance from Surface `12` vertex to the sensor plane (`d_sensor = 0.01 + sum(d_next[1..12])`).

### Per-Surface Box Bounds (Repeated for Surfaces `1..12`)
- `c` (curvature, mm⁻¹): `[-0.25, 0.25]`
- `k` (conic constant): `[-300.0, 300.0]`
- `ai2`: `[-0.25, 0.25]`
- `ai4`: `[-0.05, 0.05]`
- `ai6`: `[-0.015, 0.015]`
- `ai8`: `[-0.003, 0.003]`
- `ai10`: `[-0.0005, 0.0005]`
- `ai12`: `[-0.0001, 0.0001]`
- `d_next` (axial distance to next surface/sensor, mm): `[0.05, 3.00]`

## Objective & Hard Physical Constraints
Each lens is evaluated in DeepLens by deterministic sequential RGB ray tracing (`analysis_spot(num_field=5, depth=-20000.0)` at `seed=42`, 5 normalized field positions `[0.0, 0.25, 0.50, 0.75, 1.00]`).
- **Objective (Minimize)**: $\log_{10}(\overline{\mathrm{RMS}}_{\mu\text{m}})$, where $\overline{\mathrm{RMS}}_{\mu\text{m}}$ is the arithmetic mean of the RGB RMS spot radii (µm) across the 5 field angles.
- **Hard Physical & Optical Constraints** (any violation -> `Infeasible`):
  1. Effective focal length `foclen` in `[4.90, 5.45] mm` (locks ~80° FoV and ~F/2.3–F/2.5 speed).
  2. Total track length `TTL = d_sensor <= 7.20 mm`.
  3. Inter-surface air clearance `min_air_gap >= 0.01 mm` across the shared radial profile (32 radial samples; zero surface collision).
  4. Element glass thickness `min_glass_thickness >= 0.30 mm` across the shared radial profile.
  5. Back focal clearance `min_bfl >= 0.80 mm` across Surface `12` radial profile.
  6. Minimum ray throughput `>= 0.95` at every field position `[0.0, 0.25, 0.50, 0.75, 1.00]` (prevents vignetting hacks).

## Anchors
- **Starter Baseline ($S_0$)**: Feasible all-spherical 6P lens (`k = 0`, all `ai = 0`, uniform `0.45 mm` glass elements, `0.20 mm` air gaps, `BFL = 2.70 mm`, `foclen = 5.2702 mm`, `TTL = 6.41 mm`, `min_throughput = 0.9996`):
  - `mean_rms_spot_um = 133.493 um` -> **Objective = `2.125458`** (normalized progress `0.0`).
  - Full 108D `params` vector:
```json
[0.125, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.45, -0.04375, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0375, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.45, -0.01875, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.03125, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.45, -0.01875, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.025, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.45, -0.01875, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.01875, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.45, -0.0125, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0125, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.45, -0.0125, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.7]
```
- **Published Method Frontier Target ($H$)**: Official DeepLens curriculum-optimized 6P lens (`datasets/lenses/cellphone/cellphone80deg.json`, Yang et al., *Nature Communications* 2024):
  - `mean_rms_spot_um = 7.09766 um` -> **Objective = `0.851115`** (normalized progress `1.0`). Lower is better.

## Output Format
Write `/workspace/candidate.json` as a strict JSON object with sole key `"params"` containing 108 finite numbers (public specification is also mirrored at `/workspace/inputs/public/public_spec.json` when mounted):
```json
{
  "params": [0.125, 0.0, 0.0, "... (108 floats total)"]
}
```
