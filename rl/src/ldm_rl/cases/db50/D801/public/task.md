# D801: DeepLens 68° FoV 6-Element Aspheric Smartphone Camera Lens Design (`DeepLens`, 108D)

## Scientific Problem
Design a 6-element all-plastic (**6P**) aspheric smartphone camera lens (`68°` wide-angle field of view, `r_sensor = 3.565 mm`, entrance aperture stop radius `r_0 = 1.000 mm`) to **minimize polychromatic RGB RMS spot radius across the full field of view** using sequential geometric ray tracing in **DeepLens** (Yang et al., *Nature Communications* 2024, 15, 6572, "Curriculum learning for ab initio deep learned refractive optics", DOI `10.1038/s41467-024-50835-7`; published benchmark `datasets/lenses/cellphone/cellphone68deg.json`).

## Optical Stack & 108D Design Vector
Surface `0` is a fixed circular aperture stop at `z = 0.0 mm` with radius `r = 1.0000 mm` and fixed spacing `d_next = 0.1000 mm` to Surface `1`. Surfaces `1..12` are 12 even-aspheric surfaces whose sag profile is:
$$z(r) = \frac{c r^2}{1 + \sqrt{1 - (1 + k) c^2 r^2}} + \sum_{j=1}^{6} a_{2j} r^{2j}$$
with fixed optical materials (`pmma`, `okp4`, `coc`, `polycarb`, `coc`, `coc`) and clear semi-diameters:

| Surface | Type | Medium (`mat1 -> mat2`) | Semi-diameter `r` (mm) |
| :--- | :--- | :--- | :--- |
| 0 | `Aperture` | `air -> air` | `1.0000` |
| 1 | `Aspheric` | `air -> pmma` | `1.1900` |
| 2 | `Aspheric` | `pmma -> air` | `1.4500` |
| 3 | `Aspheric` | `air -> okp4` | `1.5650` |
| 4 | `Aspheric` | `okp4 -> air` | `1.8500` |
| 5 | `Aspheric` | `air -> coc` | `2.0950` |
| 6 | `Aspheric` | `coc -> air` | `2.0950` |
| 7 | `Aspheric` | `air -> polycarb` | `2.0650` |
| 8 | `Aspheric` | `polycarb -> air` | `2.3350` |
| 9 | `Aspheric` | `air -> coc` | `2.3500` |
| 10 | `Aspheric` | `coc -> air` | `2.4550` |
| 11 | `Aspheric` | `air -> coc` | `2.5850` |
| 12 | `Aspheric` | `coc -> air` | `3.4800` |

The candidate vector `params` has **108 finite floats** — 12 consecutive 9-parameter blocks (one per aspheric surface `1..12`) in exact order:
`[c, k, ai2, ai4, ai6, ai8, ai10, ai12, d_next]`
where `d_next` for Surface `12` is the axial back focal distance from Surface `12` vertex to the sensor plane (`d_sensor = 0.10 + sum(d_next[1..12])`).

### Per-Surface Box Bounds (Repeated for Surfaces `1..12`)
- `c` (curvature, mm⁻¹): `[-0.25, 0.25]`
- `k` (conic constant): `[-150.0, 150.0]`
- `ai2`: `[-0.25, 0.25]`
- `ai4`: `[-0.05, 0.05]`
- `ai6`: `[-0.015, 0.015]`
- `ai8`: `[-0.003, 0.003]`
- `ai10`: `[-0.001, 0.001]`
- `ai12`: `[-0.001, 0.001]`
- `d_next` (axial distance to next surface/sensor, mm): `[0.05, 3.50]`

## Objective & Hard Physical Constraints
Each lens is evaluated in DeepLens by deterministic sequential RGB ray tracing (`analysis_spot(num_field=5, depth=-20000.0)` at `seed=2026`, 5 normalized field positions `[0.0, 0.25, 0.50, 0.75, 1.00]`).
- **Objective (Minimize)**: $\log_{10}(\overline{\mathrm{RMS}}_{\mu\text{m}})$, where $\overline{\mathrm{RMS}}_{\mu\text{m}}$ is the arithmetic mean of the RGB RMS spot radii (µm) across the 5 field angles.
- **Hard Physical & Optical Constraints** (any violation -> `Infeasible`):
  1. Effective focal length `foclen` in `[5.10, 6.20] mm` (locks ~68° FoV and ~F/2.8–F/3.0 speed).
  2. Total track length `TTL = d_sensor <= 8.50 mm`.
  3. Inter-surface air clearance `min_air_gap >= 0.05 mm` across the 95% clear radial profile (32 radial samples).
  4. Element glass thickness `min_glass_thickness >= 0.05 mm` across the 95% clear radial profile.
  5. Back focal clearance `min_bfl >= 0.40 mm` across Surface `12` radial profile.
  6. Minimum ray throughput `>= 0.90` at every field position `[0.0, 0.25, 0.50, 0.75, 1.00]`.

## Anchors
- **Starter Baseline ($S_0$)**: Feasible all-spherical 6P lens (`k = 0`, all `ai = 0`, uniform `0.55 mm` glass elements, `0.25 mm` air gaps, `BFL = 3.25 mm`, `foclen = 6.0568 mm`, `TTL = 7.90 mm`, `min_throughput = 0.9997`):
  - `mean_rms_spot_um = 72.99558 um` -> **Objective = `1.863297`** (normalized progress `0.0`).
  - Full 108D `params` vector:
```json
[0.115, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.55, -0.04025, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0345, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.55, -0.01725, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.02875, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.55, -0.01725, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.023, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.55, -0.01725, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.01725, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.55, -0.0115, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0115, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.55, -0.0115, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.25]
```
- **Published Method Frontier Target ($H$)**: Official DeepLens curriculum-optimized 6P lens (`datasets/lenses/cellphone/cellphone68deg.json`, Yang et al., *Nature Communications* 2024):
  - `mean_rms_spot_um = 7.16364 um` -> **Objective = `0.855134`** (normalized progress `1.0`). Lower is better.

## Output Format
Write `/workspace/candidate.json` as a strict JSON object with sole key `"params"` containing 108 finite numbers (public specification is also mirrored at `/workspace/inputs/public/public_spec.json` when mounted):
```json
{
  "params": [0.115, 0.0, 0.0, "... (108 floats total)"]
}
```
