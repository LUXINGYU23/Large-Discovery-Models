# D816 — 3D Full-Vector Silicon Metagrating 50° TM Beam Deflector (`Metagrating3D`)

## Scientific Objective
Design a freeform 3D binary Silicon (`n = 3.45`, height `325 nm`) / Air (`n = 1.0`) periodic metagrating on a Silica (`n = 1.45`) substrate that deflects a normally-incident `λ = 1.05 μm` TM (`Ex`-polarized) plane wave into the transmitted **`+1` diffraction order at `θ = 50°`** (unit cell periods `Px = 1.370671 μm`, `Py = 0.525 μm`, discretized on a `118 × 45` periodic grid at `11.616 nm/px` with exact `y`-mirror symmetry).

**Maximize** the single exact 3D full-vector Maxwell FDTD objective:
- **Transmitted `+1` order TM diffraction efficiency**: $T_{+1}^{\text{TM}} = |\alpha_{(1,0,0)}^{\text{TM}}|^2 / P_{\text{inc}} \in [0, 1]$.

> Note: Pure 1D stripe gratings are fundamentally limited by in-plane scattering and cannot harness 3D multimode Mie dipole/quadrupole cross-coupling along `y`. Achieving high efficiency (`>0.85–0.90+`) requires genuinely 3D freeform sub-wavelength topology across both `x` and `y`.

## Reference Materials in `/workspace/inputs/public/`
- `/workspace/inputs/public/public_spec.json`: Complete 3D metagrating geometry, refractive indices, periodicity, exact periodic DRC rule, and 1D ridge starter baseline (`T_+1 = 0.192101`).
- `imageruler` is pre-installed so you can verify exact periodic `>= 55 nm` DRC locally before submitting.

## Output Format (`/workspace/candidate.json`)
Write a strict JSON object with the single key `"half_grid"`:
```json
{
  "half_grid": [
    "11111111111111111111111",
    "... (118 strings total, each of length 23, chars strictly '0' or '1')"
  ]
}
```
Each row `r` (length 23, `iy = 0..22`) is automatically expanded by exact `y`-mirror symmetry (`r + r[:-1][::-1]`) to the full `118 × 45` periodic unit cell.

## Hard Foundry Fabrication Constraints (Periodic DRC)
1. **Strictly Binary & Non-Degenerate**: Only `'0'` (air) and `'1'` (Si), with Si fill fraction in `(0.01, 0.99)`.
2. **Periodic Minimum Feature Size (`>= 55 nm`)**: On the expanded `118 × 45` boolean array, BOTH `solid_mls_nm` and `void_mls_nm` returned by `imageruler.minimum_length_scale(pat, periodic=(True, True)) * 11.61586` MUST be `>= 55 nm` (`>= 5 pixels`).
