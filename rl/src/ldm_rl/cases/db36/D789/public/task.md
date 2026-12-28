# D789: 3D Silicon Metagrating Beam Deflector Inverse Design (`invrs-gym` / `FMMAX` 3D RCWA)

## Black-box external evaluation run
Optimize this fixed scientific design problem within four CPU cores, 8 GiB RAM, and 1,800 seconds per round. **No local ground-truth `FMMAX` / `invrs-gym` 3D Maxwell solver is installed inside the agent container.** Every submitted candidate is evaluated exclusively by the isolated external Harbor verifier (`environment_mode = "separate"`, `--network none`, 8 CPUs, 16 GiB RAM), which maps your 95D smooth periodic Fourier level-set to a strictly binary `(118, 45)` silicon metasurface, verifies manufacturing feature sizes via `imageruler`, and computes exact 3D Rigorous Coupled-Wave Analysis (RCWA) diffraction efficiency via `invrs-gym` + `FMMAX`.

## Scientific & Engineering Objective
Design a periodic 3D crystalline silicon metagrating ($325\,\text{nm}$ thick on $\text{SiO}_2$ substrate, pixel pitch $11.61\,\text{nm}$, unit cell $118 \times 45$ pixels with $y$-mirror symmetry) that deflects normally incident TM-polarized light at $\lambda = 1050\,\text{nm}$ into the $+50^\circ$ $(1,0)$ transmission diffraction order (Sell et al., *Nano Lett.* 2017; Jiang et al., *ACS Photonics* 2019; Schubert, `invrs-gym` 2024).

Your design is specified by **95 continuous Fourier level-set coefficients** (`kx_max = 9, ky_max = 4`, exact $y$-mirror symmetry, bounds `[-10.0, 10.0]`):
$$\phi(X, Y) = \sum_{k_y=0}^4 \cos(2\pi k_y Y) \left[ w_{k_y,0} + \sum_{k_x=1}^9 \left( w_{k_y,k_x,c}\cos(2\pi k_x X) + w_{k_y,k_x,s}\sin(2\pi k_x X) \right) \right]$$
where $X_i = (i + 0.5)/118$, $Y_j = (j + 0.5)/45$, and the binary silicon distribution is $\rho_{ij} = \mathbb{I}[\phi(X_i, Y_j) \ge 0]$ (`gray_frac = 0.0%`, `binarization_degree = 1.0`).

Maximize the 3D RCWA `(1,0)` diffraction efficiency (`eval_metric` $\in [0, 1]$, capped at `1.0` within a `1e-6` numerical tolerance):
- **Public Baseline ($x_{S_0}$)**: Classical 50%-duty-cycle 1D silicon Bragg grating (`w[2] = 1.0`, all other coefficients `0.0`, provided in `/workspace/inputs/public/public_spec.json`), achieving **`0.242951`** (`min_width = 59 px`, `min_spacing = 59 px`).
## Hard Fabrication & Feasibility Constraints
1. **Schema & Bounds**: Exact JSON object with sole key `"fourier_coeffs"` containing 95 finite numbers in `[-10.0, 10.0]` (`||w||_2 >= 1e-6`).
2. **Fill Fraction**: Binary silicon fill fraction must lie in `[0.05, 0.95]`.
3. **Minimum Feature Size (`imageruler`)**: Exact periodic minimum solid width `>= 5.0 px` (~58 nm) and minimum void spacing `>= 5.0 px` (~58 nm), evaluated via `imageruler.minimum_length_scale(mask, periodic=(True, True))`.
4. **Strict Binarization**: Enforced identically (`gray_frac = 0.0%`, `binarization_degree = 1.0`).

## Submission Contract
Write strict UTF-8 JSON to `/workspace/candidate.json`:
```json
{
  "fourier_coeffs": [0.0, 0.0, 1.0, ...]
}
```
