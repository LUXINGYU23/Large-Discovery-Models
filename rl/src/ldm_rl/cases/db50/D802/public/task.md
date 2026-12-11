# ConStellaration MHD-Stable & Turbulent-Transport Quasi-Isodynamic (QI) Stellarator Optimization (`D802`)

## Scientific Problem

Design a 3D stellarator-symmetric plasma boundary surface $(R(\theta, \phi), Z(\theta, \phi))$ that solves Proxima Fusion's official **ConStellaration** `MHDStableQIStellarator` benchmark (*NeurIPS 2025*, *arXiv:2506.19583*): jointly optimize compactness (low aspect ratio $A$) and coil simplicity (large minimum normalized magnetic gradient scale length $L_{\nabla B}$) by **maximizing** ConStellaration's official 2D single-design hypervolume score:
$$\mathrm{HV} = (L_{\nabla B} + 1.0) \cdot (20.0 - A)$$
(verbatim `MHDStableQIStellarator._score([metrics])` against reference point $(-L_{\nabla B}, A) = (1.0, 20.0)$) while satisfying 5 strict 3D ideal-MHD equilibrium, quasi-isodynamicity (QI), turbulent transport (flux compression in bad-curvature regions), and ideal-MHD magnetic vacuum-well stability constraints.

## Candidate Representation

Write `/workspace/candidate.json` as a stellarator-symmetric `SurfaceRZFourier` JSON object:
```json
{
  "n_field_periods": 3,
  "r_cos": [[... 2N+1 floats ...], ... M rows ...],
  "z_sin": [[... 2N+1 floats ...], ... M rows ...]
}
```
where:
- `n_field_periods` $\in \{2, 3, 4, 5\}$.
- `r_cos` and `z_sin` have identical shape $(M, 2N+1)$ with $2 \le M \le 7$ ($m \in [0, M-1]$) and $1 \le N \le 6$ ($n \in [-N, +N]$; column index $j = n + N$).
- Stellarator symmetry padding: `r_cos[0][0..N-1] == 0.0` and `z_sin[0][0..N] == 0.0`.
- Major radius normalization: $R_{00} = \text{r\_cos}[0][N] \in [0.5, 2.0]$; all other Fourier coefficients in $[-1.0, 1.0]$; non-degenerate minor cross-section $|r_{\cos}[1, N]| \ge 10^{-3}, |z_{\sin}[1, N]| \ge 10^{-3}$, and non-zero 3D toroidal shaping ($\max_{n \ne 0} |\text{mode}| \ge 10^{-4}$).

## Objective & Hard Physical Constraints (Exact ConStellaration `MHDStableQIStellarator`)

The hidden external verifier runs **VMEC++** (`vmecpp==0.5.4`), **Boozer** transformation (`booz-xform`), **QI** omnigeneity, and **turbulent bad-curvature flux compression** (`constellaration==0.4.0`, `ConstellarationSettings.default_high_fidelity()`, single-threaded).

- **Objective (Maximize)**: Verbatim 2D hypervolume $\mathrm{HV} = (L_{\nabla B} + 1.0)(20.0 - A)$. Higher is better.
- **Hard Physical Constraints** (verbatim normalized infinity-norm violation `feasibility <= 0.01`):
  1. Edge rotational transform per field period $|\iota_{\text{edge}}| / n_{\text{fp}} \ge 0.25$
  2. Quasi-isodynamicity residual $\log_{10}(\text{QI}) \le -3.5$
  3. Edge magnetic mirror ratio $\Delta \le 0.25$
  4. Flux compression in regions of bad curvature $\le 0.90$ (turbulent transport proxy)
  5. Vacuum magnetic well $W \ge 0.0$ (ideal-MHD stability)

## Baseline & Reference

`/workspace/inputs/public/public_spec.json` provides a strictly feasible published NeurIPS 2025 ConStellaration baseline (`scadena-pf`, `feasibility = 0.000000`) achieving `baseline_score = 94.799297` ($L_{\nabla B} = 8.45909, A = 9.97797$).
The strictest published single-boundary ConStellaration leaderboard champion achieves `incumbent_score = 129.132502`.
