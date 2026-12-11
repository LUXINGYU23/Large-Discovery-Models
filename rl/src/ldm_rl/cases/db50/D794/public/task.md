# ConStellaration Simple-to-Build Quasi-Isodynamic (QI) Stellarator Plasma Boundary Optimization (`D794`)

## Scientific Problem

Design a 3D stellarator-symmetric plasma boundary surface $(R(\theta, \phi), Z(\theta, \phi))$ that solves Proxima Fusion's official **ConStellaration** `SimpleToBuildQIStellarator` benchmark (*arXiv:2506.19583*): **maximize** the minimum normalized magnetic gradient scale length $L_{\nabla B}$ (coil buildability / plasma-coil clearance proxy) while satisfying strict 3D ideal-MHD equilibrium, quasi-isodynamicity (QI) omnigeneity, aspect ratio, rotational transform, magnetic mirror ratio, and elongation constraints.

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
- Fourier surface definition:
  $$R(\theta, \phi) = \sum_{m=0}^{M-1} \sum_{n=-N}^{N} r_{\cos}[m, n+N] \cos(m\theta - n\, n_{\text{fp}} \phi), \quad Z(\theta, \phi) = \sum_{m=0}^{M-1} \sum_{n=-N}^{N} z_{\sin}[m, n+N] \sin(m\theta - n\, n_{\text{fp}} \phi)$$
- Stellarator symmetry padding: `r_cos[0][0..N-1] == 0.0` and `z_sin[0][0..N] == 0.0`.
- Major radius normalization: $R_{00} = \text{r\_cos}[0][N] \in [0.5, 2.0]$; all other Fourier coefficients in $[-1.0, 1.0]$; non-degenerate minor cross-section $|r_{\cos}[1, N]| \ge 10^{-3}, |z_{\sin}[1, N]| \ge 10^{-3}$.

## Objective (Maximize)

The hidden separate-container verifier runs **VMEC++** (`vmecpp==0.5.4`, high-fidelity fixed-boundary 3D MHD equilibrium), **Boozer** coordinate transformation (`booz-xform`), and **ConStellaration**'s exact quasi-isodynamicity (QI) evaluator (`constellaration==0.4.0`, `ConstellarationSettings.default_high_fidelity()`).

- **Objective (Maximize)**: `minimum_normalized_magnetic_gradient_scale_length` ($L_{\nabla B}$). Higher is better (easier to realize with smooth, distant external superconducting coils).

## Hard Physical Constraints (Exact ConStellaration `SimpleToBuildQIStellarator`)

Using ConStellaration's verbatim normalized infinity-norm constraint violation (`feasibility <= 0.01`):
1. Aspect ratio $A \le 10.0$
2. Edge rotational transform per field period $|\iota_{\text{edge}}| / n_{\text{fp}} \ge 0.25$
3. Quasi-isodynamicity residual $\log_{10}(\text{QI}) \le -4.0$
4. Edge magnetic mirror ratio $\Delta \le 0.20$
5. Maximum elongation $\kappa_{\max} \le 5.0$

## Baseline & Reference

`/workspace/inputs/public/public_spec.json` provides a feasible published `(7, 13)` `n_field_periods=3` QI stellarator baseline (`baseline_candidate`) achieving `baseline_score = 7.527051` (`feasibility = 0.000000`).
The published `(7, 13)` ConStellaration leaderboard reference achieves `incumbent_score = 13.658474`.
