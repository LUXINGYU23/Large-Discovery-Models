# ConStellaration Geometrical 3D Stellarator Plasma Boundary Optimization (`D797`)

## Scientific Problem

Design a 3D stellarator-symmetric plasma boundary surface $(R(\theta, \phi), Z(\theta, \phi))$ that solves Proxima Fusion's official **ConStellaration** `GeometricalProblem` benchmark (*arXiv:2506.19583*): **minimize** the maximum plasma cross-section elongation $\kappa_{\max}$ (moving flux surfaces as close to circular $\kappa \to 1$ as physically achievable) while maintaining compact aspect ratio, strong negative average triangularity, and high vacuum rotational transform per field period under 3D ideal-MHD equilibrium (`VMEC++`).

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
- `r_cos` and `z_sin` have identical shape $(M, 2N+1)$ with $2 \le M \le 10$ ($m \in [0, M-1]$) and $1 \le N \le 10$ ($n \in [-N, +N]$; column index $j = n + N$).
- Fourier surface definition:
  $$R(\theta, \phi) = \sum_{m=0}^{M-1} \sum_{n=-N}^{N} r_{\cos}[m, n+N] \cos(m\theta - n\, n_{\text{fp}} \phi), \quad Z(\theta, \phi) = \sum_{m=0}^{M-1} \sum_{n=-N}^{N} z_{\sin}[m, n+N] \sin(m\theta - n\, n_{\text{fp}} \phi)$$
- Stellarator symmetry padding: `r_cos[0][0..N-1] == 0.0` and `z_sin[0][0..N] == 0.0`.
- Major radius normalization: $R_{00} = \text{r\_cos}[0][N] \in [0.5, 2.0]$; all other Fourier coefficients in $[-1.0, 1.0]$; non-degenerate minor cross-section $|r_{\cos}[1, N]| \ge 10^{-3}, |z_{\sin}[1, N]| \ge 10^{-3}$.

## Objective (Minimize)

The hidden separate-container verifier runs **VMEC++** (`vmecpp==0.5.4`, fixed-boundary 3D ideal-MHD equilibrium) via **ConStellaration** (`constellaration==0.4.0`).

- **Objective (Minimize)**: `max_elongation` ($\kappa_{\max} \ge 1.0$). Lower is better.

## Hard Physical Constraints (Exact ConStellaration `GeometricalProblem`)

Using ConStellaration's verbatim normalized infinity-norm constraint violation (`feasibility <= 0.01`):
1. Aspect ratio $A \le 4.0$
2. Average triangularity $\bar{\delta} \le -0.5$ (strong negative D-shaping)
3. Edge rotational transform per field period $|\iota_{\text{edge}}| / n_{\text{fp}} \ge 0.30$

## Baseline & Reference

`/workspace/inputs/public/public_spec.json` provides a feasible published `(3, 5)` `n_field_periods=3` stellarator baseline (`baseline_candidate`) achieving `baseline_score = 3.796113` (`feasibility = 0.000000`).

