# D834: Multi-Point Natural-Laminar-Flow HALE UAV Airfoil CST Shape Optimization (32D)

Design a 32-parameter Class-Shape Transformation (CST) airfoil (`cst_upper[0..15]`, `cst_lower[0..15]`) for a High-Altitude Long-Endurance (HALE) UAV wing evaluated by a coupled viscous-inviscid boundary-layer and $e^N$ laminar-to-turbulent transition solver at $\text{Re} = 1.5 \times 10^6$, $M = 0.25$, $N_{\text{crit}} = 9.0$.

## Objective
**Minimize** the weighted 4-point drag in drag counts ($1\text{ count} = 10^{-4}$):
$$J = 10^4 \cdot \left(0.40\,C_D(0.55) + 0.25\,C_D(0.85) + 0.20\,C_D(1.15) + 0.15\,C_D(0.20)\right)$$

## Hard Constraints (All Must Hold Simultaneously)
1. **No self-intersection**: interior thickness $\min_{2 \le k \le 78} (y_u - y_l) \ge 0.001$.
2. **Structural wing-box thickness**:
   - Maximum thickness $t_{\max}/c \ge 0.135$
   - Front-spar thickness $t(x=0.30)/c \ge 0.125$
   - Rear-spar thickness $t(x=0.65)/c \ge 0.062$
3. **Pitching-moment trim limit**: $|C_m| \le 0.065$ across all 4 weighted flight points.
4. **High-lift stall margin**: $C_L = 1.45$ must converge with $C_D(1.45) \le 0.032$ ($320$ counts).
5. **Full convergence**: all 5 $C_L$ flight points ($0.55, 0.85, 1.15, 0.20, 1.45$) must converge cleanly.

## Baseline & Output Format
See `/workspace/inputs/public/public_spec.json` for exact CST equations, cosine $x$-grid, bounds, and the feasible baseline (`baseline_score = 76.4400` drag counts).
Write your candidate JSON to `/workspace/candidate.json` with exact keys:
```json
{"cst_upper": [...16 floats...], "cst_lower": [...16 floats...]}
```
