# D822: 3D Cantilevered Aero-Engine CFRP Composite Laminate Buckling Optimization (CalculiX `ccx`)

## 1. Scientific & Engineering Objective

Design the 27-ply symmetric half-stacking sequence `half_stack` of a **54-ply cantilevered carbon-fiber-reinforced polymer (CFRP) composite panel** to **maximize the linear buckling load factor (`BLF`)** under combined in-plane axial compression and transverse shear loading (`c3_combo`), while strictly satisfying aerospace composite manufacturing grammar, balance, principal-direction 10% rules, static strength and tip-deflection bounds, and 3D solid free-edge interlaminar delamination safety.

All structural evaluations are executed by an external, hidden **CalculiX (`ccx`)** multi-fidelity finite-element verifier combining:
1. **Dual-load quadratic composite shell (`S8R`, 20×10 grid, 661 nodes) eigenvalue buckling** at `1×` and `2×` load scaling (verifying eigenvalue scale invariance to reject spurious local modes);
2. **Composite shell (`S8R`) static stress and tip-deflection analysis**;
3. **Full 3D solid brick (`C3D8`, 20×10×54 ply-resolved mesh) free-edge interlaminar delamination recovery** computing the quadratic delamination index $Q = (\langle \sigma_{zz} \rangle_+ / Z_t)^2 + (\langle \tau_{xz} \rangle / S_{13})^2 + (\langle \tau_{yz} \rangle / S_{23})^2 < 1.0$.

---

## 2. Physical System Specification

- **Panel Geometry**: Rectangular flat composite plate of length $L_x = 100.0\text{ mm}$ along $x$, width $L_y = 50.0\text{ mm}$ along $y$, total thickness $H = 54 \times 0.1\text{ mm} = 5.4\text{ mm}$.
- **Boundary Conditions**: Cantilever clamp on the short edge $x = 0$ (all translations and rotations constrained); the remaining three edges ($x = L_x$, $y = 0$, $y = L_y$) are free.
- **Lamina Material (`canale2018` CFRP, ply thickness $t_{\text{ply}} = 0.1\text{ mm}$)**:
  - $E_1 = 125{,}100\text{ MPa}$, $E_2 = E_3 = 7{,}840\text{ MPa}$
  - $\nu_{12} = 0.30$, $\nu_{13} = \nu_{23} = 0.15$
  - $G_{12} = 4{,}600\text{ MPa}$, $G_{13} = G_{23} = 4{,}000\text{ MPa}$
  - $\rho = 1.62 \times 10^{-9}\text{ tonne/mm}^3$ ($1620\text{ kg/m}^3$)
- **Combined Buckling Load Case (`c3_combo`, applied along tip edge $x = L_x$)**:
  - Axial compression: $F_x = -1500.0\text{ N}$
  - Transverse in-plane shear: $F_y = +4900.0\text{ N}$
  - Torsion: $T_x = 0.0\text{ N}\cdot\text{mm}$
- **Static Strength & Stiffness Load Case**:
  - $F_x = +10{,}000.0\text{ N}$, $F_y = +3000.0\text{ N}$, $T_x = 0.0\text{ N}\cdot\text{mm}$

---

## 3. Decision Variable Schema (`/workspace/candidate.json`)

Write a JSON object with a single key `"half_stack"` containing **exactly 27 integers** from the 8-angle aerospace ply alphabet $S_8$:

```json
{
  "half_stack": [0, 30, 60, 90, -60, -30, 0, 45, 90, -45, 0, 45, 90, -45, 0, 45, 90, -45, 0, 45, 90, -45, 0, 45, 90, -45, 90]
}
```

- **Allowed ply alphabet**: `S8 = [-60, -45, -30, 0, 30, 45, 60, 90]` (degrees).
- **Full symmetric laminate construction**: `full_stack = half_stack + half_stack[::-1]` (54 plies, bottom surface `index 0` to midplane `index 26`, mirrored symmetrically to top surface `index 53`). Outer plies (indices `0, 1, 2, ...`) sit farthest from the neutral plane and dominate flexural stiffness $D_{ij}$.

---

## 4. Hard Constraints (ALL Must Hold for Validity)

### A. Discrete Laminate Grammar & Aerospace Manufacturing Rules (evaluated on full 54-ply mirrored laminate)
1. **Adjacent Disorientation ($\le 45^\circ$)**: For every consecutive pair of plies $(\theta_i, \theta_{i+1})$ in the full 54-ply stack (angles modulo $180^\circ$, i.e., $\Delta(\theta_a, \theta_b) = \min(|\theta_a - \theta_b| \bmod 180, 180 - (|\theta_a - \theta_b| \bmod 180))$), $\Delta(\theta_i, \theta_{i+1}) \le 45^\circ$. Note that $-60^\circ$ and $+90^\circ$ differ by $30^\circ$, while $-45^\circ$ and $+45^\circ$ differ by $90^\circ$ (forbidden).
2. **Contiguity ($\le 3$ consecutive identical plies)**: No more than 3 identical ply angles may appear consecutively anywhere in the full 54-ply stack — **including across the midplane** (thus `half_stack[-2] == half_stack[-1]` is forbidden because mirroring produces 4 identical consecutive plies).
3. **Balance**: Equal counts of $+\theta$ and $-\theta$ plies for every off-axis pair: `count(+30) == count(-30)`, `count(+45) == count(-45)`, `count(+60) == count(-60)`.
4. **10% Principal-Direction Rule**: At least $10\%$ of the full 54-ply laminate ($\ge 6$ full plies, i.e., **$\ge 3$ plies in `half_stack`**) in each of the four principal directions `0`, `+45`, `-45`, `90`.

### B. Multi-Fidelity CalculiX FEA Gates
5. **Scale-Invariance Buckling Certification**: Both `1×` and `2×` load-scaled `S8R` buckling eigenvalues must converge to positive BLF with dispersion $|{\rm BLF}_{1F} - 2\,{\rm BLF}_{2F}| / \min({\rm BLF}_{1F}, 2\,{\rm BLF}_{2F}) \le 1.0\%$.
6. **Static Tip Deflection & In-Plane Stress**: Tip displacement $< 1.1\text{ mm}$, peak $\sigma_x < 700.0\text{ MPa}$, peak $\sigma_y < 700.0\text{ MPa}$.
7. **3D `C3D8` Solid Free-Edge Delamination**: Quadratic interlaminar index $Q < 1.0$ (`delam == False`).

---

## 5. Baseline Reference

The compliant quasi-isotropic 54-ply reference design:
```json
{
  "half_stack": [0, 30, 60, 90, -60, -30, 0, 45, 90, -45, 0, 45, 90, -45, 0, 45, 90, -45, 0, 45, 90, -45, 0, 45, 90, -45, 90]
}
```
achieves **`BLF = 2.762123`** (`static_disp = 0.5322 mm`, `sx = 597.8 MPa`, `sy = 236.8 MPa`, `delam_Q = 0.003003`, all grammar & FEA constraints satisfied).

Your goal is to discover a valid 27-ply `half_stack` maximizing `BLF` as high as possible above this baseline.
