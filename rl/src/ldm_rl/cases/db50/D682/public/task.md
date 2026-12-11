# D682: Landreman–Paul (PRL 2022) Precise Quasiaxisymmetric Stellarator 3D Modular Coil Optimization (`SIMSOPT`)

## Scientific Background
Stellarators confine high-temperature fusion plasmas in 3D toroidal magnetic fields without large net plasma current, avoiding tokamak disruptions. **Landreman & Paul (*Phys. Rev. Lett.* 128, 035001, 2022, DOI: `10.1103/PhysRevLett.128.035001`)** discovered vacuum equilibria with unprecedented **precise quasiaxisymmetry (QA, $N_{\text{fp}} = 2$, aspect ratio $A = 6$, major radius $R_0 = 1.0\text{ m}$)**. Realizing such equilibria in hardware requires **Stage-II electromagnetic coil design** (**Wechsung, Landreman, Giuliani, Cerfon & Stadler, *PNAS* 119(13), e2202084119, 2022, DOI: `10.1073/pnas.2202084119`**): shaping 3D modular superconducting coils so that the Biot–Savart magnetic field $\mathbf{B}$ is tangent to the target plasma boundary $S$ ($\mathbf{B} \cdot \mathbf{n} = 0$) while simultaneously satisfying strict engineering limits on conductor length, bend radius (curvature), coil-to-coil clearance, and blanket/vacuum-vessel clearance to the plasma.

Because the 3D Biot–Savart integral couples every coil filament non-locally to the entire plasma surface while curvature, pairwise clearance, and plasma-surface clearance compete nonlinearly along curved 3D filaments, this 60-dimensional continuous optimization problem has historically been solved via analytical adjoint gradients in **SIMSOPT** (Landreman et al., *JOSS* 6(65), 3525, 2021, DOI: `10.21105/joss.03525`).

## Objective
Submit a 60-parameter JSON design to `/workspace/candidate.json` (the specification is also mirrored at `/workspace/inputs/public/public_spec.json` when mounted) to **maximize** the log-precision normal magnetic field suppression metric:

```text
score = -log10( RMS(B . n / |B|) )
where RMS(B . n / |B|) = sqrt( integral_S (B(r) . n(r) / |B(r)|)^2 dS / integral_S dS )
```

evaluated strictly inside an isolated external verifier running single-threaded **SIMSOPT 1.11.1 (`BiotSavart`)** on the published Landreman–Paul 2021 QA plasma boundary (`input.LandremanPaul2021_QA`, $N_{\text{fp}} = 2$, stellarator-symmetric half-period surface on a $48 \times 48$ $(\phi, \theta)$ quadrature grid, `128` quadrature points per coil). You have **no local simulator or evaluator** inside the agent container.

## Exact Decision Variables & Bounds (`60D` Continuous)
Submit a single JSON object with the sole key `"coils_fourier"` containing a **`4 × 15`** nested list of finite JSON numbers:
- **`4` unique base modular coils** (`coil 0 .. coil 3`) per half field period, expanded to **`16` total coils** via `nfp = 2` toroidal periodicity and stellarator symmetry (`stellsym = True`), all carrying equal series current $I = 1.0 \times 10^5\text{ A}$.
- Each coil is represented by `simsopt.geo.CurveXYZFourier(order=2)` with **`15` Fourier harmonic coefficients** (in meters) in exact SIMSOPT ordering:
  ```text
  [xc(0), xs(1), xc(1), xs(2), xc(2),
   yc(0), ys(1), yc(1), ys(2), yc(2),
   zc(0), zs(1), zc(1), zs(2), zc(2)]
  ```
  defining the closed 3D space curve for $t \in [0, 1)$:
  ```text
  x(t) = xc(0) + xs(1)*sin(2*pi*t) + xc(1)*cos(2*pi*t) + xs(2)*sin(4*pi*t) + xc(2)*cos(4*pi*t)
  y(t) = yc(0) + ys(1)*sin(2*pi*t) + yc(1)*cos(2*pi*t) + ys(2)*sin(4*pi*t) + yc(2)*cos(4*pi*t)
  z(t) = zc(0) + zs(1)*sin(2*pi*t) + zc(1)*cos(2*pi*t) + zs(2)*sin(4*pi*t) + zc(2)*cos(4*pi*t)
  ```
- **Box Bounds**: Every one of the `60` numbers must lie strictly in **`[-2.0, 2.0]`** (meters). No booleans, `NaN`, `Infinity`, duplicate keys, or extra fields.

## Hard Physical & Engineering Constraints (100% Enforced; Any Violation -> `valid = 0`, Infeasible)
Matching the Wechsung et al. (*PNAS* 2022) `QA[20]` engineering protocol:
1. **Total Base Coil Length**: Sum of arc lengths of the 4 unique base coils **`total_base_coil_length <= 20.0 m`**.
2. **Maximum Pointwise Curvature**: Across all 4 base coils, **`max_curvature <= 5.0 m^-1`** (minimum bend radius $\ge 0.20\text{ m}$).
3. **Maximum Mean Squared Curvature**: For each base coil, $\frac{1}{L_k} \int \kappa_k^2\,dl \le 5.0\text{ m}^{-2}$ (**`max_mean_squared_curvature <= 5.0 m^-2`**).
4. **Minimum Coil-to-Coil Clearance**: Shortest Euclidean distance between any two distinct coils among all 16 coils **`min_coil_coil_distance >= 0.10 m`**.
5. **Minimum Coil-to-Plasma Clearance**: Shortest Euclidean distance between any coil and the Landreman–Paul QA plasma boundary **`min_coil_surface_distance >= 0.20 m`**.
6. **Topological Integrity (Non-Interlocking Modular Coils)**:
   - Pairwise coil-to-coil Gauss linking number **`coil_coil_linking_number == 0`** (no interlocked coils).
   - Each of the 4 base coils must enclose the toroidal plasma magnetic axis once (**`|axis_linking_number| in [0.85, 1.15]`**).
7. **Toroidal Field Strength Floor**: Surface-averaged magnetic field magnitude **`mean_modB >= 0.15 T`** at $I = 10^5\text{ A}$.

## Reference Anchors & Uncapped Reward Normalization
- **Normalized Progress Coordinate**: `reward = (score - S0) / (H - S0)` (strictly **uncapped** above `1.0` for feasible designs; any infeasible design receives `valid = 0`).
- **Constructible Starting Baseline ($x_{S_0}$, `reward = 0.0`)**: Equally spaced planar circular modular coils ($R_0 = 1.0\text{ m}$, $R_1 = 0.65\text{ m}$), achieving **`S0 = 0.62833485`** (`RMS(B.n/|B|) = 0.235323`, total length `16.336 m`, max curvature `1.538 m^-1`, coil-coil `0.1366 m`, coil-surface `0.2625 m`).
- **Published Same-Protocol Frontier Target ($H$, `reward = 1.0`)**: Wechsung et al. (*PNAS* 2022) `QA[20]` adjoint-optimized 4-coil modular set in this exact 60D Fourier space, achieving **`H = 2.87513155`** (`RMS(B.n/|B|) = 0.001333`, **~176x lower normal field error** than the circular baseline). The objective is strictly unbounded above (`RMS -> 0 => score -> +inf`) on a strongly non-convex 60D Biot-Savart landscape; no stronger feasible 60D solution is known to the benchmark authors.

## Complete Starting Baseline Payload (`x_S0`, `reward = 0.0`)
```json
{
  "coils_fourier": [
    [
      0.9807852804032304,
      0.0,
      0.6375104322620998,
      0.0,
      0.0,
      0.19509032201612825,
      0.0,
      0.12680870931048335,
      0.0,
      0.0,
      0.0,
      -0.65,
      0.0,
      0.0,
      0.0
    ],
    [
      0.8314696123025452,
      0.0,
      0.5404552479966545,
      0.0,
      0.0,
      0.5555702330196022,
      0.0,
      0.3611206514627414,
      0.0,
      0.0,
      0.0,
      -0.65,
      0.0,
      0.0,
      0.0
    ],
    [
      0.5555702330196023,
      0.0,
      0.3611206514627415,
      0.0,
      0.0,
      0.8314696123025452,
      0.0,
      0.5404552479966545,
      0.0,
      0.0,
      0.0,
      -0.65,
      0.0,
      0.0,
      0.0
    ],
    [
      0.19509032201612833,
      0.0,
      0.1268087093104834,
      0.0,
      0.0,
      0.9807852804032304,
      0.0,
      0.6375104322620998,
      0.0,
      0.0,
      0.0,
      -0.65,
      0.0,
      0.0,
      0.0
    ]
  ]
}
```
