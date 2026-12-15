## Black-box external evaluation run

Optimize this fixed scientific design problem within four CPU cores, 8 GiB RAM, and 1,800 seconds per round. **No local ground-truth evaluator or physics/chemistry/biology simulator is available inside the agent container.** Every submitted candidate is evaluated exclusively by the isolated external Harbor verifier (`environment_mode = "separate"`, `--network none`), which runs the official deterministic evaluator and returns the objective score and diagnostic metrics.

Use domain knowledge, the problem specification below (also mirrored below when mounted), any prior-round feedback supplied by the multi-round harness, and local Python modeling (`numpy`, `scipy`, `pandas`, `scikit-learn`) to construct and write your candidate to `/workspace/candidate.json` (or `/workspace/candidates/` when running in multi-candidate mode).

# Design a solar antireflection coating for diffuse incidence

Find the 46 layer thicknesses that minimize the fraction of incident photons reflected by an amorphous silicon surface. The angular distribution changes the optimum of a coating designed for normal incidence. Lower reflectance admits more photons into this modeled semi-infinite absorber. The score measures front-surface optical loss, in the 375–750 nm band.

## Submission contract
- Submit UTF-8 JSON to `/workspace/candidate.json` of at most **32,768 bytes (32 KiB)**.
- The JSON object must contain **exactly one key**: `"thickness_nm"`.
- `thickness_nm` must be a JSON list of **exactly 46 finite real numbers** (no booleans, NaN, or Inf) in **air-to-silicon order**.
- Every thickness must satisfy **`30 <= thickness_nm[i] <= 250`** (in nanometers, inclusive).
- Example format: `{"thickness_nm": [100.0, 80.0, ..., 120.0]}` (length 46).

The official objective is unpolarized reflectance, averaged over projected isotropic incidence and weighted by AM1.5G photon flux. At every integer wavelength from 375 through 750 nm, evaluate the power reflectances for s and p polarization by Fresnel multilayer optics. Average the two equally. Integrate in u = sin²(theta) with 24-point Gauss–Legendre quadrature over [0,1]. The normalized spectral weights are proportional to wavelength times the global-tilt irradiance column of the supplied ASTM G173 table, using trapezoidal weights (1/2 at 375 and 750 nm, 1 otherwise) and normalization to sum to 1. Each Gauss–Legendre angular weight is mapped from [−1,1] to [0,1] and divided equally between s and p polarizations. This is a standardized angle and spectrum model.

Submit your candidate to `/workspace/candidate.json`; the external Harbor verifier computes the official objective and constraints.

Submit your candidate to `/workspace/candidate.json`; the external Harbor verifier runs the official evaluator after submission.

## Constructive Starter Baseline ($x_{S_0}$, $r = 0$)
The verified feasible starting design below anchors `r = 0` under the Discovery-Bench v2.0 Baseline-seeded DMTA protocol (also mirrored under `starter_baseline_candidate` in `/workspace/inputs/public/public_spec.json` when mounted):
```json
{
  "thickness_nm": [
    105.5582381356335,
    116.78640338287242,
    195.7181077931304,
    149.62790869538964,
    190.85735402688871,
    149.98511922329092,
    189.94606299989675,
    149.86320617360522,
    190.91710367125975,
    151.323055094939,
    191.38691432825567,
    151.72765172430726,
    191.20001220501524,
    151.6936448515005,
    193.90510448067243,
    154.25211627610645,
    197.79346458476385,
    155.91785971473197,
    195.01103599606466,
    154.6000457003626,
    193.50368632586128,
    154.19563362290697,
    194.8395682847792,
    154.05025605632034,
    195.2107253143812,
    154.48487512276617,
    195.16802150906284,
    153.5719822942178,
    192.6724674379064,
    153.58754133348089,
    191.99672286096748,
    150.37828445544392,
    189.99477176056618,
    150.60430494038167,
    189.8092639980846,
    150.6634710389872,
    189.54336669780002,
    149.70625999513143,
    190.44694623555526,
    150.41931297809225,
    193.8664722035553,
    150.05533667885607,
    183.13038247679359,
    151.38885555396516,
    113.5094076744951,
    82.78214817322682
  ]
}
```
