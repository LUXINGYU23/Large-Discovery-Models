## Black-box external evaluation run

Optimize this fixed scientific design problem within four CPU cores, 8 GiB RAM, and 1,800 seconds per round. **No local ground-truth evaluator or physics/chemistry/biology simulator is available inside the agent container.** Every submitted candidate is evaluated exclusively by the isolated external Harbor verifier (`environment_mode = "separate"`, `--network none`), which runs the official deterministic evaluator and returns the objective score and diagnostic metrics.

Use domain knowledge, the problem specification below (also mirrored below when mounted), any prior-round feedback supplied by the multi-round harness, and local Python modeling (`numpy`, `scipy`, `pandas`, `scikit-learn`) to construct and write your candidate to `/workspace/candidate.json` (or `/workspace/candidates/` when running in multi-candidate mode).

# Improve a daytime radiative-cooling coating

Design a planar dielectric coating on opaque bulk silver that rejects sunlight while radiating into the clear-sky infrared transmission windows. Submit a layer sequence and its physical thicknesses. The objective is the net radiative heat flux per unit projected area with the surface and atmosphere both at 300 K. The streams below come from Mohammad Asif Zaman's published design and reference spectra. Raman et al. demonstrated the application with a real photonic cooler; prospective submissions here receive a modeled W/m² score.

## Coating design

Write /workspace/candidate.json as a JSON object with one key, layers, containing 1 to 7 objects. Order them from incident air down to bulk silver. Each object has exactly a material string and a finite floating-point or integer thickness_nm. Allowed loss-bearing dielectrics are Al2O3, HfO2, SiC, SiO2, SiN, MgF2 and TiO2. Material identity selects the complete wavelength-dependent optical constants in the public files. The substrate and exterior medium are fixed. Every coating layer thickness must be between 70 and 3,990 nm inclusive. The total coating thickness cannot exceed the 11,675.132 nm used by the source Taguchi design. Adjacent repeats, including the one in the author's design, are evaluated as specified.

```sh
```

## Scoring

The primary native metric is net cooling power in W/m², thermal emission minus atmospheric back-radiation minus absorbed sunlight. Both linear polarizations contribute equally. The evaluator computes coherent planar-film reflections at each wavelength and incidence angle, with zero transmission through the semi-infinite silver backing. Directional emissivity and absorptivity both equal one minus the calculated reflectance. The diffuse thermal terms are integrated over the sky hemisphere. The incoming sunlight is normal to the coating with the direct-plus-circumsolar reference spectrum, column 4 in the authors' solar table.

Two fully public evaluations share the physical boundaries, measured/tabulated optical constants, atmospheric model and band limits. The original protocol samples 0.40–18.00 μm at 0.05 μm spacing and 201 zenith angles from 0° to 90°. The second repeats the solar integral with a 0.005 μm step, so an apparent improvement confined to the coarse grid earns no reward. Interpolation is piecewise linear in the original material tables. The constant-temperature reference sky model uses the authors' zenith transmittance raised to 1/cos(theta), with their prescribed zero-transmittance gap and zero continuation outside the tabulated atmospheric bands. The high-resolution solar grid ends at 4.05 μm, beyond the last source solar entry at 4.00 μm, after which the irradiance is zero.

For each grid, the verifier reports the net power and its increase over the frozen incumbent in reference_metrics.json. The reward is the smaller of the two fractional improvements, clipped to [0,1]. Each grid's denominator is the attainable-power upper bound for an ideal passive angular emitter minus the incumbent's net power on that grid. The bound integrates the thermal contribution at emissivity one and solar absorption zero. Its use for normalization makes no assertion that this set of materials can attain it. All submitted stacks use identical design constraints. The result also includes separate radiated, sky, and solar powers. The per-grid comparison metrics remain informative even when the reward is clipped to zero.

Your budget is 1,800 s on four CPU cores with 8 GiB RAM. Independent verification has 300 s. The finite wavelength band, catalog dispersion, perfectly planar layers, opaque bulk backing and single reference sky define this computational comparison. No local weather, fabrication error, convection, or field temperature measurement is included.

## Constructive Starter Baseline ($x_{S_0}$, $r = 0$)
The verified feasible starting design below anchors `r = 0` under the Discovery-Bench v2.0 Baseline-seeded DMTA protocol (also mirrored under `starter_baseline_candidate` in `/workspace/inputs/public/public_spec.json` when mounted):
```json
{
  "layers": [
    {
      "material": "MgF2",
      "thickness_nm": 2902.2
    },
    {
      "material": "TiO2",
      "thickness_nm": 1764.224
    },
    {
      "material": "MgF2",
      "thickness_nm": 577.836
    },
    {
      "material": "MgF2",
      "thickness_nm": 1632.708
    },
    {
      "material": "SiN",
      "thickness_nm": 391.636
    },
    {
      "material": "SiO2",
      "thickness_nm": 2370.452
    },
    {
      "material": "MgF2",
      "thickness_nm": 2036.076
    }
  ]
}
```
