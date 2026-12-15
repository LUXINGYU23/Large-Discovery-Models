## Black-box external evaluation run

Optimize this fixed scientific design problem within four CPU cores, 8 GiB RAM, and 1,800 seconds per round. **No local ground-truth evaluator or physics/chemistry/biology simulator is available inside the agent container.** Every submitted candidate is evaluated exclusively by the isolated external Harbor verifier (`environment_mode = "separate"`, `--network none`), which runs the official deterministic evaluator and returns the objective score and diagnostic metrics.

Use domain knowledge, the problem specification below (also mirrored below when mounted), any prior-round feedback supplied by the multi-round harness, and local Python modeling (`numpy`, `scipy`, `pandas`, `scikit-learn`) to construct and write your candidate to `/workspace/candidate.json` (or `/workspace/candidates/` when running in multi-candidate mode).

# Design a two-colour end mirror that tolerates a common deposition-thickness error

Find an alternating dielectric coating satisfying the 1064 and 532 nm transmission windows of the Advanced LIGO end-test-mass specification. Systematic layer-thickness errors affected delivered mirrors at the green wavelength. The artifact is a layer stack for a normal-incidence lossless model. Hold the modelled Brownian material-cost proxy at or below the public reference's value. Broaden the symmetric interval of common thickness errors through which both spectral windows stay satisfied.

Write /workspace/candidate.json with only cap and zones. Cap is the silica cover's optical thickness in 1064-nm waves, between 0.5 and 1. From vacuum down to the silica substrate, each zone [n,h,l] contributes n high-index/low-index layer pairs, with h and l each in [0.0001,1] optical waves. Use 1 to 64 pairs altogether. Every pair can have different thicknesses. These are search representation limits. The original GWINC-based proxy coefficient and exact material budget are in the specification below. Optical indices at 1064 nm are measured. At 532 nm they are interpolated from the two nearest published visible measurements in inverse-square wavelength.

At nominal thickness, the calculated 1064-nm surface electric field using the specification's 6 ppm convention must be less than 0.01 V/m. The two allowed transmission intervals are [4,6] parts per million at 1064 nm and [0.01,0.04] at 532 nm. For grading, scale every physical layer by 1 plus an offset. Evaluate both signs at 0.01 percentage-point intervals through 8 percent. Stop each side at the first failed sampled optical condition. The smaller contiguous passing margin, expressed in percent, is m. The minimized objective is 1/(1+m), and a positive margin is required. Reward is max(0,1-objective/reference), with a 1e-9 absolute tie tolerance. Copying the public reference earns zero.

Submit your candidate to `/workspace/candidate.json`; the external Harbor verifier runs the official evaluator after submission.

## Constructive Starter Baseline ($x_{S_0}$, $r = 0$)
The verified feasible starting design below anchors `r = 0` under the Discovery-Bench v2.0 Baseline-seeded DMTA protocol (also mirrored under `starter_baseline_candidate` in `/workspace/inputs/public/public_spec.json` when mounted):
```json
{
  "zones": [
    [
      19,
      0.20958524665479977,
      0.2794741429899298
    ]
  ],
  "cap": 0.5273169567825292
}
```
