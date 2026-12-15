## Black-box external evaluation run

Optimize this fixed scientific design problem within four CPU cores, 8 GiB RAM, and 1,800 seconds per round. **No local ground-truth evaluator or physics/chemistry/biology simulator is available inside the agent container.** Every submitted candidate is evaluated exclusively by the isolated external Harbor verifier (`environment_mode = "separate"`, `--network none`), which runs the official deterministic evaluator and returns the objective score and diagnostic metrics.

Use domain knowledge, the problem specification below (also mirrored below when mounted), any prior-round feedback supplied by the multi-round harness, and local Python modeling (`numpy`, `scipy`, `pandas`, `scikit-learn`) to construct and write your candidate to `/workspace/candidate.json` (or `/workspace/candidates/` when running in multi-candidate mode).

# Shorten a gas-chromatography separation while preserving peak spacing on five setups

Propose one oven-temperature method that elutes a 22-solute test mixture sooner across five published instrument/column combinations. A short method can merge neighboring peaks, especially when oven ramps, thermal lag and column batch change. Your deliverable is the temperature program itself. The public projection checks every pair of adjacent predicted peaks separately on each setup.

## Experimental basis

The panel comprises six alkyl acetates, nine 2-alkanones and seven phenones (compounds 1–22 of Boswell et al., 2012). All experimental runs used a nominal 30 m DB-5MS UI column at 50 kPa constant inlet pressure. Three column batches were run on an HP 5890; the study also used an Agilent 7890A and a Thermo Trace GC Ultra. Each setup was calibrated on 25 different n-alkanes at four original heating rates. All 506 measured target retention times from 23 external experimental programs were available for public assessment, including three nonlinear programs on HP batch A. the published literature citations links and fingerprints the original experimental tables, explains how to identify the matching runs and specifies reuse terms.

## Submit the oven program

Write `/workspace/candidate.json`, a regular UTF-8 JSON file of at most 8192 bytes. Its only property is `segments`, a list of one to five heating ramps. Every entry has exactly three finite JSON numbers, `end_C`, `rate_C_per_min` and `hold_min`. The oven always starts at 60 °C and holds for five minutes. For each entry it heats at the indicated rate to a strictly higher temperature and holds there. Rates range from 6.5 to 52 °C/min inclusive. Optional intermediate holds range from zero to 15 minutes inclusive. The final entry must end at exactly 320 °C with a 15-minute hold. Total oven time, including the initial and terminal holds, may be at most 60 minutes. Segment durations must be representable as distinct numeric times. Additional fields, duplicate keys, or per-compound/per-instrument override values are invalid. Each setting is shared by every solute and each of the five setups.

A published fast linear method illustrates the file format. Its narrowest modeled peaks violate the gap requirements.

```json
{"segments":[{"end_C":320,"rate_C_per_min":52,"hold_min":15}]}
```

## Running a search and retaining a submission

Initialize a feasible submission before running a longer search. Write your own schedule to `/workspace/proposal.json`, then check and save it if feasible:

```bash
```

The historical three-ramp reference earns zero reward. Develop and evaluate your own schedules. The method you propose must be written to disk while your session is active.

Submit your candidate to `/workspace/candidate.json`; the external Harbor verifier runs the official evaluator after submission.

## Objective and public scoring

Minimize `worst_last_elution_min`, the largest modeled final retention time over the five setups. For each setup, sort the 22 retention times and find the minimum adjacent gap in seconds. The gap must meet the observed minimum for that setup’s original 6.5 °C/min run plus 0.75 s. The allowance rounds up the largest gap prediction discrepancy in the 23 published runs (0.743 s). The five required gaps in model order are 18.33, 18.39, 18.51, 18.75 and 18.75 s. The public model uses measured isothermal log10(k) curves, a first-order oven response and a temperature-dependent mobile-phase transit time. The flow integral reaches one when a solute elutes. The deterministic evaluator uses a 0.00625 min midpoint time step and allows a 1e-7 s numerical tolerance on the guards. These are peak center time gaps; peak widths and physical resolution were not measured for this panel. A newly proposed method earns a model-based score. Its performance still requires a bench experiment.

A valid submission that passes all five peak-spacing guards is feasible and scored by its worst-case final elution time (`worst_last_elution_min`, minimize). The output reports the total oven cycle separately from the last peak.

## Constructive Starter Baseline ($x_{S_0}$, $r = 0$)
The verified feasible starting design below anchors `r = 0` under the Discovery-Bench v2.0 Baseline-seeded DMTA protocol (also mirrored under `starter_baseline_candidate` in `/workspace/inputs/public/public_spec.json` when mounted):
```json
{
  "segments": [
    {
      "end_C": 116.64648869695291,
      "rate_C_per_min": 51.99955185307572,
      "hold_min": 3.0303680055792714
    },
    {
      "end_C": 146.28205320900733,
      "rate_C_per_min": 8.88444133709138,
      "hold_min": 2.2057399227930374
    },
    {
      "end_C": 320.0,
      "rate_C_per_min": 10.311376690017674,
      "hold_min": 15.0
    }
  ]
}
```
