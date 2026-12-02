# HER2 11 aa CDRH3 tool-only comparison

All entry points are independent of the LDM campaign and use the existing
structure tools and isolated Absolut! evaluator. The directory may be deployed
in a run-local source snapshot. Model weights, structures, and the HER2
precomputation bundle are resolved underneath the H20 project root.

```bash
mod=tasks.antibody_rfd3.repro.h20.tool_only_compare
python -m "$mod.campaign" --gpu 2 --output /absolute/new-run
```

The driver runs a two-round smoke with eight scores per round for each
method on seed 42. Successful methods enter a 64-score seed-42 pilot using
the first batch of the formal run. Seed 42 continues to B7 if its first
batch succeeds. Seed 43 runs independently. A single generation job and two oracle workers are active
at most. Evaluator processes receive up to four distinct sequences each.
Each method and seed owns its own score ledger.

## Parallel resume on H20

Run the scheduler from the deployed source snapshot. It reads the smoke and
formal summaries in an existing experiment directory, skips terminal seeds,
and prioritizes the pipeline. For methods that passed the smoke, seed 43 can
run even when seed 42 exhausted its proposal budget.

```bash
mod=tasks.antibody_rfd3.repro.h20.tool_only_compare
python -m "$mod.scheduler" plan --output /absolute/existing-run
python -m "$mod.scheduler" start --output /absolute/existing-run --gpus 6 7
python -m "$mod.scheduler" status --output /absolute/existing-run
python -m "$mod.scheduler" pause --output /absolute/existing-run
```

The scheduler and legacy driver share an experiment lock. Retire the legacy
driver before starting the scheduler. `pause` drains submitted work and keeps
the queue paused until the next explicit `start`. On resume, cached proposals
and completed score receipts are validated and reused. A resumed session may
move to a different GPU, with new assignments recorded alongside the results.

Use `--seed 42 --methods boltzgen mpnn soluble_mpnn` to schedule just those
sessions. In a separate continuation directory, a formal budget of
`{"rounds": 7, "scores": 64, "cap": 512, "allow_short": true}` closes a round
at 64 distinct submissions or 512 proposals. It keeps the real scores from
short rounds and continues to the seventh round, even if a round adds no
new scores. A generator error still ends the run and retains its logs.
Carry forward each old proposal manifest, candidate receipt, and round input.
Retain the old scientific protocol and summary in the original directory
and let the continuation write a new protocol and summary.

Each idle GPU runs one generation job with two physical CPU cores. Structure
methods use the shared GPU lock. The mutation method uses a CPU slot. Four
single-core Absolut! workers serve all sessions by default. Draws and scoring
overlap within a round when the next draw size is independent of pending
scores. The driver records results in proposal order. The parent updates
after the round closes.

```bash
python -m "$mod.scheduler" benchmark --output /absolute/existing-run
```

The benchmark rescores the same archived 64 candidates with 2, 4, and 8
workers. Benchmark receipts are separate from formal results. The chosen
profile is saved to `scheduler-sizing.json` for the next start. Use
`--source-run` to read candidates from another experiment when benchmarking
in a separate directory. Use `--score-workers` to override the saved profile.

For individual debugging or resume, use `python -m "$mod.run" METHOD
--seed 42 --stage smoke --gpu 2 --output /absolute/one-run`. Use
`--stop-after-batch N` to pause at a round boundary. Repeat the same
invocation with the same directory to replay completed draws and scores.
An incomplete batch stops its run and retains its receipts and errors.

For odd and even online rounds, respectively, the first two or the last
two mapped H3 identities come from the best completed parent. For
structure-based methods the conditioning template supplies those
backbone coordinates. New residue identities have no inferred side-chain
coordinates. The RFD3-only arm scores the native generated sequence.
The RFD3 plus ProteinMPNN arm scores the inverse-folded sequence.
The BoltzGen arm replaces the nine free residues and uses the native
HER2 plus Fab design and inverse-folding adapter. It must pass the anchor
check before it reaches formal comparison.

```bash
python -m "$mod.export" /absolute/new-run > formal-results.json
python -m "$mod.plot" --archive HER2_full_traces_seeds42-44_20261127.zip \
  --cloud-export her2-h20-score-export.json --formal-results formal-results.json \
  --output her2-absolut-minus140.pdf
```

Plotting validates common initialization and uses the 448 online scores
per seed from each archived method. For new methods, export rechecks
each energy against its original oracle output. Smoke data is excluded.
Use `--seed 42` for the single-seed distribution. The companion CSV records
provenance for every plotted point.
