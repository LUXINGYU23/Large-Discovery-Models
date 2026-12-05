# Synthetic multi-fidelity evaluation

The benchmark uses random sequence families, a private synthetic affinity reference and three separately generated observations. It exercises information transfer and negative transfer on CPU. The observations have no experimental interpretation.

Run the controlled comparison from the repository root. By default this runs four scenarios, five seeds and nine methods with 96 candidates and 32 mock assay slots per round.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m tasks.minibinder.repro.synthetic_mf.benchmark --out-dir runs/minibinder-synthetic-mf
```

`affinity-rounds.csv` records the quantitative rounds separately, including paired hit differences, posterior ranking correlation and cumulative best reference affinity. `worlds.jsonl` reports realized cross-signal correlations and missing scores. `decisions-private.jsonl` contains the private latent truth used in scoring. Keep this artifact outside the Agent workspace.

The first seven methods receive identical supernatant observations within each seed and scenario. The positivity and knowledge-gradient variants change only the supernatant selection policy for the shared model. The first two quantitative batches use mean plus one posterior standard deviation, with temporary batch conditioning. The final batch uses the posterior mean. The future reference pool for the knowledge gradient is the fourth-round panel. The final score uses the top-20% cutoff over the three private quantitative panels.

## Multi-output GP comparison

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m tasks.minibinder.repro.synthetic_mf.multioutput_benchmark --out-dir runs/minibinder-mogp
```

This comparison includes independent, calibrated, fixed ICM, learned ICM, and LMC with two and three kernel components. All methods share the candidate pools, compute-score availability and the three fixed fast-assay batches. Quantitative acquisition uses batch UCB in rounds 4–5 and the posterior mean in round 6. The primary outcome is the mean hidden-reference percentile of the selected sequences **within their own round's candidate pool**.

Learned models fit unit-diagonal output correlation matrices using regularized Laplace marginal likelihood. The three LMC scales are the first, second and fourth entrywise powers of the same k-mer covariance. Scale weights start equal and are learned on the probability simplex. The likelihood supports binary, Gaussian and censored observations, including assays on disjoint sequences. Training takes the mean evidence over separate development worlds. Validation picks the shrinkage from `1, 8, 32` by held-out quantitative predictive loss, using only fast and compute feedback at prediction time. The development worlds use 48 candidates and 16 assay slots per round. Their seeds are disjoint from the 96-candidate, 32-slot evaluation worlds.

The development profile is pooled across scenarios and serves as a frozen prior in round 4. Rounds 5–6 update each learned model using the quantitative feedback available before that round, shrinking correlations towards the development profile. `calibration.json` records the development profiles and validation trials. `paired-rounds.csv` reports per-world paired differences, fit times and Spearman correlation. `summary.csv` aggregates those results by scenario and round. `affinity-decisions-private.jsonl` holds selected IDs, output matrices and hidden references for audit.

## Standard-runner acceptance with scripted Pi tools

On Linux with Python task dependencies and Node installed, run the HTTP workflow in a fresh directory.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m tasks.minibinder.repro.synthetic_mf.smoke --out-dir runs/minibinder-synthetic-agent
```

The smoke runs the normal Minibinder runner twice with 32 slots per round. The LDM run delegates final wet selection to the scheduled acquisition. The scripted pure-agent run supplies the shortlisted IDs directly. Each run exercises candidate registration, a private simulation tool socket, the actual Pi extension registration, dry-job caching, next-round prefetch while wet receipts are pending, and HTTP lab callbacks. A script replaces the model in this smoke. The independent mock-lab process supplies the synthetic assay results.

The simulation ledger stores candidates, cache entries and the score snapshot used in each round. A job returns `pending`, `completed`, `unavailable` or `failed`. A repeat uses the same job ID. On restart the runner reuses frozen snapshots and confirmed receipts. The scope of the cached result is the target, sequence and simulation configuration. The benchmark's hidden reference is never returned by the tool. The tool extension entry is `resources/harness/simulation.mjs`. The mock adapter calls the synthetic scorer through the `SimulationTools` evaluator interface.
