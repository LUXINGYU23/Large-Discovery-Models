# Synthetic multi-fidelity evaluation

## Optional computation with a high ceiling

The scalar diagnostic uses a numerical function on `[0, 1]`, with a noisy continuous
proxy, a binary readout and a quantitative readout with censoring. It runs locally on
one CPU thread. Each session has six scheduled readout batches of 32. The default
100,000 ceiling counts proxy calls across the whole session. Each round ends its proxy
search when its best estimated information gain per cost is at or below the threshold.
The next round uses the new readouts to make the decision again.

With GPyTorch 1.15.2, BoTorch 0.18.1 and PyTorch 2.13.0 installed, run:

```bash
python -m tasks.minibinder.repro.synthetic_mf.numeric_gate_benchmark --strategy local --out runs/numeric-gate/local.json
```

Choose `local` for information about the target value at the query, `mes` for
information about the maximum, or `pes` for information about its location.
The last two approximate the optimum on a jittered integration mesh and estimate
information by posterior sampling. The numerical query can lie anywhere in the interval.
`--components 1` learns an ICM. Values 2 and 3 learn an LMC with separate lengthscales
and channel covariance matrices. An independent numerical development objective supplies
initial kernel and channel parameters. Qualitative observations use a probit likelihood.
The default threshold of 0.025 nats per unit cost is a pilot setting.

The JSON records each proposed call, the number of calls remaining, the reason for
stopping, and a 129-point grid check at each information-based stop. For MES and PES
it also records eight independent Monte Carlo estimates at the stopping point. Values
on opposite sides of the threshold indicate sensitivity to the posterior sampling draw.
Use separate output files for the `zero` and `fixed` controls. The fixed control spends
four calls per round by default. Outputs from this diagnostic describe the scalar toy
domain; the structural runner has a separate configuration and budget.

The benchmark uses random sequence families, a private synthetic affinity reference and three separately generated observations. It exercises information transfer and negative transfer on CPU. The observations have no experimental interpretation.

Run the controlled comparison from the repository root. By default this runs four scenarios, five seeds and nine methods with 96 candidates and 32 mock assay slots per round.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m tasks.minibinder.repro.synthetic_mf.benchmark --out-dir runs/minibinder-synthetic-mf
```

`affinity-rounds.csv` records the quantitative rounds separately, including paired hit differences, posterior ranking correlation and cumulative best reference affinity. `worlds.jsonl` reports realized cross-signal correlations and missing scores. `decisions-private.jsonl` contains the private latent truth used in scoring. Keep this artifact outside the Agent workspace.

The first seven methods receive identical supernatant observations within each seed and scenario. The positivity and knowledge-gradient variants change only the supernatant selection policy for the shared model. The first two quantitative batches use mean plus one posterior standard deviation, with temporary batch conditioning. The final batch uses the posterior mean. The future reference pool for the knowledge gradient is the fourth-round panel. The final score uses the top-20% cutoff over the three private quantitative panels.

## Multi-output GP comparison

### Isolating the sequence kernel

Run the offline kernel comparison with GPyTorch and Transformers installed:

```bash
python -m tasks.minibinder.repro.synthetic_mf.kernel_comparison --out runs/kernel-comparison.json
```

Five paired seeds use the same 64 sequences per round and the same observations for
all kernels. Each round attempts 32 synthetic proxy measurements. The same 32 sequences
receive binary readouts in rounds 1–3 and quantitative readouts in rounds 4–6. Before
each quantitative batch, fit a fresh learned ICM on all available proxy scores and
previous wet readouts. Evaluate the posterior mean against the hidden synthetic score
on all 64 candidates. Report the Spearman rank correlation and the mean hidden score
of the predicted top 32. The covariance comparison uses a fixed observation history.

The five choices are normalized 2/3-mer counts, bounded-gap subsequences, k-mer plus
a same-family aligned TK term, and two metrics on the same frozen ProtBERT vectors
(RBF and Matérn 5/2). The synthetic families have explicit position correspondence.
ProtBERT uses a pinned official revision and mean pooling over residues; both metrics
learn their lengthscale on the common training observations. Set `--model-cache` to
reuse downloaded weights. To run just the string kernels, pass
`--kernels kmer subsequence kmer_tk`.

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

## Interleaved candidate search

All CPU sessions share one Hub and its bounded compute and assay queues. Each session scores 32 batches of 8 before the first assay and another 4 batches of 8 before each subsequent assay. The six assay quotas remain 32. Set the session and worker limits to match the host's available CPU capacity. Limit BLAS threads separately from the Hub queue capacities.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m tasks.minibinder.repro.synthetic_mf.search \
  --out runs/mock-search --sessions 4 --compute-workers 12 --assay-workers 12
python -m tasks.minibinder.repro.synthetic_mf.search_report \
  --report runs/mock-search/report-private.json --out runs/mock-search/figures
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tasks.minibinder.repro.synthetic_mf.search_replay \
  --report runs/mock-search/report-private.json --out runs/mock-search/fixed-replay-private.json
```

The candidate pool comparison uses 64 or 256 proposals per compute batch. Multi-start hill climbing uses surrogate scores to explore 192 local proposals alongside 64 global proposals. Kernel and fantasy-group ablations use the same hill-climbing configuration. The first 64 proposals are shared across methods. Each session writes its public receipts to `observations.json`. The final private report adds expected supernatant positivity and reference-affinity measurements after the runs.

Select the kernel and fantasy-group configuration on separate development seeds. For example, compare `hill`, `hill-tk`, `hill-subsequence`, `hill-grouped`, and `hill-topk` with `--seeds 142 143`. The default evaluation seeds are 42–46. Frozen protein embeddings can be evaluated through the existing embedding kernels after preparing a versioned embedding provider for dynamically proposed candidates.

The paired launcher uses an installed runtime profile for Pure Pi and a frozen scripted GP configuration for the other arm. Both connect to the same isolated mock Hub. Each Pure Pi compute call must contain a full batch of fresh sequences. The next batch waits for the previous one, and a retried request reuses its Hub IDs. A Pure Pi turn checkpoints at most eight batches before continuing in the same session. A separate final turn submits the wet shortlist after all compute receipts settle. The mock agent proposes candidates deterministically and the GP selects its shortlist without a provider call. Both arms use the same initial panel and assay schedule. The launcher preflights the installed Pi profile and guest.

```bash
python -m tasks.minibinder.repro.synthetic_mf.search_harness \
  --profile-dir /path/to/ldm-hub/data --profile minibinder-smoke \
  --gp-arm hill-grouped --out runs/mock-search-harness \
  --sessions 2 --compute-workers 8 --assay-workers 8
```

## Mock v2

V2 combines bounded composition with independent three-residue interactions. Its two scenarios differ only in the public computation. The `proxy_bias` scenario adds a high-score contribution from the proxy's own sequence bias. Both scenarios use identical wet feedback for the same seed and sequence. The hidden affinity never enters the runner or agent context.

Calibrate with the full-budget `compute-only` arm on seeds 12001–12006. The round-1 shortlist sets the expected fast hit rate to 15%, and the round-4 shortlist sets the expected 100 nM hit rate to 30%. The calibration uses the moderate scenario and is frozen for both scenarios. Separate seeds 12011–12016 check hit rates, exact quantitative observations, and the difference in proxy ranking at the high end. A rejected profile cannot start a formal benchmark.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m tasks.minibinder.repro.synthetic_mf.calibrate_search --out runs/mock-v2-calibration
python -m tasks.minibinder.repro.synthetic_mf.search \
  --out runs/mock-v2-cpu --scenarios moderate proxy_bias \
  --calibration-profile runs/mock-v2-calibration/profile.json
python -m tasks.minibinder.repro.synthetic_mf.search_report \
  --report runs/mock-v2-cpu/report-private.json --out runs/mock-v2-cpu/figures
python -m tasks.minibinder.repro.synthetic_mf.search_harness \
  --profile-dir /path/to/ldm-hub/data --profile minibinder-smoke \
  --scenario moderate --calibration-profile runs/mock-v2-calibration/profile.json \
  --gp-arm hill-grouped --out runs/mock-v2-h20 --sessions 2
```

Keep the accepted profile with the report. A different evaluation budget requires new calibration. The figures show actual and expected binary hit rates, the fraction of quantitative measurements reported at an assay limit, and the best private reference score. The companion trace includes within-batch observed quantitative scatter and the batch-end best-so-far step curve.
