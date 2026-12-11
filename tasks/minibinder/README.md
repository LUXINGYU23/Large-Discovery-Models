# Minibinder assay contract and sequence models

## 查看已结束的实验

Hub 可按服务器数据库路径只读链接历史 session，不需要重新启动原 Agent 或 BO 进程：

```bash
ldm-hub --url http://127.0.0.1:46151 sources link historical \
  --db /absolute/path/to/hub.sqlite3 --session session-id --state completed
```

随后在看板「对比分析」勾选 `historical::session-id` 与当前实验。同一协议的上清标签和纯化回执可同图比较。省略 `--session` 链接全库；`sources list/show/unlink` 管理来源。`--state` 是操作者对历史终态的明确声明，源库已保存终态时可省略。详见 [Hub 历史数据库操作与 H20 验收](../../docs/ldm-hub.md#用-cli-链接历史数据库)。

## Sequence BO with a selectable scoring backend

Use the standard task runner for all sequence BO arms:

```bash
python scripts/run_ldm_tts.py config/minibinder/sequence_bo.yaml --set args.out-dir=runs/tk-local-42
```

Change settings with `--set args.NAME=VALUE`. Give each session its own output directory.

For the 4000:1 comparisons, use `config/minibinder/mfkg.yaml` or
`config/minibinder/mfmes.yaml` with `--set args.quantitative-cost=4000
--set args.compute-cost=1 --set args.mf-ratio-threshold=1`, plus the installed
Hub, target, initial sequences, and a unique campaign/output directory.
The cost ratio and stopping threshold are independent parameters. Decisions test
`C_quantitative * G_compute - threshold * C_compute * G_quantitative` and propagate
numerical uncertainty with the same threshold. Both values appear in the frozen
run configuration and decision log; plots read the actual threshold from that log.

| Setting | Values |
| --- | --- |
| `backend` | `mock` (local synthetic readouts, default) or `prodigy` (installed Hub, public ipSAE and simulated assays from hidden PRODIGY) |
| `bo-kernel` | `kmer_tk` (default), `kmer`, `subsequence`, `protbert_rbf`, `protbert_matern52` |
| `bo-components` | 1 for learned ICM; 2 or 3 for LMC |
| `compute-policy` | `zero`, `fixed`, `adaptive` (default) |
| `compute-acquisition` | `mfkg`, `mfmes` (cost-referenced information strategies); legacy `local`, `mes`, `pes` |
| `fixed-per-round`, `information-threshold`, `compute-ceiling` | Default 4 fixed attempts, 0.025 nats per unit cost, 100,000 attempts per session |
| `model-cache`, `encoder-device` | ProtBERT cache directory and encoding device |
| `bo-search` | `sequence` (default, discrete local sequence search), `panel` (archived finite-panel comparisons) |
| `bo-acquisition-optimizer` | `discrete_local` (default): 64 global proposals plus at most 192 local 1–2-position mutations; `relaxed_lbfgs` for historical reproduction |
| `bo-restarts`, `bo-maxiter` | Used only by `relaxed_lbfgs`: 4 restarts and 30 iterations |
| `bo-search-lengths` | New global restarts rotate over `[40,60,80,100]`. Initial sequence lengths are also searched. Any configured integer length in 40–100 is accepted |
| `bo-fit-steps`, `bo-entropy-samples` | 80 variational ELBO training steps and 512 posterior draws for MES/PES |
| `bo-compute-workers`, `bo-wet-group` | 1 outstanding compute request by default; wet batches use groups of 4 with temporary conditioning |
| `compute-cost` | Positive expected cost per public calculation, default 1 normalized cost unit |
| `quantitative-cost` | Cost of the hypothetical quantitative reference, default 1000; set 4000 for the 4000:1 comparison |
| `mf-ratio-threshold` | Positive, finite threshold for MF-KG and MF-MES, default 1. Continue when `(G_compute / compute-cost) / (G_quantitative / quantitative-cost)` exceeds it with numerical verification |
| `bo-prior-pkd`, `bo-prior-correlation` | Cold-start quantitative mean 6 and channel correlation 0.1. These are declared priors pending quantitative data |

The runner prints the resolved settings, saves them to `sequence-bo-config.json` and
writes each round's proxy attempts, stop reason and assay receipts in
`sequence-bo-result.json`. Sequence search starts from 64 synthetic sequences or
the supplied initial sequences. Each search adds decoded proposals. `panel` mode
retains the historical finite-panel comparison.
Each round selects its assay and quota from the schedule and can select candidates
without a proxy result. For `kmer_tk`, normalized 2/3-mer count vectors supply the
global cosine kernel. Aligned candidates in the same family additionally receive
`0.5 * exp(-fraction_of_mismatched_positions / lengthscale)`, with learned positive
lengthscale. Same-length substitutions inherit their parent's explicit positional
mapping. Cross-family pairs use the global term. Supply verified alignment metadata
when claiming a shared backbone family.

GPyTorch fits the variational posterior and ICM/LMC parameters by ELBO with Adam.
Acquisition optimization defaults to bounded discrete hill climbing on legal sequences. The explicit `relaxed_lbfgs` option retains the historical amino-acid-logit relaxation.
Hard decoding is followed by a fresh acquisition evaluation. The hard value controls
dispatch. `last_search` records relaxed and decoded values. Search is heuristic and
its stop reason states that this search found no sequence above threshold.

`local` uses Gaussian mutual information about the same sequence's quantitative
latent value. `mes` and `pes` use posterior samples and a dynamically refreshed set
of sequence-space maximizers and global proposals to approximate the optimum.
MES quantizes sampled maxima. These approximations have finite search and Monte
Carlo error. A session's worker count does not change the per-request threshold.
Pending public evaluations use posterior-mean conditioning before the next proposal.

Wet batches select supernatant positivity or quantitative UCB, with quantitative
posterior mean in the final round. Groups receive mean fantasies before reranking.
The binary group update uses expected probit Fisher information at the latent mean.
The mean and covariance conditioning are temporary. Only returned valid readouts
enter ELBO training. Different assay types may measure the same sequence; each
assay type deduplicates its own submissions across rounds. Failures consume attempts.

`sequence-bo-progress.json` saves sequences, visible training data, pending lists,
each round's learned correlations, hard search diagnostics and completed rounds.
`hub-status.json` maintains a heartbeat and consumed request IDs. Fresh output
directories protect previous runs. Automatic checkpoint resume is not implemented
for the new sequence optimizer; retain the directory and Hub database on interruption.

To run with Hub-owned structure prediction and hidden PRODIGY, use the same YAML
on the Hub host. Supply the installed Hub URL, target name, panel file, and a fresh
session ID and output directory. For example, with the deployment values in environment variables:

```bash
python scripts/run_ldm_tts.py config/minibinder/sequence_bo.yaml \
  --set args.backend=prodigy --set "args.hub-url=$HUB_URL" \
  --set "args.target-construct=$TARGET" --set "args.candidates=$PANEL_FILE" \
  --set "args.campaign-id=$SESSION_ID" --set "args.out-dir=$RUN_DIR"
```

The initial input is a JSON array of `candidate_id` and `sequence` objects. Optional
`round` defaults to 1. Newly generated sequences are submitted directly to Hub.
Hub predicts or reuses the structure and performs the requested scoring. Optional
historical `experiment_id` and `structure_id` fields are validated against their
target, sequence and profile fingerprint. For the aligned TK term, pass the existing
`--features` sidecar with `scaffold_id` and `alignment`. Without an explicit mapping
the global k-mer term applies. The simulated assay routes must allow on-demand
folding (`require_cached_structure=false`) so a zero-public-compute session can
submit its wet batch. Such internal folding is accounted as assay execution and
does not reveal ipSAE to the optimizer.

The Hub must have a target-specific public ipSAE route and hidden PRODIGY routes
for the scheduled assays, with the same structure profile and the requested assay
seed. The BO policy receives the public compute score and typed assay receipts.
`hub-readouts.json` records each request's provider, execution ID and cache hit.
Raw private scores stay in the Hub's oracle store; private grading is a post-run step.

H20 acceptance on 2026-12-09 used the standard runner and installed structure
providers. A zero-public-compute session completed one supernatant and one
quantitative assay. A fixed-compute session completed two ipSAE calls and both
assay types. All six Hub requests succeeded. The run is archived at
`/Aidata/shared/ldm/antibody-poc/runs/minibinder-gp-seed42-20261209-135138/`.
Its `gp-icm-local-seed42` session uses learned ICM, `kmer_tk`, local mutual
information, a 100,000-attempt ceiling, and the default 0.025 threshold. The
initial 0.1 correlation and pKD mean 6 are cold-start assumptions. The threshold
has not been calibrated on a separate PRODIGY development set. Initial sequences
have independent positional-lineage mappings; same-length descendants inherit
their parent's residue correspondence. This metadata describes positional
ancestry, and structural conservation requires separate validation.

## LDM Hub

The independent [LDM Hub](../../docs/ldm-hub.md) is the current live dashboard and
evaluation router. Start it outside the repository, then connect runners with
`--hub-url`, or create sessions from its UI/CLI. Computation and assay requests
share the experiment API. Hub supports arbitrary batch sizes, optional shared
measurements, and platform-controlled mock providers. The six-round/32-slot
examples below are reproducible legacy presets, not platform limits.

The research harness can call `predict_complex` (ESMFold2),
`predict_affinity` (PRODIGY), and `simulate_binding` (formal ipSAE scoring)
through the same Hub. The first two return auxiliary evidence. The formal score
enters the model snapshot. See [tool routing and deployment](../../docs/ldm-hub.md#工具请求-api).

The task connects a candidate panel to the shared asynchronous LDM controller and Experiment Service. The default schedule uses three rounds of qualitative supernatant assays followed by three rounds of quantitative purified-sample affinity assays, with 32 distinct sequences per round. A sequence can have any integer length from 40 to 100 and use any of the 20 standard amino acids. The construct identifies the assay under a fixed task. The model takes the sequence as its design variable. Structural and novelty checks are upstream panel responsibilities.

## Model selection over a candidate panel

The model-enabled mock uses the same runner, Experiment Service and typed receipts as the fixed-panel run. From the repository root of a Linux environment with the task dependencies installed, run the following command.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 scripts/run_ldm_tts.py config/minibinder/model_mock.yaml \
  --set "args.out-dir=$PWD/runs/minibinder-model-mock"
```

`args.schedule` points to a JSON array of `{"assay":"supernatant_binding","quota":32}` entries in round order. [The six-round schedule](../../config/minibinder/six_round_schedule.json) provides the current experiment configuration. The selector ranks eligible sequences for the assigned assay, using earlier rounds' valid observations. The campaign waits for the current round to settle before starting the next. Any submitted sequence occupies one slot, including a sequence later marked as a QC failure. Panel sequences and IDs are unique across rounds. With `args.model-config`, each round may supply more candidates than its quota. With fixed-order dispatch, each round supplies exactly its quota.

`args.model-config` points to a JSON settings file. `model` accepts `independent`, `calibrated`, or `shared`.

| Model | How it uses feedback |
| --- | --- |
| `independent` | A Bernoulli GP classifier for supernatant labels and a separate GP regressor for affinity |
| `calibrated` | The same classifier and an affinity GP with a regularized compute-score mean. Calibration starts after two distinct scores have paired exact affinity feedback. Missing scores use the calibrated intercept. |
| `shared` | A shared latent sequence GP plus observation-source residual GPs. The three `transfer` loadings are in supernatant, affinity and compute order. Their values and signs specify the prior correlation. |

All variants use Bernoulli likelihood for valid supernatant labels, and Gaussian or interval likelihood for purified affinity on the \(pK_D\) scale. Pending, expression failure, QC failure and unquantifiable results remain in the experiment history and do not become training labels. At each round boundary the selector ranks by posterior mean plus `beta` times posterior standard deviation on the scheduled output's latent scale. The default `beta` is 1. A zero-affinity-history round can use transfer in the shared model. The other variants use their affinity prior until quantitative measurements become available.

`kernel` accepts `kmer` (cosine similarity of normalized k-mer counts), `embedding_rbf` (RBF on frozen embeddings), `kmer_tk` or `embedding_tk` (add a Hamming exponential term only within the same explicitly aligned scaffold). The last two use the global kernel alone when a scaffold alignment is unavailable.

`args.features` accepts JSON with a `source` string and a `sequences` object keyed by canonical sequence. Each entry can carry a finite `compute_score`, an `embedding` vector, or the pair `scaffold_id` and `alignment`. Use one embedding dimension and one frozen model/version throughout a panel. Use `-` for alignment gaps and a common column map within each scaffold. Omit unavailable scores. The embedding kernels require vectors for all candidates. The bundled mock generates synthetic sequences, embeddings and optional scores. Its hash-based measurements serve to check the workflow.

`summary.json` reports each round separately, including first-round affinity cold start, exact and censored counts, and the best exact affinity where available. The `decisions` table in `controller.sqlite3` records the assigned assay, posterior scores and training counts. For a later comparison, use the same panel, seeds, assay schedule and budget across configurations and report the first quantitative round separately. Real compute scoring and the reference oracle enter once the simulation integration is available.

## 1. Start the service and issue requests

Run these examples from the repository root on H20 with Python 3.12 and the shared runner dependencies. The automatic dry run uses a deterministic mock oracle.

```bash
python3 scripts/run_ldm_tts.py config/minibinder/mock.yaml \
  --set "args.out-dir=$PWD/runs/minibinder-dry"
```

For mock HTTP receipts, set the same absolute `RUN_DIR`, `CAMPAIGN_ID` and `MINIBINDER_TOKEN` in the service and runner shells. Use a fresh directory for a new campaign. Start the service in one shell.

```bash
export RUN_DIR=/Aidata/shared/ldm/antibody-poc/runs/minibinder-manual-mock
export CAMPAIGN_ID=minibinder-wp01
python3 -m tasks.minibinder serve --run-dir "$RUN_DIR" --backend mock
```

Start the runner in the other shell after the service writes `endpoints.json`.

```bash
python3 scripts/run_ldm_tts.py config/minibinder/mock.yaml \
  --set "args.out-dir=$RUN_DIR" --set "args.campaign-id=$CAMPAIGN_ID" \
  --set args.backend=mock --set args.embedded=false \
  --set args.wait-seconds=null
```

Both service listeners bind to loopback. On restart the service reuses the stored ports by default. Resume an interrupted campaign with the same arguments and run directory. For a real lab panel, set the backend to `wet` in both commands and supply the runner with an explicit `args.target-construct` and `args.candidates` JSON path. Export `MINIBINDER_TOKEN` in both shells. The candidate file is an array of objects containing `sequence`, `round` and an optional `candidate_id`.

## 2. List requests and submit one receipt

Once the runner issues requests, fetch the pending list for the active round. Match the lab report to the `sample_id` in that list. The Experiment Service can show `RUNNING` while waiting for a lab result.

```bash
LAB_URL=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["lab_url"])' "$RUN_DIR/endpoints.json")
ROUND=1
curl --fail-with-body -sS -H "Authorization: Bearer $MINIBINDER_TOKEN" \
  "$LAB_URL/v1/lab-requests?campaign_id=$CAMPAIGN_ID&round=$ROUND"
```

Save one receipt object as `receipt.json` and submit it. The examples below use mock IDs. Set both IDs to the values returned for your pending sample and use that sample's assay.

```bash
curl --fail-with-body -sS -H "Authorization: Bearer $MINIBINDER_TOKEN" \
  -H 'Content-Type: application/json' --data-binary @receipt.json \
  "$LAB_URL/v1/lab-results"
```

### Complete JSON receipts

The examples show a valid supernatant negative, an exact affinity, an affinity bound, and a QC failure, in that order. Use one object for `curl`. Save the array as `receipts.json` for batch import. Submit each receipt once its sample has been issued.

```json
[
  {
    "experiment_id": "minibinder-wp01.d000002.s0",
    "sample_id": "minibinder-wp01.d000002.s0",
    "assay": "supernatant_binding",
    "outcome": "valid",
    "measurement": {"binding_detected": false},
    "report_ref": "reports/round-01.pdf"
  },
  {
    "experiment_id": "minibinder-wp01.d000098.s0",
    "sample_id": "minibinder-wp01.d000098.s0",
    "assay": "purified_affinity",
    "outcome": "valid",
    "measurement": {"kd": {"value": 12.4, "unit": "nM", "relation": "eq"}},
    "report_ref": "reports/round-04.pdf"
  },
  {
    "experiment_id": "minibinder-wp01.d000128.s0",
    "sample_id": "minibinder-wp01.d000128.s0",
    "assay": "purified_affinity",
    "outcome": "valid",
    "measurement": {"kd": {"value": 12.4, "unit": "nM", "relation": "gt"}},
    "report_ref": "reports/round-04.pdf"
  },
  {
    "experiment_id": "minibinder-wp01.d000097.s0",
    "sample_id": "minibinder-wp01.d000097.s0",
    "assay": "purified_affinity",
    "outcome": "qc_failed",
    "reason": "Reference control outside the accepted range",
    "report_ref": "reports/round-04.pdf"
  }
]
```

The third example means `K_D > 12.4 nM`. The supported bound operators are `lt`, `le`, `gt` and `ge`. A two-sided interval uses `{"kd":{"lower":10,"upper":20,"unit":"nM","relation":"interval"}}` as its measurement. An `expression_failed` or `not_quantifiable` receipt uses the same shape as the QC failure, with its own outcome and reason.

Optional `report_ref` holds a report identifier or path. Optional `details` holds additional fields such as lot, expression and purity. The service assigns the source from the run configuration. New receipts return HTTP 201 after durable storage. Identical resends return HTTP 200 and the original receipt time. An unknown experiment returns 404, a mismatched sample or assay returns 422, and a conflicting terminal receipt returns 409.

## 3. Preflight and import a batch

Use a JSON array of receipt objects or a CSV with one sample per row. Leave measurement columns empty for failures. `details_json` optionally holds the same object as `details` in JSON. The following CSV expresses the same four examples.

```csv
experiment_id,sample_id,assay,outcome,binding_detected,kd_value,kd_unit,kd_relation,kd_lower,kd_upper,reason,report_ref,details_json
minibinder-wp01.d000002.s0,minibinder-wp01.d000002.s0,supernatant_binding,valid,false,,,,,,,reports/round-01.pdf,
minibinder-wp01.d000098.s0,minibinder-wp01.d000098.s0,purified_affinity,valid,,12.4,nM,eq,,,,reports/round-04.pdf,
minibinder-wp01.d000128.s0,minibinder-wp01.d000128.s0,purified_affinity,valid,,12.4,nM,gt,,,,reports/round-04.pdf,
minibinder-wp01.d000097.s0,minibinder-wp01.d000097.s0,purified_affinity,qc_failed,,,,,,,Reference control outside the accepted range,reports/round-04.pdf,
```

Choose the CSV or JSON pair of commands. Preflight checks each receipt against the live run without writing it.

```bash
python3 -m tasks.minibinder import-results --run-dir "$RUN_DIR" --check-only receipts.csv
python3 -m tasks.minibinder import-results --run-dir "$RUN_DIR" receipts.csv

python3 -m tasks.minibinder import-results --run-dir "$RUN_DIR" --check-only receipts.json
python3 -m tasks.minibinder import-results --run-dir "$RUN_DIR" receipts.json
```

The importer prints the CSV line number or JSON array item number with each result. A nonzero exit means at least one row was rejected. Successful rows in an actual import are already stored. Fix the rejected rows, run preflight again, then replay the file. Previously accepted, identical rows return `duplicate`. If the new receipt conflicts with an existing terminal record, reconcile the source report and stored receipt before proceeding. The service preserves the first accepted record.

## 4. Generate, download and read the snapshot

On H20, generate a point-in-time HTML file for the campaign.

```bash
python3 -m tasks.minibinder dashboard --run-dir "$RUN_DIR" --campaign-id "$CAMPAIGN_ID"
```

From your local shell, use the same absolute H20 `RUN_DIR`. Set `H20_SSH_HOST` to your SSH login in `user@host` form and `H20_SSH_PORT` to your project SSH port.

```bash
scp -P "$H20_SSH_PORT" "$H20_SSH_HOST:$RUN_DIR/dashboard.html" ./minibinder-dashboard.html
```

In PowerShell, set the corresponding local variables and delimit the host variable before the colon.

```powershell
scp -P $H20_SSH_PORT "${H20_SSH_HOST}:$RUN_DIR/dashboard.html" .\minibinder-dashboard.html
```

Open the downloaded file in a browser. **Receipt saved** means the lab service has stored the return. **Ingested** means the LDM controller has added it to its observation history. A QC failure is included in `Ingested` and counted separately under `Non-valid`. A valid negative enters the numeric history as `binding_detected=0`. Exact affinity enters numeric history in molar units, while bounds and failures stay in typed receipt metadata.

Run the HTTP and restart acceptance checks with `python3 -m unittest -v tasks.minibinder.tests.test_procedure`. The tests use `curl` and preserve their run directories when `MINIBINDER_ACCEPTANCE_DIR` is set.

## Independent dashboard and experiment handoff

Use [LDM Hub](../../docs/ldm-hub.md) for current session monitoring and evaluations.
The runner no longer starts a live dashboard with `--dashboard-port`.
The Hub stays alive independently, accepts multiple registered sessions, and can
create or stop sessions from installed presets. External runners use `--hub-url`.

```bash
ldm-hub serve --data-dir /path/outside/repo/hub --port 52400
ldm-hub sessions create run-a --preset mock-ldm --rounds 2 --quota 4
```

Install the `[hub]` extra in a virtual environment on the **LDM execution device**.
Administrators SSH into that device and run `ldm-hub` there; their desktop only
opens the public dashboard and enters the configured credential. See the Hub
guide for listen address, public origin, credentials and port configuration.
Mock availability is part of the versioned route configuration, with no dedicated
dashboard toggle. Apply a suitable configuration before creating a mock-scored run.
The live preset leaves real computation unconfigured. Stopping a session preserves
accepted experiment requests and their eventual results.

`export-cro` and `import-cro` are compatibility command names for the Hub API;
use the new Hub arguments, not the old per-service campaign/manifest arguments:

```bash
python -m tasks.minibinder export-cro --batch-id batch-a --experiment-id run-a.d000001.s0 --plate96 --preview
python -m tasks.minibinder import-cro results.csv --batch-id batch-a --check-only
python -m tasks.minibinder import-cro results.csv --batch-id batch-a --commit
```

Batches have arbitrary size. Optional 96-well layouts span multiple plates.
Deduplication shares one measurement among compatible requests without topping up
shortlists. Per-candidate `conditions` and optional `repeat_id` can be included in
candidate-panel JSON. Requests with undeclared conditions are not merged.

The feedback contracts and CRO column parsers are reused by the Hub. The old
`run-oracle`, local fast cache and CRO Python helpers remain for isolated WP03
regression/reproduction; they are not the Hub execution or handoff path.
`reconcile-cro` is a legacy fixed 3-by-32 reproduction command, not a prerequisite
for Hub export. See [feedback/README.md](feedback/README.md).

Select a round, assay or status to filter the live table. Open a pending sample to enter a receipt. The browser updates progress every five seconds and distinguishes stored receipts from observations ingested by LDM. Dry oracle results appear with their own source.

Use the current-round CSV or JSON template to get the pending IDs. Complete the outcome and measurement fields, then paste the text or upload the file. The preview resolves each `sample_id` or `experiment_id` within the current session. When both are present, they must agree. Click confirm to submit the acceptable rows. The server rechecks each row at submission and reports saved, duplicate or rejected. Correct rejected rows and preview again. The same typed measurements and receipt rules apply to browser, CLI and `curl` submissions.

Run `python3 -m unittest -v tasks.minibinder.tests.test_live_dashboard` to check dashboard HTTPS authentication, manual submission, CSV preview and commit, ID mismatches and restart persistence.

### Stop or resume a session

The runner owns the live dashboard. Stop a foreground runner with `Ctrl+C` in its launch terminal. Closing the browser leaves the session running.

For a background session, find the process listening on its H20 dashboard port, then verify that the process is for your run directory before sending `SIGTERM`.

```bash
DASHBOARD_PORT=52306
ss -ltnp "sport = :$DASHBOARD_PORT"
read -rp 'Runner PID: ' RUNNER_PID
ps -p "$RUNNER_PID" -o pid,args
```

Once the command line shows the intended run directory, stop the verified process and check that the listener is gone.

```bash
if [[ "$RUNNER_PID" =~ ^[1-9][0-9]*$ ]]; then kill -TERM "$RUNNER_PID"; fi
ss -ltnp "sport = :$DASHBOARD_PORT"
```

Stopping the runner closes the dashboard and the LDM session. With `args.embedded=true`, it also stops the embedded lab and Experiment Service listeners. A separately started `python3 -m tasks.minibinder serve` process has its own lifecycle. Stop it in its own launch terminal or send `SIGTERM` to that service's verified PID when you want to close those listeners too.

Keep the run directory to retain saved receipts and observation history. Restart with the same campaign ID, run directory and task arguments to resume. To resume LDM without a live dashboard, omit `args.dashboard-port` from the runner command.

### Offline structure scoring

The [Changjiang Cup](https://aiprotein.sjtu.edu.cn/) describes ESMFold2 with
one seed, one sample, no templates and target-only MSA, followed by ipSAE. Keep the event's
prediction and scoring settings with each run. Supply explicit cutoffs from the
relevant protocol. The example below uses exploratory cutoffs.

Run from the repository root with a pinned copy of
[DunbrackLab ipSAE](https://github.com/DunbrackLab/IPSAE) that supports your
predictor:

```sh
python -m tasks.minibinder.core.structure_scoring \\
  --model boltz2 --model-version YOUR_MODEL_VERSION \\
  --structure model.cif --pae pae_model.npz --plddt plddt_model.npz --ipsae-script /path/to/ipsae.py \\
  --binder-chain B --target-chain A --pae-cutoff 10 --distance-cutoff 15
```

Select the chain IDs from the actual model. Score each pose separately.
Use native Boltz2 NPZ and CIF/PDB, AF3 full confidence JSON and CIF, or
AF2 JSON and PDB. For ESMFold2, prefer the native run directory shown below. Explicit inputs
can also use matched AF2-format JSON/PDB or the existing ESMFold2 converter’s
JSON paired with the original mmCIF. The branch's Boltz2 predictor entry point
is `tasks/antibody/tools/complex_screening/boltz.py`.

The report includes both directional ipSAE values, the upstream pair
maximum, LIS, pDockQ, pDockQ2 and per-chain Cα contact residue counts. Input hashes identify the exact artifacts
and scoring script. Compare model ranks on the same candidate panel and
retain the individual model reports. The scores describe structural
confidence and interface geometry. Experimental affinity is reported
separately by the assay workflow.

### Structure prediction followed by protein–protein affinity

Run the existing native predictor for one candidate–target complex, then pass
its successful run directory to the scorer. ESMFold2 uses the existing native
PAE converter with residue-order checks. Boltz2 reads all poses from its run
manifest and scores each pose individually.

```sh
python -m tasks.antibody.tools.complex_screening.esmfold2 \\
  --input complex.json --out esm-run --model-dir /path/to/esmfold2 --gpu 0

python -m tasks.minibinder.core.structure_scoring \\
  --model esmfold2 --model-version YOUR_MODEL_VERSION --prediction-run esm-run \\
  --binder-chain B --target-chain A --pae-cutoff 10 --distance-cutoff 15 \\
  --ipsae-script /path/to/ipsae.py \\
  --prodigy /path/to/prodigy --prodigy-version 2.5.1 --temperature-c 25
```

For Boltz2, use the existing `complex_screening.boltz` predictor and pass its
output directory with `--model boltz2`. For AlphaFold2/3, use the explicit
`--structure` and `--pae` arguments with the same PRODIGY flags.

[PRODIGY](https://github.com/haddocking/prodigy) is installed separately as
`prodigy-prot`. Its output provides per-pose predicted ΔG in kcal/mol and
predicted Kd in mol/L at the supplied temperature. Use identical chain pairs
and temperatures across the panel and preserve the relation between poses,
candidates and assay conditions. Treat these estimates as a computational
baseline and compare them with Carterra measurements before using them for
affinity decisions. Boltz2's own affinity head is specific to protein–small
molecule complexes.

### Target-only MSA and independent structure predictors

The competition screenshot specifies ESMFold2 with one seed, one sample, no
templates and MSA on the target only. To run that input policy, add the
following flags to the ESMFold2 command above:

```sh
--target-chain A --target-msa /path/to/target.a3m
```

Use a local A3M with the exact target construct in its first row. The runner
records its depth, chain ID and SHA-256. Keep the A3M, its database provenance
and all scoring settings with the run. Use the same target alignment and
query-only binder for cross-model comparisons. An exploratory homolog
alignment should be identified separately from any organizer-provided MSA.

For official AlphaFold 3, generate a native job with
`python -m tasks.minibinder.core.af3_input`, using `--name`, `--target`,
`--binder`, `--seed` and optional `--target-msa`. This emits one seed, disables
templates and paired MSA, and keeps the binder query-only. Run AlphaFold 3
with `--num_diffusion_samples=1` when matching the one-sample protocol. Score its
native mmCIF and full confidence JSON with `--model af3`.

For Protenix, use its native atom-confidence JSON with `--model protenix`
and pass the matching mmCIF. The scorer checks token-to-atom alignment through
the existing Protenix converter before calculating the same metrics.

When an experimental complex is available, add
`--dockq /path/to/DockQ --reference reference.pdb --reference-target-chain A
--reference-binder-chain D` for reference-based validation. The result
records the fixed chain mapping and reference hash, DockQ, interface RMSD,
ligand RMSD, native and non-native contact fractions, F1 and clashes.

### Cross-seed and cross-model pose agreement

For one candidate and target construct, pass a JSON array of objects with
`name`, `structure`, `target_chain`, and `binder_chain` to
`python -m tasks.minibinder.core.pose_agreement /path/to/poses.json`.
Relative structure paths resolve beside the manifest. Use one observed
target and binder sequence across all structures. The output reports
pairwise binder Cα RMSD after target alignment and Cα contact Jaccard.
An absent Jaccard value indicates that neither pose has a contact at
the chosen cutoff. Use geometry agreement alongside the individual ipSAE
reports. A reproducible pose can still disagree with experimental structure.

### Optional campaign feature export

Run `python -m tasks.minibinder.core.export_features` with `--panel`,
`--scores`, `--metric ipTM` or `--metric ipSAE`, and `--source`. The panel
uses the campaign candidate JSON format with explicit IDs. The score CSV
contains `candidate_id` and the selected score column for a single target
construct, predictor version and inference protocol. Record these in
`--source`. Save stdout and pass it as `args.features` with a model config.
Rows without a score leave that sequence's compute feature missing. The
exporter rejects duplicate IDs, duplicate canonical sequences and score IDs
outside the panel. Treat compute scores as optional model features while the
target-specific assay validation is pending.

### MF-KG / MF-MES：按定量收益决定是否计算

统一使用标准入口 `python -m ldm_tts.cli.runner config/minibinder/mfkg.yaml`；
将配置换为 `config/minibinder/mfmes.yaml` 即使用连续最优值熵搜索。
真实运行另传 `args.hub-url`、`args.target-construct`、`args.candidates`、
`args.features`、`args.out-dir`。Hub 负责结构预测和缓存，session 不加载评估模型。
配置默认 `backend=prodigy`，mock 仅用于显式指定的接口测试。

- 固定计算成本 1、定量成本 1000。比较 `1000 * G_compute - G_quantitative`，
  收益比大于 1 才继续计算；旧 `information-threshold` 对这两种策略不生效。
  定量参照是假想观测，不会实际送出定量请求；实际检测仍服从六轮外部计划。
- 学习 ICM（`bo-components=1`）或 LMC；每新增 8 条有效计算结果及下一轮开始时重拟合。
  GP 使用混合似然的变分 ELBO/Adam；序列采集默认使用离散多起点邻域搜索，旧 L-BFGS-B 松弛通过 `--bo-acquisition-optimizer relaxed_lbfgs` 显式启用。
  已回计算值先临时条件化，重拟合吸收后清除临时条件，避免重复计入。
- MF-KG 对精确、上界和下界回执分别积分，比较新观测后的最优推荐均值。
  MF-MES 使用高斯最大值约束近似和连续积分；量程外结果合并为删失事件，
  不使用旧的八档最大值离散化。动态代表点近似序列域的最优值，不提供全局收敛证明。
- `bo-events.jsonl` 区分 `decision`、`refit`、`request_submitted`、`request_completed`
  和 `wet_submitted`。只有 request 事件代表真实 Hub 调用。
  `decision` 包含两路收益、数值误差、成本比、相关矩阵、硬序列复算和搜索诊断。
  数值加密固定模型、pending、查询及代表点；默认采样 128→512→2048，
  积分节点 32→64→128。拟停止时另外进行独立搜索复核。
  `--mf-uncertain-policy midpoint`（默认）在仍跨阈值时采用点估计；
  `optimistic` / `pessimistic` 分别采用误差范围上端 / 下端。
  有限不确定性不再中断 session，日志不宣称全局收敛。
  `precision_refinement` 分开记录配对采样误差和积分误差。100,000 次保护上限单列原因。

新版通道协方差使用 `D R D`，序列核归一化为单位对角线。
无有效观测通道的实际相关系数和尺度固定为先验，首次有效回流（含合法定量界限）
后才开放学习。默认先验相关系数沿用 `--bo-prior-correlation 0.1`；
可用 `--bo-prior-matrix prior.json` 提供 C、B、Q 顺序的完整 3×3 相关矩阵，
例如 `[[1,0.2,-0.1],[0.2,1,0.1],[-0.1,0.1,1]]`。
启动时校验对称、单位对角线和正定下界，不会自动修正非法先验。
日志和结果记录 `separated-schur-v2` / `paired-refinement-fallback-v2`，
以及各分量的尺度、相关矩阵、开放通道、最小特征值和配置的变分 jitter。
旧模型参数不直接载入新版；复核使用公开观测重新拟合。正式比较另建 session。

标准 runner 示例（成本比仍可独立指定）：

```text
python -m ldm_tts.cli.runner config/minibinder/mfmes.yaml --set args.mf-uncertain-policy=midpoint --set args.quantitative-cost=4000 --set args.mf-ratio-threshold=1
```

上例还需与原部署一样提供 Hub、构建体及初始序列路径。

复算审计图：

```text
python -m tasks.minibinder.repro.mf_report RUN_DIRECTORY --output REPORT_DIRECTORY
```

两张图分别显示收益比与重拟合位置、实际计算请求数与湿实验交接位置。
`repro.mf_trial` 提供 H20 的独立 Hub、旧公开快照诊断、真实小试和标准 runner 启动助手；
其 `manifest.json` 显式记录原初始化、CPU/GPU、Hub 数据目录及配置，不把旧观测导入新试跑。

完成六轮后可在相同部署环境执行 `python -m tasks.minibinder.repro.mf_audit manifest.json`。
该只读审计要求 session 已完成，核对 192 条回执与模型台账，随后读取隐藏 PRODIGY
作事后评分，产物保存在运行根目录的 `evaluation-audit/`，不回流到模型或公开工具。
当前试跑及数值方法的完整记录见 [MF-KG / MF-MES 报告](../../docs/minibinder-mfkg-mes-report.md)。

### 离线前瞻：下一批与剩余六轮

同一标准 runner 支持 `args.bo-diagnostic=rollout`。此模式拒绝 `hub-url`，
不构造评分 provider、不注册 session、不读取隐藏 PRODIGY。现有线上运行不受影响。
输入为公开历史快照：`target_value_scale=absolute_pKd`、`sequences`、`history`、
可选 `features`（显式骨架／对齐映射）和下一轮 `round`。
`history` 行为 `[sequence_index, channel, value, lower, upper]`，通道顺序 C/B/Q。
上清为 0/1；定量为绝对 pKd，删失记录使用 NaN value 和对应界限。
可直接读取 `sequence-bo-progress.json`；复核早期历史时必须同时剔除未来观测和未来提出的序列。

PowerShell 示例（runner 的工作目录是 task 目录，数据路径使用绝对路径）：

```powershell
$repo = (Get-Location).Path
python -m ldm_tts.cli.runner config/minibinder/mfkg.yaml `
  --set args.bo-diagnostic=rollout `
  --set "args.rollout-snapshot=$repo/output/rollout-diagnostic/snapshots/kg-C0.json" `
  --set 'args.rollout-horizons=["next_batch","remaining_rounds"]' `
  --set 'args.rollout-sizes=[256,512,1024]' `
  --set 'args.rollout-paths=[8,32,128]' `
  --set args.quantitative-cost=4000 `
  --set "args.out-dir=$repo/output/rollout-diagnostic/reproduction"
```

多个快照可通过 `args.rollout-snapshot` 的 JSON 路径数组传入。
每个快照独立重新拟合公开历史，然后固定超参数。两条路径共享同一个序列代表集和联合潜变量样本：
直接继续送测，或先获得一次假想 C 回执再继续。后续不新增计算，固定走每轮 32 条的三快三慢策略。
下一批收益为该批最佳潜在 pKd；长前瞻收益为当前轮至第六轮所有送测序列的最佳潜在 pKd。
只有模拟标签／带界限的回执进入策略，潜变量仅用于事后计算终端收益。

Gaussian 条件化为精确更新；probit 与删失回执采用逐条矩匹配，回执按代表集索引排序。
代表集覆盖历史、后验均值／UCB 搜索及新生成序列，查询位置同时加入两条路径。
前瞻内部采用有限代表集上的选点近似，不能据此声称全空间最优或重现线上模型优化器状态。
根计算位置为 KG 搜索 4 条、定量均值搜索 2 条、新序列 2 条；去重不足时以新序列补齐并标注来源。

采样分为 8 条路径测速、32 条筛选，以及每种深度收益最高两个根动作的独立 128 条路径确认。
记录配对差值和标准误差，允许负收益；固定启发式策略不保证信息增益的决策收益非负。
成本 1/4000 只记账，不在此模式触发在线继续或停止。
输出 `rollout-results.json`、`report.md`、`rollout-diagnostic.png`。
图中置信区间仅反映蒙特卡洛误差，模型误差、矩匹配误差和代表集截断误差需单独看。
# 在线计算停止准则：KG／MES 与策略前瞻

统一入口配置 `config/minibinder/rollout.yaml` 使用 KG 搜索计算位置，以
`remaining_rounds` 决定是否实际调用 ipSAE。同一入口可切换：

```powershell
python -m ldm_tts.cli.runner config/minibinder/rollout.yaml --set args.backend=mock --set args.dry-run=true
# 实际结构评分还需指定现有 Hub、初始序列、特征及 task 构建体；不要另起评估器。
# --set args.compute-acquisition=mfmes
# --set args.compute-stop-rule=next_batch
# --set args.compute-stop-rule=mf_ratio
```

`mf_ratio` 沿用原计算／定量收益比；`next_batch` 比较下一批 32 条名单；
`remaining_rounds` 比较从当前轮到第六轮的全部后续名单。
后两种在旧 `--rollout-utility=best_pkd` 配置中的收益是名单中最佳**潜在 pKD 的期望**，并非最大后验均值。
两条路径分别为直接按固定策略继续，以及多获得一次计算观测后再继续；
前瞻内部不继续调用计算、不重拟合超参数，二元和检测界限采用矩匹配近似。

默认每单位计算成本要求 `--rollout-cost-threshold=0.01` pKD 的期望改善。
计算成本为 1 时，只有估计改善大于 0.01 才提交请求；计算与定量的 1:4000
成本比不重复乘入该门槛。0.01 是本次研究阈值，不是由经济成本唯一推导。
`--compute-ceiling=256` 是整个 Campaign 的保护上限，仍固定六轮各 32 条检测。

数值配置：`--rollout-stop-sizes 512 1024`，`--rollout-stop-paths 32 128 512`。
先筛选 8 个根动作，再用独立随机数复核前两名；误差区间跨过成本门槛时加密，
最高精度后按均值决定。拟停止前扩大代表集并独立搜索一次。
这些有限代表集是合法序列域的数值近似，不构成固定候选库，区间不含全局搜索误差。
合法序列无需先做计算即可送测，同序列可跨检测项目复用，同一项目内去重。

`bo-events.jsonl` 中 `rollout_search` 保存根动作与代表集，`rollout_precision`
保存配对路径差、标准误及精度阶梯，`rollout_decision` 保存成本惩罚、净收益与决定。
`compute_dispatch` 和原有 `request_submitted`／`request_completed` 才表示实际计算，
前瞻中的假想回执不会入 Hub、GP 正式历史或实验预算。
# 第六轮推荐：达标概率与悲观 fantasy

同一 sequence BO 入口支持 `--bo-final-policy`：

| 值 | 第六轮选择方式 |
|---|---|
| `mean`（旧配置默认） | 继续使用后验均值 |
| `hit_probability` | 按潜在定量亲和力的达标概率选择；不加入 fantasy |
| `pessimistic_hit` | 每次按达标概率选一条，加入悲观虚拟观测，再选下一条 |

默认 `--bo-hit-kd-nm=100`，对应潜在 pKD ≥7；
`--bo-pessimistic-quantile=0.1` 指定带定量观测噪声预测分布的第 10 百分位。
达标概率来自潜在亲和力后验，虚拟观测来自带噪预测；两者分别用于排名和条件化。
悲观值为 `mu + NormalQuantile(0.1) * sqrt(var + target_sd²)`，在固定超参数下同时更新均值和协方差。
它是组批内部的连续虚拟值，不裁到检测量程，不伪装为真实或模拟实验回执。

```powershell
# 先核对配置；正式运行另指定已有 Hub、task、初始名单和独立输出目录。
python -m ldm_tts.cli.runner config/minibinder/rollout.yaml --set args.backend=mock --set args.bo-final-policy=pessimistic_hit --set args.dry-run=true
```

前五轮不变。第六轮悲观组批强制每次一条，直到满足外部名额；
同项目不重复，跨检测项目仍可复用。Fantasy 不进入正式观测、训练集或预算。
`final_selection` 日志保存序列、次序、选择时均值/标准差/达标概率、悲观值，
以及不含组批 fantasy 的原始预测。评估名单的期望命中数必须使用原始预测。

前瞻内部第六轮也使用这一配置。旧 `best_pkd` 效用的成本门槛仍为 pKD 单位；
新的累计纯化达标效用及其不同单位见下节。
已运行 session 使用独立冻结源码，不会因本地新增选项而改变策略。

从已有公开快照离线比较三种推荐方式，不创建评估请求：

```powershell
python -m ldm_tts.cli.runner config/minibinder/mfkg.yaml --set args.bo-diagnostic=final_policy --set args.rollout-snapshot=F:/Research/Large-Discovery-Models/output/final-policy/before-round6.json --set args.rollout-sizes=512 --set args.out-dir=F:/Research/Large-Discovery-Models/output/final-policy/comparison
```

该诊断禁止 `--hub-url`，要求快照位于第六轮之前。输出三份 32 条名单及预测、
相似性和预测相关性摘要。它在同一动态构造的有限备选集上对照，不能代替真实效果评测，
也不是原运行 warm-start 优化器的精确重放。

# 三轮纯化累计达标占比：离线验收与入口

`--rollout-utility=purified_hit_fraction` 只与 `remaining_rounds` 配合，目标为第 4–6 轮
共 96 条纯化序列中潜在 pKD≥7（Kd≤100 nM）的占比。前三轮上清不直接贡献收益；
已冻结的纯化名单在两条路径中相同，贡献抵消。进入第六轮，分母仍为 96。
上清与纯化允许复用序列，同一纯化项目跨轮去重。

新目标默认第六轮 `pessimistic_hit`，前五轮保持原策略。`best_pkd` 保留旧语义：
所有未来送测名单（包括上清）中最佳潜在 pKD；用于历史复现，不与新目标混用单位。

离线诊断通过标准 runner 调用，只读公开快照，禁止提供 Hub URL：

```powershell
python -m ldm_tts.cli.runner config/minibinder/rollout_hits_diagnostic.yaml --set args.rollout-snapshot=output/rollout-hits-acceptance/snapshots/S1.json --set args.out-dir=output/rollout-hits-replay/S1
```

快照字段为 `target_value_scale: absolute_pKd`、`round`、`sequences`、`history` 和可选 `features`、
`provenance`。历史每行为 `[sequence_index, channel, value, lower, upper]`，通道 0/1/2 对应
计算／上清／纯化；沿用现有内部快照的 NaN、Infinity 表示缺失值及无界区间。仅使用截断时刻已回流的公开记录。

每个快照只拟合一次；两个收益在同一批潜在联合样本、假想回执和名单路径上统计。
代表集为嵌套 256/512/1024 条；8 路径测速、32 路径筛选两个目标各自前两名的并集，
128 路径独立确认；最大代表集再做两次独立的 512 路径复核，不按确认结果重新选赢家。
输出 `rollout-results.json`、`summary.json`、`report.md`、`hit-gain.png` 和 `sensitivity.png`。
结果包含每轮预期命中、逐轮名单替换数、配对路径差、误差、拟合与前瞻耗时。

新收益的在线门槛必须显式提供 `--rollout-cost-threshold`，单位是**达标比例／计算成本**。
例如每单位成本至少增加 0.1 条预期命中，对应 `0.1/96`；不沿用旧 0.01 pKD 阈值。
当前诊断只比较额外命中要求 0、0.05、0.1、0.25、0.5 条，不自动选择线上阈值，
不启动或重启线上实验。实际停止日志通过 `utility_version`、`unit` 和 `denominator` 区分口径。

## 上清先验阳性率

序列 BO 与两个离线诊断入口共用 `--bo-prior-binding-probability`，默认 **0.1**。
该参数表示无观测时的边际阳性概率，不是 probit 潜变量均值。初始总潜变量方差为 1，
因此 B 均值为 `sqrt(2) * NormalQuantile(0.1) = -1.8123876049`。
ICM 与 LMC 各分量的总先验方差均为 1，概率换算一致。
C 均值仍为 0.5，Q 仍由 `--bo-prior-pkd` 控制，默认 6；本次未调整尺度或相关性。
收到反馈后，后验阳性率正常更新，不被固定为 10%。

```powershell
# 使用 10% B 先验，重跑同一份公开快照；不创建评估客户端。
python -m ldm_tts.cli.runner config/minibinder/rollout_hits_diagnostic.yaml --set args.bo-prior-binding-probability=0.1 --set args.rollout-snapshot=output/rollout-hits-acceptance/snapshots/S1.json --set args.out-dir=output/rollout-hits-b10-replay/S1
# 复现此前 B 均值为 0、边际阳性率为 50% 的结果，显式覆盖为 0.5。
# --set args.bo-prior-binding-probability=0.5
```

运行元数据保存 `prior_binding_probability`、`prior_binding_latent_variance`、
`prior_channel_means` 和版本 `marginal-probit-probability-v1`。既有历史结果不改写。

## 指定先验相关矩阵的离线对照

另有两条独立入口，分别验证计算决策与末轮推荐：

- `config/minibinder/batch_compute_diagnostic.yaml`：从零观测开始，每轮用 MF-KG 先组出 32 条 C，再用 100 组多输出 GP 后验 oracle 对比整批执行／跳过。外层模拟环境独立，前三轮 B、后三轮 Q 各 32 条。未来前瞻不追加 C；按累计纯化新增命中的点估计大于零决定执行。`--batch-gain-threshold-hits` 是**整批新增命中数**门槛，轻量版每轮构造一次动态代表集，在单个可终止的 CPU 子进程内完成 100 组矩阵推演；路径内部不搜索、不编码、不重拟合。`--batch-oracle-workers` 仅供旧连续版复现，轻量版固定 1 个单线程估计 worker。此入口禁止 Hub 和历史快照。
- `config/minibinder/final_policy_compare.yaml`：用 KG256 第六轮之前的公开快照，统一拟合模型，通过实际序列搜索分别冻结均值、命中概率、悲观 fantasy 三组各 32 条。`--bo-diagnostic final_policy_score` 只读取冻结名单，通过共享 Hub 评分，不再运行推荐或追加主动 ipSAE。

统一 runner 内的路径建议使用绝对路径，例如：

```powershell
python -m ldm_tts.cli.runner config/minibinder/batch_compute_diagnostic.yaml --set args.out-dir=F:/Research/Large-Discovery-Models/output/batch32-lightweight-new-run
python -m ldm_tts.cli.runner config/minibinder/final_policy_compare.yaml --set args.rollout-snapshot=F:/Research/Large-Discovery-Models/output/final-policy/before-round6.json --set args.out-dir=F:/Research/Large-Discovery-Models/output/final-policy-real-20261210
```

评分入口须配置 `--hub-url`、`--final-policy-manifest` 和 `--final-reference-root`（Hub 数据根目录，供评测端读取私有原始 PRODIGY 结果），并保持靶点、种子与冻结名单一致。评分进程运行在 H20；Hub 复用结构缓存，缺结构时由已有 worker 预测。各策略独立计 32 个名额，跨策略相同序列允许缓存复用。输出 `final-scores.json`、Kd 散点图和报告；以原始预测 Kd≤100 nM 判定达标，失败不补选。

批次诊断逐组保存 `round-N/oracle-XXX.json`，每轮更新 `batch-diagnostic.json`，用相同配置和输出目录重启可恢复。外层模拟 oracle 的潜在值只供模拟环境与事后评价使用，不作为拟合历史；模型仅接收查询得到的回执。初始 64 条是按四种长度生成的未评分序列，没有显式骨架映射，因而 `kmer_tk` 的 TK 局部项不启用。这里的结果是模型内部模拟，不代表真实结构评分有效性。

`config/minibinder/prior_cq025_cb015_bq070.json` 使用 C/B/Q 顺序，
对应 C–Q=0.25、C–B=0.15、B–Q=0.70。通过现有 `--bo-prior-matrix` 读取，
该完整矩阵覆盖统一相关系数的初值。B 先验阳性率仍为 10%，C/Q 均值为 0.5/6，
初始各通道方差为 1。没有观测的通道保持指定实际相关性；有数据后仍允许学习。

```powershell
python -m ldm_tts.cli.runner config/minibinder/rollout_hits_diagnostic.yaml --set args.bo-prior-matrix=config/minibinder/prior_cq025_cb015_bq070.json --set args.rollout-snapshot=output/rollout-hits-acceptance/snapshots/S1.json --set args.out-dir=output/rollout-hits-correlation-replay/S1
```

S1–S5 分别运行后，用 `tasks.minibinder.repro.rollout_hit_report` 的
`--compare-correlation-report <上一组 rollout-results.json>` 生成同图比较。
比较入口核对快照哈希、B 先验、均值、方差初值及其他实验参数一致；
对照组为 B=10%、三对相关性初值均为 0.1 的已完成离线结果。
两组各自重新拟合并搜索，在筛选阶段确定根动作，独立确认不重新选择赢家。
原有 `--compare-prior-report` 继续用于仅改变 B 均值的对照。


### 轻量前瞻验收（2026-12-10）

统一入口 `config/minibinder/batch_compute_diagnostic.yaml` 默认使用
`--bo-acquisition-optimizer discrete_local`。每轮先以 MF-KG 在离散空间搜索，随后
用相同提案集合和 pending 均值条件化组出 32 条 C；全批收益另由六轮配对推演判断。
计算提案不读取 oracle。前瞻代表集默认 512 条，仅用于数值近似，每轮重新构造。

100 组后验 oracle 内部共用候选、潜在函数和测量噪声。收益累计三轮纯化命中数除以 96，
上清反馈仅参与更新。第六轮继续使用 `pessimistic_hit`。上清可在后续纯化复用，纯化跨轮去重。
当前采用整批新增命中均值大于零的门槛，不等同于成本最优停止规则。

估计由可终止子进程执行，总估计预算 60 秒（包括构造联合后验）；超时抛出明确的性能失败，
不返回零收益。该入口是离线验收，失败时保留诊断文件，不会请求 Hub 或继续真实实验。
未来接入在线送测时，调用者可捕获此超时，记作时间保护回退并跳过额外 C；本次未改线上会话。

复现必须使用新目录，以免与旧连续搜索产物混合。正式结果、逐轮输入、100 组配对路径、
嵌套代表集敏感性及计时见 [原诊断报告](../../docs/minibinder-purified-hit-rollout-report.md)。


### 正式 C32 前瞻：+0.1 门槛与末轮达标概率

统一配置为 `config/minibinder/rollout_batch.yaml`。`remaining_rounds_batch` 与旧的
单条 `remaining_rounds` 停止方式分别可选，不再需要切换代码版本。正式模式通过
Hub 使用真实 ipSAE 与隐藏 PRODIGY 模拟回执；不会把历史其他 session 的评分导入训练。

```bash
python -m ldm_tts.cli.runner config/minibinder/rollout_batch.yaml \
  --set args.hub-url=http://127.0.0.1:46151 \
  --set args.target-construct=il7ra-7opb-public-benchmark-v1 \
  --set args.candidates=/Aidata/shared/ldm/antibody-poc/services/ldm-hub/initial.json \
  --set args.features=/Aidata/shared/ldm/antibody-poc/services/ldm-hub/features.json \
  --set args.out-dir=/absolute/new/run-directory
```

每轮使用离散 MF-KG 组出32条新计算序列，构造512条动态代表序列，以100组配对后验
oracle 估计第4–6轮的新增达标条数。`batch-gain-threshold-hits=0.1` 的单位是
**整批32条计算带来的预期新增纯化命中条数**，严格大于才执行，等于时停止。
误差区间跨阈值仍按点估计；60秒估计超时标记 `time_protection_not_convergence`，
进入本轮湿实验。100000次仅为保护上限。旧收益比与单条成本阈值不参与这个判断。

实际湿实验与前瞻共用 `select_batch`：前三轮阳性概率，第4–5轮UCB，第六轮
`hit_probability`，按潜在 `pKd >= 7` 的概率选32条，无悲观 fantasy。代表集每次
重新生成，历史已送纯化的序列排除，上清序列可以随后做纯化。每批C全部返回后用
累计公开数据确定性重拟合，前瞻内部冻结模型。

每批的整份名单在提交前写入 `sequence-bo-progress.json`；请求ID逐项保存。
使用完全相同的配置和输出目录重新执行即可恢复：核对原Hub请求，收集未入账回执，
失败也计入计算尝试；成功观测只入账一次。已完成的六轮恢复不会再次送测。
修改配置必须使用新目录，不能把不同算法混入同一条轨迹。

`bo-events.jsonl` 记录决策、重拟合和真实请求；`c32/` 保存每次C32、代表集与100条
配对路径。`sequence-bo-config.json` 明确保存先验、单位和实现版本。

通过SSH取得当前 `bo-events.jsonl` 后，可直接从Hub公开回执更新对照图：

```bash
python -m tasks.minibinder.repro.batch_report \
  --events /local/path/bo-events.jsonl \
  --hub-url http://127.0.0.1:46151 \
  --session gp-icm-c32-hit01-seed42 \
  --baseline-session deepseek::private_prodigy-42-pure \
  --out /local/path/report
```

图包含C32收益和实际请求数、逐轮上清阳性率、纯化回执散点与累计最低精确Kd、
三轮累计确认达标数。仅使用公开回执，量程外结果保留界限；未完成轮次不能解释为
零命中。`summary.json` 和 `public-methods.json` 可逐条核对统计口径。

### 历史真实 C 的停止曲线（离线回放）

`config/minibinder/compute_history_replay.yaml` 使用同一历史 Campaign 的零观测快照与公开评分快照。
每次只揭示前 N 条实际 ipSAE，N 默认为 0、32、…、256。四条曲线分别固定 B/Q 为
0/0、96/0、96/32、96/64；各曲线内的 B/Q 回执完全相同。不用隐藏 PRODIGY 分数。
这些是固定 B/Q 后遮蔽 C 的回顾性诊断，不冒充原时间线上的实际运行。

每个状态用离散 MF-KG 提出新的 C32，然后以两次独立、各 100 组后验 oracle 估计
后续纯化名单的累计新增命中数。已揭示的 C 是真实计算观测；追加 C 仅是假想结果。
拟合采用初始序列中的同一组诱导点，避免随 N 更换诱导点造成额外差异。

```powershell
python -m ldm_tts.cli.runner config/minibinder/compute_history_replay.yaml --set args.out-dir=F:/Research/Large-Discovery-Models/output/real-C-replay-new
```

此配置里的两个快照是本地诊断产物；换机器运行时用 `args.rollout-snapshot` 指定对应文件。
不连接 Hub，不创建真实评分请求。`--replay-compute-counts` 支持重复参数和多个值，
`--replay-replicates` 默认 2。结果区分首次两次点估计均建议停止、后续观测范围持续建议停止、
以及误差区间上端也持续不大于零。没有更长的真实 C 历史时，不外推“最终收敛点”。

### C／B／Q 名单 portfolio

`config/minibinder/rollout_portfolio.yaml` 在现有 C32 入口上启用
`--bo-compute-list-policy rollout_portfolio` 和 `--bo-wet-policy rollout_portfolio`。
旧配置默认分别为 `mfkg`、`heuristic`，可独立开关做消融。

每次先从公开后验做离散搜索，交替合并不同策略的候选，形成共同的512条序列。
计算比较 MF-KG、C-UCB、首组UCB后续方差；上清比较阳性概率、二元熵、两者各半、
首组UCB后续方差；定量第4–5轮比较UCB、达标概率、方差、首组UCB后续方差。
首组及后续mini-batch均为4条，方差属于当前检测通道，C／Q使用均值fantasy，
B使用二元曲率近似。达标概率top-32无fantasy，第6轮只使用该策略。

使用100组共同后验oracle筛选，另100组独立oracle复核唯一赢家。C相对“不计算”
新增纯化命中严格大于0.1条才执行；湿实验相对原策略新增命中大于0才替换。
潜在Q只用于评价第4–6轮累计命中，不进入策略历史。路径内部仍采用原来的
B阳性概率／Q4–5 UCB／Q6达标概率，没有嵌套portfolio、序列搜索或未来C调用。
这是固定后续策略的近似，并非对完整在线算法的精确预测。

`--bo-diagnostic portfolio --rollout-snapshot <绝对路径>` 可在同一入口做离线验收，
支持重复指定公开快照，禁止Hub连接。报告保存在指定的绝对 `--out-dir`，包括
各名单、独立复核、误差和256／512／1024代表集敏感性。不读取隐藏评分。
诊断同时在相同后验、候选和随机样本下关闭当前动作的portfolio：C恢复单份MF-KG
及原门槛，湿实验恢复原策略，记录名单与执行判断的变化。

每次在线名单决策有60秒硬超时，包含搜索、编码和后验构建；超时C跳过额外计算，
湿实验用原策略名单继续，日志明确标记性能回退。`portfolio/` 保存完整决策产物，
`bo-events.jsonl` 保存 C 与湿实验的策略选择。名单在Hub提交前冻结，恢复时复用原ID。
新旧算法须使用不同运行目录和session，不在已完成的旧会话上覆盖配置。

H20启动示例（在已安装GP依赖的环境中，从部署代码目录运行）：

```bash
python -m ldm_tts.cli.runner config/minibinder/rollout_portfolio.yaml \
  --set args.hub-url=http://127.0.0.1:46151 \
  --set args.target-construct=il7ra-7opb-public-benchmark-v1 \
  --set args.campaign-id=gp-icm-portfolio-seed42 \
  --set args.candidates=/Aidata/shared/ldm/antibody-poc/services/ldm-hub/initial.json \
  --set args.features=/Aidata/shared/ldm/antibody-poc/services/ldm-hub/features.json \
  --set args.out-dir=/Aidata/shared/ldm/antibody-poc/runs/minibinder-portfolio-seed42-20261211/gp-icm-portfolio-seed42
```

运行前检查空闲物理核，绑定两个逻辑CPU，设置Torch／BLAS单线程。
复现完整冷启动应使用新的session ID与目录；同名同配置入口用于恢复已有名单。

已完成的seed42试跑、逐轮策略与三方法结果见
[C／B／Q名单前瞻报告](../../docs/minibinder-portfolio-rollout-report.md)。
