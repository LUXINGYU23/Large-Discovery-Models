# H20 scorer concurrency measurement

Measured on 2026-12-04 15:24–15:25 CST (H20 local time), using committed
`bb136b0772479fcf20fd4250d7ecdc71c0691570` and
`scripts/remote_run.sh --timeout 2400 -- bash -c 'ruff check scripts/measure_scorer.py && python scripts/measure_scorer.py'`.
The H20 command exited **0**. The final report commit changes no measurement code.

Each row runs eight evaluations through `CaseAdapter.evaluate` against the original
`ldm-discovery-bench100:d085` or `ldm-discovery-bench100:d313` scorer image, with
1, 2, or 4 concurrent calls. The same legal candidate is repeated in each case:
D085's test candidate and D313's public baseline. Both produced successful
receipts (D085 objective 0.9797844033580932; D313 AEP 737883.0985079054
MWh/year). The container settings remain the adapter's 4 CPU / 8 GiB limits,
with numerical thread limits of 4 and `nice -n 10` on the launcher. Each
container is named with a unique `ldmrl-dev-a13-` prefix and uses `--rm`.

| Case | Concurrent | Calls | Wall median / max (s) | Per-container CPU peak (cores) | Per-container memory peak (MiB) | Host max 1-min load | Host minimum CPU idle / available memory | Failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dev_d085 | 1 | 8 | 0.616 / 0.666 | 4.014 | 29.21 | 15.49 | 91.59% / 26.25% | 0 |
| dev_d085 | 2 | 8 | 0.741 / 0.816 | 4.016 | 29.25 | 15.38 | 91.84% / 26.27% | 0 |
| dev_d085 | 4 | 8 | 0.892 / 0.968 | 4.015 | 29.39 | 15.56 | 89.72% / 26.16% | 0 |
| dev_d085 | 8 | 0 | — | — | — | — | preflight 93.52% / 26.29% | — |
| dev_d313 | 1 | 8 | 0.615 / 0.616 | 4.012 | 25.53 | 15.26 | 91.43% / 26.25% | 0 |
| dev_d313 | 2 | 8 | 0.716 / 0.717 | 4.005 | 25.72 | 15.38 | 89.88% / 26.17% | 0 |
| dev_d313 | 4 | 8 | 1.094 / 1.273 | 4.006 | 25.62 | 15.56 | 90.47% / 26.29% | 0 |
| dev_d313 | 8 | 0 | — | — | — | — | preflight 93.13% / 26.27% | — |

CPU is the largest per-container rate between consecutive approximately 50 ms
cgroup v2 `cpu.stat` samples; memory is the largest observed `memory.peak`
value. All 48 containers had at least two CPU samples and a memory sample.
The reported maxima are observed peaks, not guaranteed lifetime maxima: a
container can exit between samples. Small CPU values above 4 cores reflect
sampling/accounting timing. Host idle is computed between approximately 0.5 s
`/proc/stat` samples; memory uses `/proc/meminfo` `MemAvailable / MemTotal`.
The host has 224 logical CPUs. Load and idle include other users' work.

The 8-concurrency rows were **not run**: the two-second preflight showed
memory headroom below the required 30%, even though CPU idle was above 93%.
The 91,248-byte raw log, including per-container samples and private receipts,
was retrieved to `/home/lu/workspaces/ldm-rl/tmp/a13-scorer-raw.log`.
It is not a complete lifetime profile, and repeating the same candidate does
not characterize all possible candidates or other machines.

Recommend a global `close_group` scorer concurrency limit of **4** on H20,
only when the shared-host resource rule (at least 30% headroom) is met; do not
start additional work while current memory headroom remains below that rule.
Eight remains untested. Keep `scorer.timeout_sec` at **300 s** for both cases:
the observed maximum is 1.273 s, but this small fixed-input sample does not
justify reducing the existing timeout or establish a long-tail bound.
