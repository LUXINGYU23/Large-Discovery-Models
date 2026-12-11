# Sandbox A–E comparison

The A–E comparisons use a scripted upstream; they do not measure a real provider.
A and both B probes compare request and compaction behavior, C compares tool
results and environment probes, D compares submission handling, and E compares
continuations. The C reduction compares input file names and sizes, records
memory separately, and verifies that both write attempts fail. Permissions
layouts accept access-denied errors as well as read-only-filesystem errors.

| Scenario | Environment | Result |
| --- | --- | --- |
| L | Local Docker sidecar, Gondolin and Harbor | Six probes, no differences; local smoke and stage checks passed. |
| X | Docker sidecar and DockerSandbox tools, episodes and scorer | All six probes for each of four protocol APIs had no differences. The smoke passed with two rounds, two episode paths, three reward types and conservation checked. |
| C | Remote tools and episodes on Delta CPU | A, B-truncation, D and E had no differences for their compared leaves with a synthetic campaign evaluator. B-usage and C failed before comparison with infrastructure errors. |
| LC | Harbor and Delta episode against the same synthetic snapshots | First requests in A, C, D and E had no differences; D and E had no later differences. C differences are listed below. |

The local baseline used source commit `87ec4b9067d4e45b5124b32ee68d3b4ba0199e7b`.
The X comparisons used `e76ba7d615344d2d86953100dbf21e68949c3337` and
`eb1c9d3b61a83e7e14955f8a232ea318911bd537`; the X smoke used
`834453f924520d10a7d7c0b22d9cc96a86302a3f`. Each run used CPU resources and
scripted provider responses. The X records confirmed `runner: sandbox` and
`tool_backend: remote`. Inputs rejected writes with access-denied errors under
the non-root permissions layout. The X smoke returned `SMOKE_CLOUD_OK` and
left no additional DockerSandbox containers.

The Delta scorer image for the development case was not registered with the
provider: an actual attempt failed during image resolution and was reported as
an infrastructure interruption. To test request and tool equivalence without
mistaking that interruption for a measurement, the Delta comparison uses a
temporary synthetic campaign evaluator. It therefore does **not** validate
cloud scoring or real rewards. The standalone Delta `smoke_cloud.sh` exited 1
during campaign scoring when the provider rejected the unregistered scorer
image at image resolution;
it did not reach reward checks. The DockerSandbox smoke separately exercises
the real development scorer and reward conservation. Delta task sandboxes use a
clean agent image, a non-root permissions layout, a token-protected exposed
gateway and a bootstrapped Pi runtime. The platform does not provide the
capabilities needed for in-sandbox outbound filtering; this deployment used
`egress: open`.

The B-usage retry failed before comparison: two of four campaign leaves reported
`infra_failure` (one `unknown`, one `env_error`) and the other two succeeded.
The B-truncation assertion passed with no differences for its compared leaf;
one additional leaf reported `infra_failure/unknown`, so the passing assertion
does not establish that every leaf succeeded. A prior C attempt failed with
`SandboxGone` after the platform returned an execution-ID `not_found` error;
a separate retry had an `ok` episode but its first campaign leaf reported
`infra_failure/env_error`, so the comparison could not complete. In the same
retry D and E passed their comparisons with zero differences; an additional D
leaf reported `infra_failure/env_error`. The combined pytest result was
`1 failed, 2 passed` and the test command exited 1, even though the remote
controller reported `REMOTE_RC=0`. These failures are retained as observations
rather than classified as A–E equivalence differences.

## Cross-shape observations

The H20 reference and Delta episode ran against the same copied synthetic
snapshot for each probe, using the scripted upstream. All four first requests
matched. D submission handling and E continuation comparison had no
subsequent differences. The C comparison reported these differences:

- The local agent ran as root; the cloud agent ran as the non-root layout user.
  Home, user, shell level, executable search path and shell-related variables
  differed. The local shell reported `SHLVL=2`, the cloud shell `SHLVL=1`.
- Variables seen only locally were `CURL_CA_BUNDLE`, `GPG_KEY`,
  `NODE_EXTRA_CA_CERTS`, `PYTHON_SHA256`, `PYTHON_VERSION`, `REQUESTS_CA_BUNDLE`,
  `SSL_CERT_FILE`, `TMPDIR`, `UV_CACHE_DIR`, `UV_SYSTEM_CERTS`,
  `XDG_CACHE_HOME`, `XDG_CONFIG_HOME` and `XDG_DATA_HOME`. Cloud-only names
  were `BLIS_NUM_THREADS`, `DELTA_SANDBOX_ID`, `EXECD`, `EXECD_ENVS`,
  `HF_ENDPOINT`, `KUBERNETES_PORT`, `KUBERNETES_PORT_443_TCP`,
  `KUBERNETES_PORT_443_TCP_ADDR`, `KUBERNETES_PORT_443_TCP_PORT`,
  `KUBERNETES_PORT_443_TCP_PROTO`, `KUBERNETES_SERVICE_HOST`,
  `KUBERNETES_SERVICE_PORT`, `KUBERNETES_SERVICE_PORT_HTTPS`, `LOGNAME`,
  `MAIL`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`,
  `NVIDIA_VISIBLE_DEVICES`, `OLDPWD`, `OPENSANDBOX_ID`, `PYTHONIOENCODING`,
  `RAYON_NUM_THREADS`, `SHELL`, `USER` and `VECLIB_MAXIMUM_THREADS`. `HOME`,
  `PATH`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `SHLVL` were present
  on both sides with different values. Platform IDs and addresses are omitted.
- The observed package sets differed: NumPy 1.23.5 versus 2.1.3, SciPy 1.10.1
  versus 1.14.1, and ViennaRNA 2.7.0 appeared only in the cloud image. Both
  environments imported NumPy and SciPy successfully.
- The input directory contained the same names and file sizes; its displayed
  owner, permissions, timestamps and listing totals differed. Both writes were
  denied: the local result reported a read-only filesystem, and the cloud result
  reported permission denied.
- `nproc` reported 1 locally and 2 in the cloud. The local `free -m` output was
  present; `free` was unavailable in the cloud image. The two probed scorer
  paths were absent in both environments.

These are observations across two different images and layouts, not a
normalization applied to the same-shape X/C comparison. The LC run returned
`4 passed` and `REMOTE_RC=0` at the code snapshot containing
`99829a751b76f61faf1811aaadd057c35112b1ba`.

## Bounded real-upstream attempt

One snapshot with two episode paths was attempted through the cloud gateway.
The upstream saw six requests, all returning HTTP 200, with 25,405 input and
2,745 output tokens reported. Four additional requests were rejected locally
by the six-request budget and were not forwarded. The process exited 0, but the
individual episode terminal statuses were not retained in the collected log;
this is not evidence that both paths completed successfully. No cloud scoring
was performed in this attempt, and it was not repeated.

## Verification scope

The H20 full suite at `3b27e3279958056405b6b0040d94b0f3bf3c7f6b` reported
519 passed, 50 skipped and `REMOTE_RC=0`. The skips include opt-in integration
cases; their separate runs are identified above. The earlier full-suite run
had one failing archive-environment test because the new revision precedence
was not isolated from the runner's environment; the test was corrected before
the passing run.
