# Cloud sandbox runbook

Choose the execution backend in the deployment configuration; the case stays the
same. The [sandbox configuration](../config/sandbox.md) describes the provider,
profile, image mapping and layout fields. For local execution use `local_docker`;
that path uses Docker, Harbor and Gondolin. A `composite` backend routes campaign,
episode and close independently to local or sandbox backends. A pure cloud
configuration uses `type: sandbox`, a Delta CLI provider and task and scorer
profiles. Confirm that the gateway is reachable from every episode sandbox;
network reachability determines which mixed routes are practical.

A sandbox campaign can run its Pi sidecar as a process and use the remote tool
backend. Each tool turn runs in a task sandbox, while the controller retains the
research tree. Configure the logical case images for both agent and scorer. The
agent image must contain no evaluator or hidden references; the scorer image is
never an agent image. Disable shared workspaces on task and scorer sandboxes.
For Delta, use a non-root agent with `readonly: permissions`, `egress: open` and
`hide_platform_dirs: false`. This layout cannot enforce network isolation;
arrange external restrictions appropriate to the deployment.

## Controller and gateway

Provide Python 3.12 or newer, Node and the Pi sidecar dependencies on the
controller, plus the Delta CLI and its credentials. Install dependencies during
controller setup. Prepare a deployment file and provider credentials in protected
files accessible to the controller; do not put credentials in the case, image,
command line, logs, or repository. Keep a persistent copy of run artifacts
outside disposable controller storage.

Use `gateway.advertise.mode: sandbox_expose`, the provider name, the controller
sandbox ID environment variable, and the listening port. Set `local_url` for the
controller and `url_file` for the published address. Set `access_token_file` to
a randomly generated, owner-readable file. The exposed gateway is publicly
reachable; guard it with the token and protect the URL and logs. See the
[gateway runbook](gateway.md). A static reachable address may be used where the
controller has one.

`remote_run.py` can launch a committed snapshot on a configured Delta target.
Supply an external target configuration and controller bootstrap; for example:

```sh
python3 rl/scripts/remote_run.py --remote-config /path/to/targets.json --remote cloud --slot cloud --detach -- \
  bash scripts/cloud_flow.sh --deploy /path/to/deploy.yaml --case /path/to/case.yaml \
    --teacher provider/model --student provider/model --run-id example --m 2 --reward all --through-stage reward
python3 rl/scripts/remote_run.py --remote-config /path/to/targets.json --remote cloud --attach SANDBOX_ID:EXEC_ID --kill-on-finish
# If it must be stopped separately:
python3 rl/scripts/remote_run.py --remote-config /path/to/targets.json --remote cloud --stop SANDBOX_ID
```

The referenced configuration and credentials must exist inside the controller,
not only on the initiating host. `cloud_flow.sh` waits for the gateway URL,
runs the pipeline and stops the gateway and reaps orphaned task sandboxes on
exit. Reap after an interrupted controller with `python -m ldm_rl.cli sandbox
reap --deploy /path/to/deploy.yaml`, using the same ledger and provider
configuration. If the controller has been destroyed, use a new controller with
the same ledger and provider configuration and add `--all-hosts` to reap entries
from the old host, after confirming no other controller shares that ledger.
Check `delta-cli sandbox list --status running` and reconcile any remaining
sandboxes with their provider IDs.

## Pi runtime and troubleshooting

`image` expects Pi in the task image. `bundle` uploads a gzip-compressed runtime
archive; `bootstrap` runs the configured installation command in each task
sandbox. Ensure the controller's process sidecar has a compatible Node runtime
and its dependencies installed separately.

If a gateway URL is never published, check listener startup, the controller ID,
CLI authentication and expose support. If a task cannot reach the gateway,
check routing and proxy exclusions on both sides. Permissions failures require a
non-root agent and root-owned read-only inputs; do not silently substitute a
writable layout. Some minimal images omit utilities such as `free`; install
needed tools or record that a probe is unavailable. Inspect the sandbox ledger
and provider state after interrupted work. The fake-upstream smoke can be run
with `bash scripts/smoke_cloud.sh --deploy /path/to/template.yaml` from `rl/`;
it requires accessible agent and scorer images and does not validate a real
provider.
