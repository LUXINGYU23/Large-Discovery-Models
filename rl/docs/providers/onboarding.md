# Provider onboarding

A provider that uses a supported API is configured in `providers.yaml`; it does not need a new gateway adapter. Use the direct upstream base URL appropriate to that API and put only a path to the credential file in the configuration. See [provider configuration](../config/providers.md) for all fields and API defaults. Register the model's context window, output limit, thinking level, expected reasoning visibility, and Pi model options before using its `provider/model` reference.

To check an additional provider entry without a real credential, put the following in a temporary `providers.yaml`. Start the standalone d085 scripted upstream before making calls (from `rl/`):

```sh
python -m ldm_rl.testing.fake_campaign --port-file /tmp/fake-port --data-root /tmp/fake-data &
cat /tmp/fake-port
```

Set `base_url` to `http://127.0.0.1:PORT/v1` using the printed port. Stop the server after use. This fake supports the d085 campaign and candidate submission; it is not a real-provider verification.

```yaml
providers:
  example:
    api: openai-responses
    base_url: http://127.0.0.1:9000/v1
    auth: {scheme: none}
    models:
      fake:
        context_window: 262144
        max_output_tokens: 32768
        thinking: "high"
        reasoning_visibility: plaintext
        capabilities: {tools: true, streaming: true}
        pi: {reasoning: true, input: [text]}
```

Validate the entry from `rl/`:

```sh
python -c 'from pathlib import Path; from ldm_rl.providers import load_providers, resolve; resolve(load_providers(Path("/path/to/providers.yaml")), "example/fake")'
```

Install the normalizer in each fresh code snapshot with `(cd tools/pi_normalize && npm ci)` from `rl/`. If a task fails because a dependency is missing, fix it, stop schedulers, run `python -m ldm_rl.cli queue rebuild --deploy /path/to/deploy.yaml --run-id RUN`, and rerun. A killed process with an outstanding lease can instead be resumed after its lease expires.

For an existing deployment, add the `example` mapping under its existing `providers` mapping instead of replacing other entries. A configuration check confirms that the entry loads; it does not verify model behavior. Run the onboarding workflow from `rl/`, using a deployment file that specifies a data root, local scheduler, reachable gateway host, sidecar image, and guest paths:

```sh
LDM_ONBOARD_DEPLOY=/path/to/deploy.yaml scripts/onboard_provider.sh example/fake
```

The script starts its own gateway, runs a three-round campaign and an m=4 episode group, compares visible reasoning with the following request, probes truncation and overflow, and writes `docs/providers/example.md`. `--replay` replaces the selected provider's upstream with a local scripted native-protocol server. The script also selects replay automatically if the reference is absent from `verify.real_providers` or its key file is absent. Replay pages are marked as unverified against the real provider. For a real run, omit `--replay` and list the exact reference in `verify.real_providers`; only the official DeepSeek endpoint is authorized. The gateway reads the configured key file. Use `--report /path/to/page.md` to select another output path. With `remote_run`, choose a persistent path for the report: the default is inside the disposable code snapshot. Inspect the page and raw records, then update the [capability matrix](matrix.md), identifying measured results, replay and unknowns.

Supporting a new Pi API requires changes in three protocol-specific places: add its defaults in `src/ldm_rl/providers/apis.py`, implement its request view in `src/ldm_rl/normalize/request.py`, and add its scripted wire behavior in `src/ldm_rl/testing/fake_upstream/`. Exercise Pi replay normalization and the gateway A–E comparison for the new API before registering provider capabilities. The gateway forwards native protocol paths and does not need a provider-specific adapter.

A prior version of this example was checked for configuration loading on H20 at commit `215619a963dc5da80ec31a2cf49d3b3f09552b98`, with `REMOTE_RC=0`; that check made no model request.

The exact `example` entry above was added to a configuration that already contained another provider, then exercised through the automatic replay workflow on H20 at commit `32f9877c2bcc53ebe1e6f153c66b21aa8b2b9255`. The script completed three rounds and an m=4 group, and the test exited 0 (`REMOTE_RC=0`); its data root is `/Aidata/shared/xingyulu/ldm-rl/runs/onboard-check-0a67eea2b450`.
