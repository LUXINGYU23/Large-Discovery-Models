# Provider onboarding

A provider that uses a supported API is configured in `providers.yaml`; it does not need a new gateway adapter. Use the direct upstream base URL appropriate to that API and put only a path to the credential file in the configuration. See [provider configuration](../config/providers.md) for all fields and API defaults. Register the model's context window, output limit, thinking level, expected reasoning visibility, and Pi model options before using its `provider/model` reference.

To check an additional provider entry without a real credential, put the following in a temporary `providers.yaml`. Replace the URL with a running scripted upstream before making calls.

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
        thinking: off
        reasoning_visibility: none
        capabilities: {tools: true, streaming: true}
        pi: {reasoning: false, input: [text]}
```

Validate the entry from `rl/`:

```sh
python -c 'from pathlib import Path; from ldm_rl.providers import load_providers, resolve; resolve(load_providers(Path("providers.yaml")), "example/fake")'
```

For an existing deployment, add the `example` mapping under its existing `providers` mapping instead of replacing other entries. A configuration check confirms that the entry loads; it does not verify model behavior. The automated campaign, episode and reasoning-replay onboarding entry point is not yet available. Consult the [capability matrix](matrix.md) and provider pages for the evidence actually collected.

Supporting a new Pi API requires changes in three protocol-specific places: add its defaults in `src/ldm_rl/providers/apis.py`, implement its request view in `src/ldm_rl/normalize/request.py`, and add its scripted wire behavior in `src/ldm_rl/testing/fake_upstream/`. Exercise Pi replay normalization and the gateway A–E comparison for the new API before registering provider capabilities. The gateway forwards native protocol paths and does not need a provider-specific adapter.

The example configuration and the validation command above were run on H20 at commit `215619a963dc5da80ec31a2cf49d3b3f09552b98`; the command exited 0 (`REMOTE_RC=0`). No model request was made by that check.
