# Provider configuration

Copy `rl/config/providers.example.yaml` to a deployment-owned location. Replace every
`replace-with-model-id`, model setting, key path and limit with values for the deployment.
The example model settings are placeholders, not verified provider capabilities. Pass the
file path in `deploy.yaml` under `providers`. The loader never reads key files; only the
gateway reads them at runtime. Do not put key contents in YAML.

Each key in `providers` is a provider ID containing lowercase letters, digits and hyphens.
Reference a model as `provider/model`; model IDs may themselves contain slashes.

| Provider field | Meaning |
| --- | --- |
| `api` | Pi API name. The four supported types and defaults are below; other names require explicit base URL and authentication. |
| `base_url` | Direct upstream Pi base URL. The gateway appends the routed path; it does not add a protocol version. |
| `auth.scheme` | `bearer`, `x-api-key`, `x-goog-api-key`, `session`, or `none`. The first three select the corresponding key header; `session` forwards incoming Authorization, and `none` sends no authentication. |
| `auth.key_file` | Path to a key file for key-based schemes, read by the gateway only. Omit for `session` and `none`. |
| `limits` | Optional `max_inflight`, `rpm`, `tpm`; omitted entries are unlimited. TPM estimates request bytes / 3 plus output cap. |
| `retry` | `max` retries, `base_delay_sec` and `max_delay_sec`; omitted values default to 0, 1 and 60 respectively. `session` requires `max: 0`. |
| `output_cap_field` | Request field receiving the output cap; dotted names address nested fields. Omit for API default; explicit `null` disables body rewriting. |
| `models` | Mapping of model IDs to model settings below. |

| API | Default `base_url` | Default auth | Default output cap field |
| --- | --- | --- | --- |
| `openai-responses` | `https://api.openai.com/v1` | `bearer` | `max_output_tokens` |
| `openai-completions` | `https://api.openai.com/v1` | `bearer` | `max_completion_tokens` |
| `anthropic-messages` | `https://api.anthropic.com` | `x-api-key` | `max_tokens` |
| `google-generative-ai` | `https://generativelanguage.googleapis.com/v1beta` | `x-goog-api-key` | `generationConfig.maxOutputTokens` |

The example includes DeepSeek, OpenAI, Anthropic and Google direct URLs. For an OpenAI
Chat Completions endpoint use `api: openai-completions`. Pi supplies protocol headers
such as `anthropic-version`. Actual support and model IDs must be verified separately.

Every model needs `context_window` and `max_output_tokens` (token counts), `thinking`
(Pi thinking level), `reasoning_visibility` (`plaintext`, `summary`, `encrypted`, or
`none`), `capabilities` (metadata such as `tools`, `streaming`, `prompt_cache`), and
`pi` (Pi model properties such as `reasoning`, `input`, `compat`, and
`thinking_level_map`). The latter map is emitted as Pi's `thinkingLevelMap`. Quote the
thinking level (for example, `thinking: "off"`) so YAML tools do not rewrite it as a
boolean; a non-string value is rejected with the provider and model in the error.
The model ID becomes both `id` and `name`; cost is zero in the Pi entry.
Reasoning visibility describes the returned form, not whether a model reasons. Non-plaintext
teacher data is separated by run for downstream selection.

A student capture proxy can be configured as follows, using the same required model
fields as above:

```yaml
providers:
  student:
    api: openai-completions
    base_url: http://capture-proxy:8000/v1
    auth: {scheme: session}
    retry: {max: 0}
    output_cap_field: null
    models:
      replace-with-model-id:
        context_window: 262144
        max_output_tokens: 32768
        thinking: "high"
        reasoning_visibility: plaintext
        capabilities: {}
        pi: {reasoning: true, input: [text]}
```

The student route must also register a null output cap. This preserves request bytes and
avoids a retry creating an extra capture for the same rollout sequence.
