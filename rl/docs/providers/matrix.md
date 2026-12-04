# Provider capability matrix

Each cell identifies the evidence available for that capability. “Unknown” means that this onboarding has not established the behavior; a replay does not establish a real provider's behavior.

| Provider / API | Reasoning and replay | Cache | Truncation / context overflow | Rate limits | Verification |
| --- | --- | --- | --- | --- | --- |
| DeepSeek `deepseek-v4-flash` / Responses | Unknown | Unknown | Truncation: unknown; overflow: measured HTTP 400, `invalid_request_error` | Unknown | Measured: two overflow requests, including one Responses request; see [DeepSeek](deepseek.md) |
| OpenAI / Responses | Unknown | Unknown | Unknown | Unknown | Unknown |
| Anthropic / Messages | Unknown | Unknown | Unknown | Unknown | Unknown |
| Google / Generative AI | Unknown | Unknown | Unknown | Unknown | Unknown |

The Responses A–E comparison through the gateway passed with a scripted upstream at commit `ca29e8bb52ef00ca79f477afd27fe34a9dccd42f`; this is replay evidence for that API path, not a real OpenAI verification. The remaining API paths have not yet completed the A–E comparison.
