# OpenAI onboarding: fake

**Replay, not verified against the real provider.** API: `openai-responses`. Commit: `d3ff01183b5897acf89ef26c47ca90ca9151862d`. Run: `onboard-4bcf11cde6e2`. The upstream responses were scripted using the protocol-native fake; no OpenAI endpoint was called.

- TTS: 3 rounds. Episode group: m=4, 4 total attempt records; latest statuses: 4 `ok`. Served model: `fake`; registered context window: 262,144; output limit: 32,768; thinking: `high`.
- Registered reasoning visibility: `plaintext`. Calls with visible reasoning: 54. Diff F: 37/37 reasoning-bearing calls replayed verbatim in the next request; 17 had no following recorded request in that session. A stricter check at commit `2af17ca7be93f56ecd0063f4b93482532e29bd33` requires a new occurrence of the thought: TTS 29/29, with 13 lacking a following request; episodes 8/8, with 4 lacking one (`REMOTE_RC=0`).
- Campaign and episode token usage: 4,320 input, 1,080 output, 540 cached, 0 cache-write, and 5,400 total tokens. Probe usage: 10 input and 16 output tokens; the error response omitted usage. Cache hit rate: 540/4,320 input tokens.
- Stop reasons: 35 `tool_use`, 19 `stop`, and 0 `length` (replay truncation rate 0/54). The truncation probe returned HTTP 200 SSE with `response.incomplete` and reason `max_output_tokens`; the overflow probe returned HTTP 400 JSON with error code `context_length_exceeded`.
- Tool calls: 35; missing tool results: 0. The first normalized call had fields `arguments`, `call_id`, and `name`, with arguments serialized as a JSON string representing an object. Its native request fields were `include`, `input`, `max_output_tokens`, `model`, `prompt_cache_key`, `reasoning`, `store`, `stream`, and `tools`.
- Gateway: 56 logical calls, 56 attempts, 0 HTTP 429 responses (0.00% of attempts); therefore no retry delay was observed.

H20 `REMOTE_RC=0`. Data root: `/Aidata/shared/xingyulu/ldm-rl/runs/onboard-check-a965e4f52142`; campaign: `campaigns/dev_d085/onboard-4bcf11cde6e2`; episodes: `episodes/onboard-4bcf11cde6e2`. Unobserved errors and behavior of the real provider are unknown.

The Responses A–E comparison through the gateway used Pi 0.85.1 and scripted upstream responses. At commit `ca29e8bb52ef00ca79f477afd27fe34a9dccd42f`, all six scenarios passed with zero differences (`REMOTE_RC=0`), using sidecar image `ldm-pi-harness:ldmrl-ca29e8bb` (`sha256:54bc5dca4fc291063638697f8f85692103b4bd3d20dd32051fe8deb2eec10635`).

The protocol A–E gateway regression on H20 at commit `840e81aab040a9dccadd0510afdb8a9e953279fd` used scripted native upstreams for openai-responses and openai-completions. Each API passed all six cases with zero differences (`REMOTE_RC=0` for the combined run). The sidecar image was `ldm-pi-harness:ldmrl-ca29e8bb` (`sha256:54bc5dca4fc291063638697f8f85692103b4bd3d20dd32051fe8deb2eec10635`); these A–E results are replay, not real-provider measurements.

See the [capability matrix](matrix.md) and [onboarding guide](onboarding.md).
