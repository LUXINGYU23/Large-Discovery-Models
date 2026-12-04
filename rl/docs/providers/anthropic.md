# Anthropic onboarding: fake

**Replay, not verified against the real provider.** The H20 run used the scripted native upstream and `anthropic-messages` at commit `32f9877c2bcc53ebe1e6f153c66b21aa8b2b9255`, seed 0, run `onboard-985c88457c6d`. No Anthropic endpoint was called. The registered window was 262,144, output limit 32,768 and thinking level `high`; Pi reported thinking enabled.

- Three TTS rounds produced 12 `ok` leaves. The m=4 episode group had four `ok` records.
- Registered visibility was `plaintext`: 54 calls contained visible reasoning, none contained opaque-only reasoning, and the stream used `thinking` blocks. Strict diff F matched 29/29 TTS calls and 8/8 episode calls with a following request; 13 TTS and four episode calls had no following recorded request.
- Campaign and episode usage was 4,860 input, 1,080 output and 540 cached input tokens, or 5,940 total. The simulated cache hit rate was 540/4,860 (11.11%). The truncation probe reported 10 input and 16 output tokens; the overflow error returned no usage. The probe's input was in `message_start`, while output was in `message_delta`; both events were rechecked on H20 at commit `86a0f939488554f44740e8d8d00cced54afbbb72` (`REMOTE_RC=0`).
- The 54 campaign and episode calls had 35 `tool_use`, 19 `stop`, and no `length` outcomes (replay truncation rate 0/54). The truncation probe returned HTTP 200 SSE with `message_delta.stop_reason: max_tokens`. The overflow probe returned HTTP 400 JSON with synthetic error code `context_length_exceeded`.
- There were 35 tool calls and zero missing tool results. A native `content_block_start` event contained a `tool_use` block with `id`, `input`, `name`, and `type`; normalized calls had `arguments`, `call_id`, and `name`.
- The gateway recorded 56 logical calls and 56 attempts. No attempt returned HTTP 429 (0/56), so no `retry-after` was observed.

The onboarding pytest invocation exited 0. Data root: `/Aidata/shared/xingyulu/ldm-rl/runs/onboard-check-2278ee99eff2`; campaign: `campaigns/dev_d085/onboard-985c88457c6d`; episodes: `episodes/onboard-985c88457c6d`. The results describe replayed protocol behavior only; the real provider's capabilities remain unknown.

The protocol A–E gateway regression on H20 at commit `840e81aab040a9dccadd0510afdb8a9e953279fd` used scripted native upstreams for anthropic-messages. Each API passed all six cases with zero differences (`REMOTE_RC=0` for the combined run). The sidecar image was `ldm-pi-harness:ldmrl-ca29e8bb` (`sha256:54bc5dca4fc291063638697f8f85692103b4bd3d20dd32051fe8deb2eec10635`); these A–E results are replay, not real-provider measurements.

See the [capability matrix](matrix.md) and [onboarding guide](onboarding.md).
