# Provider capability matrix

Every cell identifies its evidence level:

- **Measured**: observed against the named live provider endpoint.
- **Replay**: observed against a scripted protocol-native upstream; does not establish live provider behavior.
- **Unknown**: capability or error mode not observed.

For verification steps see [provider onboarding](onboarding.md), [provider configuration](../config/providers.md), and [testing with scripted models and replay](../dev/testing.md).

## Summary

| Provider / API | Reasoning & next-request diff F | Prompt cache | Truncation & overflow | Tool calls | Rate limits (HTTP 429) | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| DeepSeek `deepseek-v4-flash` / `openai-responses` | **Measured**: plaintext (`reasoning_text`, `encrypted_content`); 87 visible, 0 opaque-only; strict diff F TTS 61/61, episode 23/23 | **Measured**: 92.84% input cache hit rate (1,893,504 / 2,039,559 input tokens; 0 cache-write) | **Measured**: 0/110 truncated; truncation probe HTTP 200 SSE `response.incomplete` (`max_output_tokens`) with usage; overflow probe HTTP 400 JSON `invalid_request_error` (no usage) | **Measured**: 119 calls, 0 missing results; native `response.output_item.added` (`function_call`) | **Measured**: 0/112 attempts returned 429; live `retry-after` and account limits **unknown** | **Measured**: official `https://api.deepseek.com/v1` (3 TTS rounds / 12 `ok` leaves, m=4 `ok` episodes, Pi 0.85.1) |
| OpenAI / `openai-responses` | **Replay**: plaintext; 54 visible; strict diff F 37/37 (TTS 29/29, episode 8/8); live behavior **unknown** | **Replay**: simulated 12.50% (540 / 4,320); live behavior **unknown** | **Replay**: 0/54 truncated; truncation probe HTTP 200 SSE `response.incomplete` (`max_output_tokens`) with usage; overflow probe synthetic HTTP 400 `context_length_exceeded` (no usage); live **unknown** | **Replay**: 35 calls, 0 missing results; normalized `{arguments, call_id, name}` | **Replay**: 0/56 attempts returned 429; live behavior **unknown** | **Replay only**: scripted upstream, not verified against live OpenAI |
| Anthropic / `anthropic-messages` | **Replay**: plaintext (`thinking` blocks); 54 visible; strict diff F 37/37 (TTS 29/29, episode 8/8); live behavior **unknown** | **Replay**: simulated 11.11% (540 / 4,860); live behavior **unknown** | **Replay**: 0/54 truncated; truncation probe HTTP 200 SSE `message_delta.stop_reason: max_tokens` with usage; overflow probe synthetic HTTP 400 `context_length_exceeded` (no usage); live **unknown** | **Replay**: 35 calls, 0 missing results; native `content_block_start` (`tool_use`) | **Replay**: 0/56 attempts returned 429; live behavior **unknown** | **Replay only**: scripted upstream, not verified against live Anthropic |
| Google / `google-generative-ai` | **Replay**: plaintext (`thought` markers); 54 visible; strict diff F 37/37 (TTS 29/29, episode 8/8); `thinking_effective: null` (effective setting and live behavior **unknown**) | **Replay**: simulated 12.50% (540 / 4,320); live behavior **unknown** | **Replay**: 0/54 truncated; truncation probe HTTP 200 SSE `finishReason: MAX_TOKENS` with usage; overflow probe synthetic HTTP 400 `context_length_exceeded` (no usage); live **unknown** | **Replay**: 35 calls, 0 missing results; native `functionCall` part (`args`, `name`) | **Replay**: 0/56 attempts returned 429; live behavior **unknown** | **Replay only**: scripted upstream, not verified against live Google |

## Protocol and observation notes

All four onboarding checks used registered limits of 262,144 context window, 32,768 max output tokens, `thinking: "high"`, and `reasoning_visibility: plaintext` against Pi 0.85.1 (normalized tool calls emit `{arguments, call_id, name}` with `arguments` serialized as a JSON object string):

- **DeepSeek (`openai-responses` & `openai-completions`, measured)**:
  - In the full `openai-responses` onboarding run (`deepseek-v4-flash`), 110 campaign/episode calls ended with 91 `tool_use`, 19 `stop`, and 0 `length` (2,039,559 input / 168,831 output / 2,208,390 total tokens); 3 reasoning-bearing calls had no following recorded request in their session. The overflow probe returned HTTP 400 `invalid_request_error` (`param: null`) reporting a 1,048,576-token maximum.
  - Independent real DeepSeek protocol probes (4 requests) confirmed plaintext reasoning on 16-token truncation for both APIs (`response.incomplete` / `max_output_tokens` on Responses; `finish_reason: length` on Chat Completions) and HTTP 400 without usage on oversized requests.
- **OpenAI (`openai-responses`, replay)**: native requests carry `include`, `input`, `max_output_tokens`, `model`, `prompt_cache_key`, `reasoning`, `store`, `stream`, and `tools`.
- **Anthropic (`anthropic-messages`, replay)**: streamed usage splits across `message_start` (input tokens) and `message_delta` (output tokens); native `tool_use` blocks expose `{id, input, name, type}`.
- **Google (`google-generative-ai`, replay)**: native `functionCall` parts omit call IDs (normalizer pairs tool results by function name and occurrence order); episode records report `thinking_effective: null`.
- **Gateway A–E parity (replay across all four APIs)**: scripted native-upstream gateway regressions passed all six A–E parity cases with zero differences for `openai-responses`, `openai-completions`, `anthropic-messages`, and `google-generative-ai` under Pi 0.85.1.

Rate-limit counts describe only the recorded runs and are not account limits. Unobserved error modes and all live OpenAI, Anthropic, and Google capabilities remain **unknown** until measured against real endpoints.
