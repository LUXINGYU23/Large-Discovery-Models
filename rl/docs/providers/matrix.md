# Provider capability matrix

Every cell identifies its evidence. **Measured** denotes calls to the named real provider; **replay** denotes a scripted protocol-native upstream and does not establish real-provider behavior; **unknown** denotes an unobserved capability. The per-provider pages record models, counts, raw-data locations and limits of each observation.

For the verification procedure see [provider onboarding](onboarding.md); for the scripted gateway comparisons see the [A–E report](../reports/diff-ae-report.md).

| Provider / API | Reasoning and replay | Cache | Truncation / overflow | Rate limits | Verification |
| --- | --- | --- | --- | --- | --- |
| [DeepSeek](deepseek.md) `deepseek-v4-flash` / Responses | Measured: plaintext; next-request diff F TTS 61/61, episode 23/23 | Measured: 92.84% input cache hit rate | Measured: `response.incomplete` / `max_output_tokens`; HTTP 400 `invalid_request_error` on overflow | Measured: 0/112 attempts returned 429; `retry-after` on a real 429 is unknown | Measured: official endpoint, three TTS rounds and m=4 episode group |
| [OpenAI](openai.md) / Responses | Replay: plaintext and next-request diff F 37/37; real behavior unknown | Replay: 12.50%; real behavior unknown | Replay: `response.incomplete` / `max_output_tokens` and synthetic HTTP 400; real behavior unknown | Replay: 0/56 attempts returned 429; real behavior unknown | Replay: scripted upstream, not verified against real OpenAI |
| [Anthropic](anthropic.md) / Messages | Replay: plaintext and next-request diff F 37/37; real behavior unknown | Replay: 11.11%; real behavior unknown | Replay: `message_delta` / `max_tokens` and synthetic HTTP 400; real behavior unknown | Replay: 0/56 attempts returned 429; real behavior unknown | Replay: scripted upstream, not verified against real Anthropic |
| [Google](google.md) / Generative AI | Replay: plaintext and next-request diff F 37/37; effective thinking setting and real behavior unknown | Replay: 12.50%; real behavior unknown | Replay: `MAX_TOKENS` and synthetic HTTP 400; real behavior unknown | Replay: 0/56 attempts returned 429; real behavior unknown | Replay: scripted upstream, not verified against real Google |

These rate-limit observations describe only the recorded runs; they are not account limits. A–E uses scripted upstreams and is recorded separately from per-model diff F. No real OpenAI, Anthropic, or Google verification is implied by the replay results.
