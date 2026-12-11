# Pi harness A–E comparison

The comparison uses Pi 0.85.1, the `ldmrl-blackbox:d085` development task image and its same-source Gondolin guest, one dev_d085 r0 state, and a scripted fake Responses model. The TTS side runs a one-round campaign and compares `research_01`; the Episode side uses `run_episode` and the same byte-for-byte visible r0 files. The model scripts run independently for each session. No real model calls are made.

H20 command: `scripts/remote_run.sh --slot x1run-next --threads 4 --timeout 1800 -- bash scripts/run_diff_ae.sh`. At commit `f467c0df954f60435639a8056c4187b5deada6b3`, this produced **6 passed, REMOTE_RC=0**. All comparisons below returned `No differences` after the explicitly listed allowances. The entry point is `bash scripts/run_diff_ae.sh` inside the remote snapshot. A later version of the test additionally asserts the recorded trigger response and prints the accepted probe differences.

| Case | Scripted input and comparison | Remaining differences |
| --- | --- | --- |
| A | First leaf and Episode requests: system prompt, tool schema and order, generation parameters, and user-message prefix; `diff_requests(first)` | 0 |
| B: usage | Three large tool results, then a response reporting 200,000 input tokens; `diff_sessions(compaction)` compares trigger, usage, common summary request and post-compaction structure | 0 |
| B: truncation | Same history, then an incomplete response below the intended output limit; `diff_sessions(compaction)` checks compact-and-retry | 0 |
| C | Bash environment and image probe, read state, write and edit a work file, and write under inputs; `diff_requests(tool_result)` | 0 |
| D | Unsafe path, wrong suffix, oversized artifact, empty candidate list, five candidates for a limit of four, then valid submission; `diff_requests(submission)` | 0 |
| E | End without submission; `diff_sessions(nudge)` compares the two follow-ups and their text | 0 |

In D, both sides returned identical Pi schema-validation text for the empty and too-many lists, identical artifact errors for the other three invalid submissions, and identical acceptance text. In C, the input directory is mounted read-only by Harbor's task compose override. Both the shell and write tool fail against it; the write tool reports `EROFS` in the Episode and `ERRNO_30` in Gondolin.

Allowances used:

- Random cache/session/call identifiers and the three Pi documentation paths in the system prompt (§13.1). The first request's working-directory line is `/workspace` on both sides.
- TTS's inherited main history and leaf branch instructions (§13.4). Its extra main-history summary is excluded when matching the shared turn-prefix summary; normal call order, preceding usage, summary request and post-compaction structure are still checked.
- Probe excludes `HOSTNAME`, terminal and Pi/session process variables (`AI_AGENT`, `LDM_*`, `PI_*`), and removes the Episode Pi executable-directory prefix from `PATH` (§12.7, §13.4); memory and swap values are recorded but not compared because container and microVM resources differ (§13.4). The image's thread variables are shared, and `nproc` is compared.
- `ls -la` total, `.` and `..`, permissions, owner and timestamps (D031 and ADDENDUM 1); each remaining entry's name and size are compared. The write-tool wording for the same read-only filesystem error is normalized as authorized in ADDENDUM 1.

Changes outside the primary test files: `tts/runtime.py` removes the extra trailing system-prompt newline and uses the agent-image environment rather than overriding its thread settings; `profile/v1/ext/submit_candidates.ts` aligns the string schema with the sidecar; `episode/make_task.py` and `tests/test_make_task.py` implement and check the authorized read-only compose mount. No LDM sidecar changes or new dependencies were made.

Earlier H20 runs exposed a prompt newline and schema mismatch, an insufficiently long compaction fixture, an inherited-main comparison offset, and an Episode root write to inputs. Those runs returned 1; the fixes and rerun above address them. This is a fake-model integration gate, not the real-teacher reasoning comparison F.

## Profile v1.1 rerun (PROMPTFIX)

On H20, `scripts/remote_run.sh --slot promptfix -- scripts/run_diff_ae.sh` at commit `3f25a4b4d6192f140dba5f0fbd7c28afcf9616eb` returned **6 passed, REMOTE_RC=0**. A, B (usage and truncation), C, D and E each reported `No differences`, with the same allowances described above. This rerun uses the updated shared profile and the fake model.

## Aligned provider and configurable context rerun (READYTTS)

On H20, `scripts/remote_run.sh --slot readytts-diff --threads 4 --timeout 2400 -- bash scripts/run_diff_ae.sh` at ldm-rl commit `46b4ec255309732f0caaa91795b17f708cc8d682`, LDM commit `8a65a450fa2a1c03ebab2f24eb8fec3249891465`, and sidecar image `sha256:cb2e333964278c77a7965d5fea2fd386a8229135db37523d3ef4f01c67b8fef9` returned **6 passed, REMOTE_RC=0**. A, B (usage and truncation), C, D and E each reported `No differences`, with the allowances above. The pinned build asserted Pi 0.85.1. This is the fake-model gate; real inherited reasoning is checked separately in the READYTTS run.

## Gateway and protocol-native A–E rerun

On H20 at commit `840e81aab040a9dccadd0510afdb8a9e953279fd`, the gateway and scripted protocol-native upstream were tested with Pi 0.85.1 and sidecar image `ldm-pi-harness:ldmrl-ca29e8bb` (`sha256:54bc5dca4fc291063638697f8f85692103b4bd3d20dd32051fe8deb2eec10635`). Each API was run with `bash scripts/run_diff_ae.sh --api <api>` inside the remote snapshot. The combined invocation returned `REMOTE_RC=0`. These are replay tests; no real provider was called.

| API | A | B: usage | B: truncation | C | D | E | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `openai-responses` | 0 | 0 | 0 | 0 | 0 | 0 | 6 passed |
| `openai-completions` | 0 | 0 | 0 | 0 | 0 | 0 | 6 passed |
| `anthropic-messages` | 0 | 0 | 0 | 0 | 0 | 0 | 6 passed |
| `google-generative-ai` | 0 | 0 | 0 | 0 | 0 | 0 | 6 passed |

Each zero means no differences in the request view and relevant raw fields after the allowances described above. Google places the read-only filesystem error inside `response.error`, where the same `ERRNO_30` / `EROFS` allowance applies. Anthropic can move its cache breakpoint when history grows; the comparison recognizes the prior history while checking the new nudge fields. Per-provider reasoning replay F is recorded separately in the provider pages.
