# Student capture stand-in: DeepSeek validation

The capture server in this test is a stand-in for the training-side capture interface. The model was `deepseek-v4-flash`; the black-box task image was `ldmrl-blackbox:d085`. In the recorded chain Pi sent a session ID as the bearer credential to the recording layer, which forwarded it to the capture stand-in; the stand-in alone read the student upstream key. The warm-up used a separate teacher recording proxy. No token-ID or logprob equivalence is claimed.

## Responses

H20 data: `/Aidata/shared/xingyulu/ldm-rl/runs/stu-35de7b3b5d7b43d99b9ad87d1f9418ba`; code `792bb572ee4bca2def8593fa0ad6c91490fc80ae`. Starting at r0 warm-up, the pipeline sampled three student groups from r1, r2 and r3 (`m=4`, maximum two concurrent paths).

| | Warm-up | Student, three rounds |
|---|---:|---:|
| Episode status | 3 ok, 1 policy failure / timeout | 12 ok |
| Calls | 24 | 92 |
| Input tokens | 168233 | 1141530 |
| Cached input tokens | 155008 | 1026944 |
| Output tokens | 19589 | 93307 |
| Total tokens | 187822 | 1234837 |
| Truncated calls | 0 | 0 |

The warm-up timeout was a tool command recursively searching the filesystem until the 1800-second wall limit. The other three paths provided enough data to advance. The 92 student calls all returned HTTP 200, were classified as normal, and matched the capture store byte-for-byte for both request and response by rollout ID and sequence; no paired tool observations were missing.

Each row lists path rewards in order. All three closures were complete; `k=2` and every selected evaluation succeeded. Variances are population variances.

| Round | Pool | Reward | Four path values | Variance | Nonzero |
|---|---:|---|---|---:|---:|
| r1 | 16 | qei_single | 0.0093956774, 0.0075192123, 0.0061553192, 0.0078549420 | 1.32853399e-6 | 4/4 |
| r1 | 16 | qei_marginal | 0.0029077473, 0.0009296250, 0.0004249273, 0.0018068993 | 8.88962828e-7 | 4/4 |
| r1 | 16 | measured | 0, 0, 0, 0.0039256492 | 2.88951028e-6 | 1/4 |
| r2 | 16 | qei_single | 0.0900730573, 0.0580861810, 0.1417864625, 0.0651462859 | 0.00107800496 | 4/4 |
| r2 | 16 | qei_marginal | 0.0000415850, 0.0000676458, 0.0472647409, 0 | 0.000418222185 | 3/4 |
| r2 | 16 | measured | 0, 0, 0, 0 | 0 | 0/4 |
| r3 | 15 | qei_single | 0.0936800088, 0.0456523762, 0.1676386731, 0.0226493168 | 0.00307835047 | 4/4 |
| r3 | 15 | qei_marginal | 0, 0, 0.0741354338, 0 | 0.00103051173 | 1/4 |
| r3 | 15 | measured | 0, 0, 0, 0 | 0 | 0/4 |

Measured sums were `0.003925649178244006`, `0`, and `0`, equal to the positive improvement of the best measured candidate over the incumbent in each round. Measured statuses were r1: two `ok`, two `no_measurement`; r2: one `ok`, three `no_measurement`; r3: two `ok`, two `no_measurement`. All qEI statuses were `ok`. Exact-zero shares are the complements of the nonzero shares above; two of the three measured groups were all-zero, and no qEI group was all-zero.

The initial pipeline and each `--from-stage` value (`campaign`, `export`, `sample`, `reward`, `train`) exited 0. Every resume preserved 116 recorded requests and four group closure files. The substitute training command checked and printed the reward file, episode root, and all three snapshot IDs; it exited 0.

## Chat Completions

H20 data: `/Aidata/shared/xingyulu/ldm-rl/runs/stu-b086c2435d8146a097aa4af808080704`; code `0eb71f21fe4d5cf4bb022d5295170f953cd1fa5d`. `m=4`, sequential rounds, one student round, one concurrent path. Warm-up was Responses; student was Chat Completions.

| | Warm-up | Student |
|---|---:|---:|
| Episode status | 4 ok | 4 ok |
| Calls | 38 | 29 |
| Input tokens | 270649 | 285503 |
| Output tokens | 23990 | 23059 |
| Total tokens | 294639 | 308562 |
| Truncated calls | 0 | 0 |

The 29 student calls all returned HTTP 200. All 29 exported rows matched the capture store byte-for-byte for both request and response by rollout ID and sequence. Twenty-one rows contained reasoning and 25 contained tool calls; none of the rows with tool calls had a missing paired observation. The raw chat usage reported 254592 cached input tokens. The original episode records incorrectly reported 0 cached tokens and no served model for chat; commit `7e0932f` fixes both for subsequent episodes. The input/output/total values above were already correct.

The student group had 16 admitted distinct candidates, `k=2`; both selected evaluations succeeded. Rewards by path:

- `qei_single`: 0.0076027453707763, 0.01199457256518513, 0.008330433717012161, 0.018352276341423227.
- `qei_marginal`: 0.0007636541044177043, 0.002606257690667832, 0.0003702375073953046, 0.008510624855238512.
- `measured_attribution`: 0, 0, 0, 0.13902476265135089 (three `no_measurement`, one `ok`). The attribution sum equals the best measured improvement, `0.9552318684053483 - 0.8162071057539975 = 0.1390247626513508` within floating-point tolerance.

Population variances were respectively `1.8103358307327428e-05`, `1.0605797778495994e-05`, and `0.003623978368174584`. Nonzero path shares were 4/4, 4/4, and 1/4; exact-zero shares were 0/4, 0/4, and 3/4. No reward type had an all-zero group.

The initial pipeline and each `--from-stage` value (`campaign`, `export`, `sample`, `reward`, `train`) exited 0. Every resume preserved the same 67 recorded requests and two group closure files. The substitute training command checked and printed the reward file, episode root, and snapshot list; it exited 0.

The Responses integration test also performed an additional chat run in its own data root (`stu-35de7b3b5d7b43d99b9ad87d1f9418ba`), using code `792bb57` and two concurrent paths. It completed with four successful warm-up paths and four successful student paths. Warm-up used 34 calls / 242900 input / 24297 output / 267197 total tokens; student used 32 calls / 394575 input / 25582 output / 420157 total tokens. Raw cached inputs were 227968 and 358400 respectively; neither group had truncations. All 32 student request/response pairs matched by session and sequence. Initial execution and all five stage resumes exited 0 with requests and closures unchanged at 66 and 2.

In this additional group the pool was 16, `k=2`, and closure was complete. `qei_single` rewards were `[0.0149317178, 0.0082084460, 0.0113987082, 0.0069191918]`, population variance `9.61194568e-6`, nonzero 4/4; `qei_marginal` was `[0.0059205245, 0.0021774909, 0.0025615567, 0.0016349114]`, variance `2.81000101e-6`, nonzero 4/4. Measured rewards were all zero (one `ok`, three `no_measurement`), conserving the zero positive improvement over the incumbent; its variance was 0 and the all-zero group share was 1/1. All qEI statuses were `ok`.

## Training-side interface assumptions

- Capture endpoint: an independently usable capture endpoint accepts a bearer credential as the per-rollout session ID, and the endpoint address is reachable from the Pi container. Confirm address allocation, session creation, retry semantics, and the lifetime and uniqueness of IDs.
- Capture store: the capture store exposes a stable session and per-call sequence mapping. The stand-in numbers calls from 1 and stores unmodified request and response bytes under that session; confirm the actual schema, ordering, path and how failed attempts are represented.
- Y11: confirm the supported protocol, streaming and tool-call shapes, thinking-content replay, and model context limit. This test covers DeepSeek behavior, not the final vLLM/SGLang endpoint.
- Confirm how direct capture users discover storage and provider failures when no local recording layer is present. Token IDs and logprobs require the real capture service and were not tested here.
