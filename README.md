# Large Discovery Models — RL branch

This branch adds reinforcement-learning infrastructure to
[Large Discovery Models (LDM)](https://github.com/LUXINGYU23/Large-Discovery-Models).
It collects teacher search trajectories, samples student episodes from shared
search states, and computes group rewards for policy training. For LDM itself
(campaign examples, served-model setup, fine-tuning, customization), see the
`main` branch README.

## What is here

| Path | Contents |
| --- | --- |
| [`rl/`](rl/README.md) | The RL framework: provider configuration, recording gateway, scheduler, episode and TTS runners, storage / index / queue backends, rewards, CLI, tests and documentation |
| `harnesses/pi/` | The Pi agent sidecar, extended for provider-neutral alignment (protocol `0.4.0`, `api` field) so teacher traffic goes through the gateway |
| `ldm_tts/` | LDM task implementations and the TTS engine, with small harness changes used by the RL framework |
| `tests/` | LDM tests, including the harness changes above |

## Start here

- [RL framework quick start](rl/README.md): fake-model smoke run on one machine.
- [Documentation map](rl/docs/index.md): configuration, operations, data contracts, provider onboarding.
- [Reward design](rl/docs/rewards.md): the three group rewards and how to use them in training.
- [Architecture](rl/docs/architecture.md) and [training data contract](rl/docs/data/contracts.md).

## Scope

The framework is provider-independent (OpenAI Responses / Chat, Anthropic
Messages and Google Generative AI protocols through one gateway) and is built
for production use. It runs on a single machine today; storage, index, queue and
execution interfaces are designed for multi-machine workers and higher
concurrency, which are not yet implemented or load tested. Only DeepSeek has
been verified against a real provider; the other protocols are verified by
replay. See the [capability matrix](rl/docs/providers/matrix.md).
