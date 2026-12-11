# Documentation map

Start with the [quick start](../README.md), then choose a task:

| I want to… | Read |
| --- | --- |
| Understand the system and its boundaries | [Architecture](architecture.md), [FAQ](faq.md) |
| Configure a provider or deployment | [Providers](config/providers.md), [deployment](config/deploy.md), [backends](config/backends.md), [case and profile](config/case-profile.md) |
| Configure cloud sandboxes, Delta Infra, and S3-compatible storage | [Cloud runbook](runbook/cloud.md), [sandbox configuration](config/sandbox.md), [backends](config/backends.md), [unified cloud sandbox guide](../../docs/cloud-sandbox.md) |
| Run, resume, or inspect a pipeline | [Pipeline](runbook/pipeline.md), [gateway](runbook/gateway.md), [sidecar](runbook/sidecar.md), [CLI reference](config/cli.md) |
| Integrate a provider | [Onboarding](providers/onboarding.md), [capability matrix](providers/matrix.md) |
| Understand or use the rewards | [Reward design](rewards.md), [group reward files](data/rewards-groups.md) |
| Consume training data | [Training contract](data/contracts.md), [layout](data/layout.md), [calls](data/calls.md), [episode records](data/episode-record.md), [teacher tables](data/tts-tables.md), [group rewards](data/rewards-groups.md), [gateway records](data/gateway-records.md) |
| Change or test the framework | [Extending](dev/extending.md), [RL testing](dev/testing.md), [repository contributing guide](../../CONTRIBUTING.md), [repository testing guide](../../docs/testing.md) |

The [capability matrix](providers/matrix.md) distinguishes measured real-provider observations from scripted protocol replay. OpenAI, Anthropic, and Google remain replay-only and are not verified against live endpoints. High-concurrency load testing remains to be done.
