# ldm-rl

LDM post-training: episode environment (Harbor + Pi), TTS teacher sampling, trajectory rewards.

Layout (see the plan §9.4): `src/ldm_rl/{cases,profile,episode,proxy,snapshot,tts,reward,testing,tools}`, `tests/`, `scripts/`.

Tests never run on the control machine; use `scripts/remote_run.sh` (compute node).
