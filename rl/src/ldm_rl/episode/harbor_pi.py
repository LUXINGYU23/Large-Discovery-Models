"""Harbor Pi configured to match the LDM sidecar's agent profile."""

import os
import shlex

from harbor.agents.installed.base import with_prompt_template
from harbor.agents.installed.pi import Pi

from ldm_rl.profile import load_profile


class LdmPi(Pi):
    """Use the Pi already baked into the task image."""

    def get_version_command(self):
        return "pi --version"

    async def install(self, environment):
        await self.exec_as_agent(environment, 'test "$(pi --version)" = "0.85.1"')

    def _build_custom_models_json(self, access, model_id):
        if not access.execution_base_url or not self.options.model_api:
            raise ValueError("LdmPi requires --base-url and --ak model_api=...")
        return {
            "providers": {
                "harbor-endpoint": {
                    "baseUrl": access.execution_base_url,
                    "apiKey": "$LDM_MODEL_KEY",
                    "api": self.options.model_api,
                    "models": [{
                        "id": model_id,
                        "name": model_id,
                        "reasoning": True,
                        "compat": {"supportsStrictMode": True},
                        "thinkingLevelMap": {
                            "off": "none",
                            "minimal": "minimal",
                            "low": "low",
                            "medium": "medium",
                            "high": "high",
                            "xhigh": "xhigh",
                            "max": "max",
                        },
                        "input": ["text"],
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                        "contextWindow": int(os.environ.get("LDM_PROFILE_CONTEXT_WINDOW") or load_profile()["model"]["context_window"]),
                        "maxTokens": int(os.environ.get("LDM_PROFILE_MAX_TOKENS") or load_profile()["model"]["max_output_tokens"]),
                    }],
                }
            }
        }

    @with_prompt_template
    async def run(self, instruction, environment, context):
        if not self.model_name:
            raise ValueError("LdmPi requires a model name")
        model_id = self.model_name.removeprefix("harbor-endpoint/")
        access = self.model_connection
        await self._write_custom_models_json(environment, self._build_custom_models_json(access, model_id))
        await self.exec_as_agent(
            environment,
            "cp /opt/ldm-agent/settings.json /tmp/harbor-pi-agent/settings.json",
        )
        session_dir = self.environment_logs_dir / self._SESSIONS_DIRECTORY
        output_path = self.environment_logs_dir / self._OUTPUT_FILENAME
        skills = ("experimental-design", "scientific-critical-thinking", "research-history")
        skill_args = " ".join(
            f"--skill {shlex.quote(f'/workspace/.ldm-resources/skills/{i}/{name}')}"
            for i, name in enumerate(skills)
        )
        thinking = shlex.quote(self.options.reasoning_effort or "high")
        command = (
            'instruction="$LDM_PI_INSTRUCTION"; unset LDM_PI_INSTRUCTION; '
            f"mkdir -p {shlex.quote(str(session_dir))} && "
            'printf "%s" "$instruction" | '
            "PI_CODING_AGENT_DIR=/tmp/harbor-pi-agent pi --print --mode json "
            f"--session-dir {shlex.quote(str(session_dir))} "
            f"--provider harbor-endpoint --model {shlex.quote(model_id)} "
            "--tools read,bash,edit,write,submit_candidates "
            "--no-extensions -e /opt/ldm-agent/submit_candidates.ts "
            f"--no-skills {skill_args} --no-prompt-templates "
            f'--append-system-prompt "$(cat /opt/ldm-agent/runtime.md)" --thinking {thinking} '
            f'2>&1 | grep -v \'"type":"message_update"\' '
            f"| stdbuf -oL tee {shlex.quote(str(output_path))}"
        )
        env = {**access.env, "LDM_PI_INSTRUCTION": instruction}
        await self.exec_as_agent(environment, command, env=env, cwd="/workspace")
