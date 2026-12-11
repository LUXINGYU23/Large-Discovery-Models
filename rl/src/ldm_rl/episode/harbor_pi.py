"""Harbor Pi configured to match the LDM sidecar's agent profile."""

import json
import os
import shlex

from harbor.agents.installed.base import with_prompt_template
from harbor.agents.installed.pi import Pi

from .pi_command import custom_models_json, pi_print_command

_DEFAULT_SKILLS = ("experimental-design", "scientific-critical-thinking", "research-history")

class LdmPi(Pi):
    get_version_command = lambda self: "pi --version"
    async def install(self, environment):
        await self.exec_as_agent(environment, 'test "$(pi --version)" = "0.85.1"')
    def _build_custom_models_json(self, access, model_id):
        if not access.execution_base_url or not self.options.model_api:
            raise ValueError("LdmPi requires --base-url and --ak model_api=...")
        return custom_models_json(access.execution_base_url, self.options.model_api, json.loads(os.environ["LDM_PI_MODEL_ENTRY"]))
    @with_prompt_template
    async def run(self, instruction, environment, context):
        if not self.model_name:
            raise ValueError("LdmPi requires a model name")
        model_id, access = self.model_name.removeprefix("harbor-endpoint/"), self.model_connection
        await self._write_custom_models_json(environment, self._build_custom_models_json(access, model_id))
        await self.exec_as_agent(environment, "cp /opt/ldm-agent/settings.json /tmp/harbor-pi-agent/settings.json")
        sdir, opath, skills = self.environment_logs_dir / self._SESSIONS_DIRECTORY, self.environment_logs_dir / self._OUTPUT_FILENAME, _DEFAULT_SKILLS
        if (raw := os.environ.get("LDM_PI_SKILLS")) is not None:
            if not isinstance(parsed := json.loads(raw), list) or not all(isinstance(s, str) for s in parsed):
                raise ValueError("LDM_PI_SKILLS must be a JSON list of skill names")
            skills = tuple(parsed)
        cmd = f'instruction="$LDM_PI_INSTRUCTION"; unset LDM_PI_INSTRUCTION; mkdir -p {shlex.quote(str(sdir))} && printf "%s" "$instruction" | ' + pi_print_command(model_id, self.options.reasoning_effort or "high", skills, sdir, opath)
        await self.exec_as_agent(environment, cmd, env={**access.env, "LDM_PI_INSTRUCTION": instruction}, cwd="/workspace")
