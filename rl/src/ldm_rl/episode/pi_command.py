"""Shared Pi models.json and print-mode command builders for episode runners."""

import shlex

custom_models_json = lambda base_url, api, model_entry: {
    "providers": {"harbor-endpoint": {"baseUrl": base_url, "apiKey": "$LDM_MODEL_KEY", "api": api, "models": [model_entry]}}
}
def pi_print_command(model_id, thinking, skills, session_dir, output_path):
    sargs = "".join(" --skill " + shlex.quote(f"/workspace/.ldm-resources/skills/{i}/{n}") for i, n in enumerate(skills))
    return (
        f"PI_CODING_AGENT_DIR=/tmp/harbor-pi-agent pi --print --mode json --session-dir {shlex.quote(str(session_dir))} "
        f"--provider harbor-endpoint --model {shlex.quote(model_id)} --tools read,bash,edit,write,submit_candidates "
        f"--no-extensions -e /opt/ldm-agent/submit_candidates.ts --no-skills{sargs} "
        f'--no-prompt-templates --append-system-prompt "$(cat /opt/ldm-agent/runtime.md)" --thinking {shlex.quote(thinking)} '
        f'2>&1 | grep -v \'"type":"message_update"\' | stdbuf -oL tee {shlex.quote(str(output_path))}'
    )
