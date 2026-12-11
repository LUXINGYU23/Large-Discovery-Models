"""Shared Pi models.json and print-mode command builders for episode runners."""

import shlex
from collections.abc import Sequence
from pathlib import Path


def custom_models_json(base_url: str, api: str, model_entry: dict) -> dict:
    """Build Pi's models.json payload pointing at the episode gateway route."""
    return {
        "providers": {
            "harbor-endpoint": {
                "baseUrl": base_url,
                "apiKey": "$LDM_MODEL_KEY",
                "api": api,
                "models": [model_entry],
            }
        }
    }


def pi_print_command(
    model_id: str,
    thinking: str,
    skills: Sequence[str],
    session_dir: str | Path,
    output_path: str | Path,
) -> str:
    """Build the Pi print-mode pipeline without the first-message input stage."""
    skill_args = " ".join(
        f"--skill {shlex.quote(f'/workspace/.ldm-resources/skills/{i}/{name}')}"
        for i, name in enumerate(skills)
    )
    skill_part = f" {skill_args}" if skill_args else ""
    pi_exec = (
        "PI_CODING_AGENT_DIR=/tmp/harbor-pi-agent pi --print --mode json "
        f"--session-dir {shlex.quote(str(session_dir))} "
        f"--provider harbor-endpoint --model {shlex.quote(model_id)} "
        "--tools read,bash,edit,write,submit_candidates "
        "--no-extensions -e /opt/ldm-agent/submit_candidates.ts "
        f"--no-skills{skill_part} --no-prompt-templates "
        f'--append-system-prompt "$(cat /opt/ldm-agent/runtime.md)" --thinking {shlex.quote(thinking)}'
    )
    return (
        f"(rc=$({{ {{ {pi_exec} 3>&- 4>&- 2>&1; printf '%s' \"$?\" >&3; }} "
        '| { grep -v \'"type":"message_update"\' 3>&- || [ "$?" -eq 1 ]; } '
        f"| stdbuf -oL tee {shlex.quote(str(output_path))} 3>&- >&4; }} 3>&1); "
        'exit "${rc:-1}") 4>&1'
    )
