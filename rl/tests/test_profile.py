from ldm_rl.profile import PROFILE_DIR, load_profile, render_first_message


def test_profile_load_and_message():
    profile = load_profile()
    assert profile["version"] == "v1.2"
    assert profile["nudge"]["max"] == 2
    assert render_first_message(
        "Find {a} candidate.", t=0, R=20, B=40, direction="maximize", metric="score", n=2
    ) == (
        "Find {a} candidate.\n\n## Current state\n"
        "- Round 0 of 20. Remaining evaluation budget: 40.\n"
        "- Objective: maximize `score`.\n"
        "- Inputs: /workspace/inputs/ (task.md, state.json, history.json, public/).\n"
        "- Write at most 2 candidate files under /workspace, then call submit_candidates once "
        "with their relative paths.\n"
    )


def test_profile_text_excludes_task_tools():
    for path in [PROFILE_DIR / "AGENTS.md", PROFILE_DIR / "runtime.md", *PROFILE_DIR.glob("skills/*/SKILL.md")]:
        text = path.read_text(encoding="utf-8")
        for term in ("posterior", "GP", "strategy.py", "get_public_file"):
            assert term not in text, (path, term)
