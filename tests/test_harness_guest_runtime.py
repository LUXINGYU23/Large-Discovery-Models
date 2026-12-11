from __future__ import annotations

import json
from pathlib import Path

import pytest

from ldm_tts.harness.pi import load_pi_guest_runtime



def _write_recipe(
    root: Path,
    *,
    smoke_script: str = "smoke.sh",
    extra_fields: dict[str, object] | None = None,
    omit_fields: tuple[str, ...] = (),
) -> None:
    (root / "lock").mkdir(parents=True, exist_ok=True)
    (root / "Dockerfile").write_text("FROM example@sha256:" + "a" * 64 + "\n")
    (root / "smoke.sh").write_text("#!/bin/sh\nexit 0\n")
    (root / "lock" / "requirements.lock").write_text("package==1\n")
    descriptor: dict[str, object] = {
        "schemaVersion": 1,
        "imageId": "fixture-research",
        "rootfsSize": "4G",
        "installPolicy": "session_overlay",
        "recipeFiles": ["Dockerfile", "smoke.sh", "lock/requirements.lock"],
        "smokeScript": smoke_script,
    }
    if extra_fields:
        descriptor.update(extra_fields)
    for key in omit_fields:
        descriptor.pop(key, None)
    (root / "guest-image.json").write_text(json.dumps(descriptor))


def test_recipe_digest_changes_with_a_listed_file(tmp_path: Path) -> None:
    _write_recipe(tmp_path)
    first = load_pi_guest_runtime("fixture", tmp_path)
    (tmp_path / "lock" / "requirements.lock").write_text("package==2\n")
    second = load_pi_guest_runtime("fixture", tmp_path)

    assert first.recipe_sha256 != second.recipe_sha256
    assert first.image_ref != second.image_ref


def test_recipe_rejects_a_smoke_path_outside_the_recipe(tmp_path: Path) -> None:
    _write_recipe(tmp_path, smoke_script="../smoke.sh")

    with pytest.raises(ValueError, match="image directory"):
        load_pi_guest_runtime("fixture", tmp_path)


@pytest.mark.parametrize("require_digest_pinned_base", [False, True])
def test_recipe_allows_optional_require_digest_pinned_base(
    tmp_path: Path,
    require_digest_pinned_base: bool,
) -> None:
    base_dir = tmp_path / "base"
    opt_dir = tmp_path / "opt"
    _write_recipe(base_dir)
    _write_recipe(opt_dir, extra_fields={"requireDigestPinnedBase": require_digest_pinned_base})

    baseline = load_pi_guest_runtime("fixture", base_dir)
    with_optional = load_pi_guest_runtime("fixture", opt_dir)

    assert with_optional == baseline


def test_recipe_rejects_unknown_or_missing_descriptor_fields(tmp_path: Path) -> None:
    unknown_dir = tmp_path / "unknown"
    _write_recipe(unknown_dir, extra_fields={"unexpectedField": True})
    with pytest.raises(ValueError, match="unexpected or missing fields"):
        load_pi_guest_runtime("fixture", unknown_dir)

    mixed_dir = tmp_path / "mixed"
    _write_recipe(mixed_dir, extra_fields={"requireDigestPinnedBase": False, "extraKey": "nope"})
    with pytest.raises(ValueError, match="unexpected or missing fields"):
        load_pi_guest_runtime("fixture", mixed_dir)

    missing_dir = tmp_path / "missing"
    _write_recipe(
        missing_dir,
        extra_fields={"requireDigestPinnedBase": False},
        omit_fields=("smokeScript",),
    )
    with pytest.raises(ValueError, match="unexpected or missing fields"):
        load_pi_guest_runtime("fixture", missing_dir)
