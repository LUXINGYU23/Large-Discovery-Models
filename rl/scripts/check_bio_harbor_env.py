#!/usr/bin/env python3
"""Read-only preflight check for Bio-Harbor + LDM-RL deployments (zero bio-harbor-eval repo needed)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _docker_image_id(ref: str) -> str | None:
    proc = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", ref],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    out = proc.stdout.strip()
    return out or None


def _check(name: str, ok: bool, detail: str, results: list[dict[str, Any]]) -> None:
    results.append({"check": name, "ok": ok, "detail": detail})
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}: {detail}")


def _verify_json_manifest(path: Path, root: Path, *, mode: str) -> tuple[bool, str]:
    if not path.is_file():
        return False, f"missing manifest: {path}"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return False, f"invalid JSON in {path}: {exc}"
    if mode == "design":
        models = doc.get("models") if isinstance(doc, dict) else None
        if not isinstance(models, dict) or not models:
            return False, f"{path}: missing models mapping"
        bad = []
        for k, entry in models.items():
            if not isinstance(entry, dict):
                bad.append(f"{k}:invalid_entry")
                continue
            rel = entry.get("relpath")
            exp_size = entry.get("bytes")
            if exp_size is None:
                exp_size = entry.get("size_bytes")
            exp_sha = entry.get("sha256")
            if not rel:
                bad.append(f"{k}:missing_relpath")
                continue
            if isinstance(exp_size, bool) or not isinstance(exp_size, int) or exp_size < 0:
                bad.append(f"{k}:missing_or_invalid_bytes")
                continue
            if not isinstance(exp_sha, str) or len(exp_sha) != 64 or any(c not in "0123456789abcdef" for c in exp_sha.lower()):
                bad.append(f"{k}:missing_or_invalid_sha256")
                continue
            fp = root / rel
            if not fp.is_file():
                bad.append(f"{k}:missing({fp})")
                continue
            if fp.stat().st_size != exp_size:
                bad.append(f"{k}:size_mismatch")
                continue
            if _sha256_file(fp) != exp_sha.lower():
                bad.append(f"{k}:sha256_mismatch")
        return (not bad, "all design model SHA256 verified" if not bad else f"mismatches={bad}")
    # ESMFold2 snapshot_manifest.json
    rev = doc.get("revision") if isinstance(doc, dict) else None
    files = doc.get("files") if isinstance(doc, dict) else None
    if not isinstance(rev, str) or len(rev) != 40:
        return False, f"{path}: invalid or missing 40-hex revision"
    if not isinstance(files, (list, dict)) or not files:
        return False, f"{path}: missing files entries"
    items = files.items() if isinstance(files, dict) else (
        (e.get("path") or e.get("name"), e) for e in files if isinstance(e, dict)
    )
    checked = 0
    bad = []
    for rel, meta in items:
        if not rel or not isinstance(meta, dict):
            bad.append(f"invalid_entry:{rel!r}")
            continue
        exp_size = meta.get("bytes") if meta.get("bytes") is not None else meta.get("size")
        exp_sha = meta.get("sha256")
        if isinstance(exp_size, bool) or not isinstance(exp_size, int) or exp_size < 0:
            bad.append(f"missing_or_invalid_bytes:{rel}")
            continue
        if not isinstance(exp_sha, str) or len(exp_sha) != 64 or any(c not in "0123456789abcdef" for c in exp_sha.lower()):
            bad.append(f"missing_or_invalid_sha256:{rel}")
            continue
        fp = root / str(rel)
        if not fp.is_file():
            bad.append(f"missing:{rel}")
            continue
        if fp.stat().st_size != exp_size:
            bad.append(f"size:{rel}")
            continue
        if _sha256_file(fp) != exp_sha.lower():
            bad.append(f"sha256:{rel}")
            continue
        checked += 1
    return (not bad and checked > 0, f"verified {checked} files rev={rev[:12]}" if not bad else f"mismatches={bad}")


def _check_uid65534_readable(path: Path) -> tuple[bool, str]:
    try:
        st = path.stat()
        mode = st.st_mode & 0o777
        if path.is_dir():
            ok = (mode & 0o005) == 0o005
            return ok, f"dir mode={oct(mode)} (requires 0o005 for UID 65534 read+traverse)"
        ok = bool(mode & 0o004)
        return ok, f"file mode={oct(mode)}"
    except OSError as exc:
        return False, str(exc)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--deploy", type=Path, help="Optional deploy YAML to validate effective routing & mounts")
    ap.add_argument("--profile", choices=("base", "design", "all"), default="all")
    ap.add_argument("--assets-root", type=Path, default=None)
    ap.add_argument("--models-root", type=Path, default=None)
    ap.add_argument("--scorer-specs-dir", type=Path, default=None)
    ap.add_argument("--runtime-manifest", type=Path, default=None, help="Optional runtime MANIFEST.json to compare source image IDs")
    ap.add_argument("--tool-gateway-url", default=None, help="Optional http://<host>:<port> to verify /v1/health JSON body")
    ap.add_argument("--check-network", default=None, help="Optional Docker network name to assert Internal=true")
    ap.add_argument("--skip-sha256", action="store_true", help="Skip multi-GB model file hashing (quick check)")
    args = ap.parse_args(argv)

    results: list[dict[str, Any]] = []

    # 1. Host Python imports (ldm_rl + ldm_tts) & pi_normalize
    try:
        import ldm_rl  # noqa: F401
        import ldm_tts  # noqa: F401
        _check("host_imports", True, "ldm_rl and ldm_tts importable", results)
    except Exception as exc:  # noqa: BLE001
        _check("host_imports", False, f"import failed: {exc}", results)

    rl_root = Path(__file__).resolve().parents[1]
    norm_mods = rl_root / "tools" / "pi_normalize" / "node_modules"
    _check("pi_normalize_deps", norm_mods.is_dir(), str(norm_mods), results)

    # 2. Docker images (source runtime vs derived agent)
    need_base = args.profile in ("base", "all")
    need_design = args.profile in ("design", "all")
    source_imgs = []
    derived_imgs = []
    if need_base:
        source_imgs.extend(["bio-agent:v1", "bio-verifier-absolut:v1"])
        derived_imgs.append(("ldmrl-bio-agent:v1", False))
    if need_design:
        source_imgs.extend(["bio-agent:v2", "bio-tools-design:v1", "bio-verifier-struct:v1"])
        derived_imgs.append(("ldmrl-bio-agent:v2", True))

    expected_src_ids: dict[str, str] = {}
    runtime_manifest_ok = True
    if args.runtime_manifest is not None:
        if not args.runtime_manifest.is_file():
            runtime_manifest_ok = False
            _check("runtime_manifest", False, f"missing supplied runtime manifest: {args.runtime_manifest}", results)
        else:
            try:
                rm = json.loads(args.runtime_manifest.read_text(encoding="utf-8"))
                raw_imgs = rm.get("docker_images") if isinstance(rm, dict) else None
                img_entries = raw_imgs.values() if isinstance(raw_imgs, dict) else (raw_imgs if isinstance(raw_imgs, list) else [])
                for entry in img_entries:
                    if not isinstance(entry, dict):
                        continue
                    ref_name = entry.get("name") or entry.get("image")
                    img_id = entry.get("image_id")
                    if ref_name and img_id:
                        expected_src_ids[str(ref_name)] = str(img_id)
                if not expected_src_ids:
                    runtime_manifest_ok = False
                    _check("runtime_manifest", False, f"no docker_images entries in {args.runtime_manifest}", results)
                else:
                    _check("runtime_manifest", True, f"loaded {len(expected_src_ids)} image digests", results)
            except Exception as exc:  # noqa: BLE001
                runtime_manifest_ok = False
                _check("runtime_manifest", False, f"invalid runtime manifest {args.runtime_manifest}: {exc}", results)

    for ref in source_imgs:
        img_id = _docker_image_id(ref)
        if not img_id:
            _check(f"image:{ref}", False, "missing locally", results)
        elif args.runtime_manifest is not None and runtime_manifest_ok and ref not in expected_src_ids:
            _check(f"image:{ref}", False, f"missing expected image entry in runtime manifest: {ref}", results)
        elif ref in expected_src_ids and img_id != expected_src_ids[ref]:
            _check(f"image:{ref}", False, f"id mismatch: got {img_id}, expected {expected_src_ids[ref]}", results)
        else:
            _check(f"image:{ref}", True, f"present ({img_id[:19]}...)", results)

    for ref, require_design in derived_imgs:
        img_id = _docker_image_id(ref)
        if not img_id:
            _check(f"derived_image:{ref}", False, "missing locally (run build_bio_harbor_agent_image.sh)", results)
            continue
        check_cmd = (
            'test "$(pi --version | tr -d "[:space:]")" = "0.85.1" '
            '&& test ! -e /opt/bench && test ! -e /opt/absolut && test ! -e /assets && test ! -e /models'
        )
        if require_design:
            check_cmd += ' && command -v bio-tool >/dev/null && python3 -c "import anarci"'
        proc = subprocess.run(
            ["docker", "run", "--rm", "--pull=never", "--network=none", ref, "sh", "-lc", check_cmd],
            capture_output=True,
            text=True,
            check=False,
        )
        _check(
            f"derived_image:{ref}",
            proc.returncode == 0,
            f"pi=0.85.1 clean ({img_id[:19]}...)" if proc.returncode == 0 else proc.stderr.strip()[-200:],
            results,
        )

    # 3. Assets, scorer specs & models
    if args.assets_root:
        if need_base:
            abs_dir = args.assets_root / "absolut"
            ok, msg = _check_uid65534_readable(abs_dir) if abs_dir.is_dir() else (False, f"missing {abs_dir}")
            _check("assets:absolut", ok, msg, results)
        if need_design:
            st_dir = args.assets_root / "struct"
            ok, msg = _check_uid65534_readable(st_dir) if st_dir.is_dir() else (False, f"missing {st_dir}")
            _check("assets:struct", ok, msg, results)
    if args.scorer_specs_dir:
        ok, msg = _check_uid65534_readable(args.scorer_specs_dir) if args.scorer_specs_dir.is_dir() else (
            False, f"missing {args.scorer_specs_dir}"
        )
        _check("scorer_specs", ok, msg, results)
    if args.models_root and need_design:
        esm_dir = args.models_root / "esmfold2"
        des_dir = args.models_root / "design"
        if args.skip_sha256:
            _check("models:esmfold2", (esm_dir / "snapshot_manifest.json").is_file(), f"manifest present at {esm_dir} (sha256 skipped)", results)
            _check("models:design", (des_dir / "design_models.json").is_file(), f"manifest present at {des_dir} (sha256 skipped)", results)
        else:
            ok_e, msg_e = _verify_json_manifest(esm_dir / "snapshot_manifest.json", esm_dir, mode="esmfold2")
            _check("models:esmfold2", ok_e, msg_e, results)
            ok_d, msg_d = _verify_json_manifest(des_dir / "design_models.json", des_dir, mode="design")
            _check("models:design", ok_d, msg_d, results)

    # 4. Isolated Docker network check
    if args.check_network:
        proc = subprocess.run(
            ["docker", "network", "inspect", "--format", "{{.Internal}}", args.check_network],
            capture_output=True,
            text=True,
            check=False,
        )
        ok = proc.returncode == 0 and proc.stdout.strip().lower() == "true"
        _check(f"network:{args.check_network}", ok, f"Internal={proc.stdout.strip() or 'MISSING'}", results)

    # 5. Tool gateway /v1/health JSON body check
    if args.tool_gateway_url:
        url = args.tool_gateway_url.rstrip("/") + "/v1/health"
        try:
            req = urllib.request.Request(url)
            tok = (os.environ.get("BIO_TOOL_GATEWAY_TOKEN") or "").strip()
            if tok:
                req.add_header("Authorization", f"Bearer {tok}")
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=10) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                ok = resp.status == 200 and body.get("status") == "ok"
                _check("tool_gateway_health", ok, json.dumps(body, sort_keys=True), results)
        except Exception as exc:  # noqa: BLE001
            _check("tool_gateway_health", False, str(exc), results)

    # 6. Deploy YAML effective scheduler/provider routing check
    if args.deploy:
        try:
            from ldm_rl.providers.config import load_deploy, load_providers
            from ldm_rl.sandbox.config import build_provider

            dep = load_deploy(args.deploy)
            load_providers(Path(dep["providers"]))
            sched_cfg = (dep.get("scheduler") or {}).get("backend") or {}
            prof_name = sched_cfg.get("profile") or (dep.get("sandbox") or {}).get("default_profile")
            profs = (dep.get("sandbox") or {}).get("profiles") or {}
            if not prof_name or prof_name not in profs:
                raise ValueError(f"effective profile {prof_name!r} not in sandbox.profiles={sorted(profs)}")
            prov_name = profs[prof_name]["provider"]
            build_provider(prov_name, dep, load_env=False)
            _check(
                "deploy_routing",
                True,
                f"profile={prof_name} -> provider={prov_name} (config only; load_env=False, credentials/env not loaded)",
                results,
            )
        except Exception as exc:  # noqa: BLE001
            _check("deploy_routing", False, str(exc), results)

    passed = all(r["ok"] for r in results)
    print(f"PREFLIGHT_OK={passed} ({sum(1 for r in results if r['ok'])}/{len(results)} checks passed)")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
